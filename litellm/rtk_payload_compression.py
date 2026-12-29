"""Per-model request payload compression helpers for the RTK fork.

A deployment configures ``rtk_payload_compression`` inside ``litellm_params``:

    litellm_params:
      model: hosted_vllm/deepseek-ai/DeepSeek-V4.1-Flash
      rtk_payload_compression: zstd        # level 3
      rtk_payload_compression: zstd:5
      rtk_payload_compression: gzip        # level 1
      rtk_payload_compression: gzip:6
      rtk_payload_compression_dict: deepseek-v1
      rtk_payload_compression_dict: sha256:<64 hex>

The router's deployment shaping copies the normalized settings into request
metadata under ``RTK_PAYLOAD_COMPRESSION_METADATA_KEY`` and
``RTK_PAYLOAD_COMPRESSION_DICT_METADATA_KEY`` and the common HTTP call handlers
compress the JSON request body with them before posting.
"""

import asyncio
import gzip
import hashlib
import importlib
import json
import math
import os
import re
import stat
import threading
import time
from collections import OrderedDict
from collections.abc import Iterable, Mapping, MutableMapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from types import MappingProxyType
from typing import Annotated, Final, Protocol, TypeAlias, cast

import httpx
from pydantic import BeforeValidator

RTK_PAYLOAD_COMPRESSION_DEFAULT_LEVELS: Final[Mapping[str, int]] = {"gzip": 1, "zstd": 3}
RTK_PAYLOAD_COMPRESSION_LEVEL_RANGES: Final[Mapping[str, tuple[int, int]]] = {"gzip": (0, 9), "zstd": (1, 22)}
RTK_PAYLOAD_COMPRESSION_METADATA_KEY: Final = "_rtk_payload_compression"
RTK_PAYLOAD_COMPRESSION_DICT_METADATA_KEY: Final = "_rtk_payload_compression_dict"
_RTK_PAYLOAD_COMPRESSION_MIN_BYTES: Final = 1024
RTK_PAYLOAD_COMPRESSION_ASYNC_MIN_BYTES_ENV: Final = "RTK_PAYLOAD_COMPRESSION_ASYNC_MIN_BYTES"
RTK_PAYLOAD_COMPRESSION_DEFAULT_ASYNC_MIN_BYTES: Final = 65536
# One dedicated compression thread per worker process keeps the async path
# bounded to the same per-worker compression concurrency as the original
# synchronous path while leaving the event loop free. Keep this within 1-2.
_RTK_PAYLOAD_COMPRESSION_MAX_WORKERS: Final = 1
# Image-heavy bodies are mostly already-compressed base64 (JPEG/PNG/WebP):
# capping the zstd level above 2 saves ~5x compression CPU for ~1-2% more
# compressed bytes because the base64 alphabet is all that compresses.
_RTK_PAYLOAD_COMPRESSION_IMAGE_HEAVY_MIN_RATIO: Final = 0.4
_RTK_PAYLOAD_COMPRESSION_IMAGE_HEAVY_ZSTD_LEVEL: Final = 2
_RTK_PAYLOAD_COMPRESSION_RAW_EXACT_SCAN_MAX_BYTES: Final = 65536
_RTK_PAYLOAD_COMPRESSION_RAW_SAMPLE_WINDOWS: Final = 32
_RTK_PAYLOAD_COMPRESSION_RAW_SAMPLE_WINDOW_BYTES: Final = 256
_RTK_PAYLOAD_COMPRESSION_RAW_SAMPLE_MAX_NON_BASE64_CHARS: Final = 2
_BYTES_IDENTITY_TABLE: Final = bytes(range(256))
_BASE64_ALPHABET_BYTES: Final = (
    b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/="
)
RTK_PAYLOAD_COMPRESSION_SHADOW_ENABLED_ENV: Final = "RTK_PAYLOAD_COMPRESSION_SHADOW_ENABLED"
RTK_PAYLOAD_COMPRESSION_SHADOW_CHUNK_BYTES_ENV: Final = "RTK_PAYLOAD_COMPRESSION_SHADOW_CHUNK_BYTES"
RTK_PAYLOAD_COMPRESSION_SHADOW_CACHE_BYTES_ENV: Final = "RTK_PAYLOAD_COMPRESSION_SHADOW_CACHE_BYTES"
RTK_PAYLOAD_COMPRESSION_SHADOW_DUMP_PATH_ENV: Final = "RTK_PAYLOAD_COMPRESSION_SHADOW_DUMP_PATH"
RTK_PAYLOAD_COMPRESSION_SHADOW_DEFAULT_CHUNK_BYTES: Final = 65536
RTK_PAYLOAD_COMPRESSION_SHADOW_DEFAULT_CACHE_BYTES: Final = 64 * 1024 * 1024
RTK_PAYLOAD_COMPRESSION_SHADOW_LOG_INTERVAL_SECONDS: Final = 60.0
_compression_executor: ThreadPoolExecutor | None = None
_compression_executor_lock: Final = threading.Lock()

RTK_ZSTD_DICT_HEADER: Final = "x-rtk-zstd-dict"
RTK_ERROR_CODE_HEADER: Final = "X-RTK-Error-Code"
RTK_ERROR_UNKNOWN_DICTIONARY: Final = "unknown_dictionary"
RTK_ZSTD_DICT_DIR_ENV: Final = "RTK_ZSTD_DICT_DIR"
RTK_ZSTD_DICT_DEFAULT_DIR: Final = "/etc/rtk-zstd"
RTK_ZSTD_DICT_COOLDOWN_SECONDS_ENV: Final = "RTK_ZSTD_DICT_COOLDOWN_SECONDS"
RTK_ZSTD_DICT_DEFAULT_COOLDOWN_SECONDS: Final = 60.0
_HEX64_RE: Final = re.compile(r"^[0-9a-f]{64}$")
_HEADER_NO_DICT_VALUES: Final = frozenset({"", "none"})
_CONFIG_NO_DICT_VALUES: Final = frozenset({"", "none", "null"})


def _normalize_sha256_value(value: str) -> str | None:
    text = value.strip().lower()
    if text.startswith("sha256:"):
        hex_part = text[len("sha256:") :]
        if not _HEX64_RE.fullmatch(hex_part):
            raise ValueError(f"sha256 dictionary reference must have 64 hex characters, got {value!r}")
        return f"sha256:{hex_part}"
    if _HEX64_RE.fullmatch(text):
        return f"sha256:{text}"
    return None


def normalize_rtk_payload_compression_dict(value: object) -> str | None:
    """Normalize ``rtk_payload_compression_dict`` to ``None``, a dictionary name, or ``sha256:<hex>``."""
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError(f"rtk_payload_compression_dict must be a string or null, got {value!r}")
    stripped = value.strip()
    if stripped.lower() in _CONFIG_NO_DICT_VALUES:
        return None
    sha = _normalize_sha256_value(stripped)
    if sha is not None:
        return sha
    return stripped


def parse_rtk_payload_compression_dict(value: object) -> str | None:
    return normalize_rtk_payload_compression_dict(value)


def parse_rtk_zstd_dict_header(value: object) -> str | None:
    """Parse a ``x-rtk-zstd-dict`` header value into ``None`` or normalized ``sha256:<hex>``."""
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError(f"x-rtk-zstd-dict must be a string, got {value!r}")
    stripped = value.strip()
    if stripped.lower() in _HEADER_NO_DICT_VALUES:
        return None
    sha = _normalize_sha256_value(stripped)
    if sha is None:
        raise ValueError(f"x-rtk-zstd-dict must be empty, 'none', or a sha256 dictionary reference, got {value!r}")
    return sha


RtkPayloadCompressionDict: TypeAlias = Annotated[
    str | None, BeforeValidator(normalize_rtk_payload_compression_dict)
]


def normalize_rtk_payload_compression_litellm_params(value: object) -> object:
    """Normalize RTK compression fields inside ``ModelParams.litellm_params``."""
    if not isinstance(value, Mapping):
        return value
    mapping = cast(Mapping[str, object], value)
    updates: dict[str, object] = {}
    if "rtk_payload_compression" in mapping:
        updates["rtk_payload_compression"] = normalize_rtk_payload_compression(mapping["rtk_payload_compression"])
    if "rtk_payload_compression_dict" in mapping:
        updates["rtk_payload_compression_dict"] = normalize_rtk_payload_compression_dict(
            mapping["rtk_payload_compression_dict"]
        )
    if not updates:
        return value
    return {**mapping, **updates}


def apply_rtk_payload_compression_to_metadata(
    deployment_params: Mapping[str, object],
    metadata: MutableMapping[str, object],
    kwargs: MutableMapping[str, object],
) -> None:
    """Move RTK compression settings from deployment params into request metadata."""
    kwargs.pop("rtk_payload_compression", None)
    compression = normalize_rtk_payload_compression(deployment_params.get("rtk_payload_compression"))
    if compression is None:
        metadata.pop(RTK_PAYLOAD_COMPRESSION_METADATA_KEY, None)
    else:
        metadata[RTK_PAYLOAD_COMPRESSION_METADATA_KEY] = compression

    kwargs.pop("rtk_payload_compression_dict", None)
    compression_dict = normalize_rtk_payload_compression_dict(deployment_params.get("rtk_payload_compression_dict"))
    if compression_dict is None:
        metadata.pop(RTK_PAYLOAD_COMPRESSION_DICT_METADATA_KEY, None)
    else:
        metadata[RTK_PAYLOAD_COMPRESSION_DICT_METADATA_KEY] = compression_dict


def parse_rtk_payload_compression(value: object) -> tuple[str, int] | None:
    """Parse ``rtk_payload_compression`` into ``(codec, level)``."""
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError(
            f"rtk_payload_compression must be a string like 'gzip', 'gzip:6', 'zstd' or 'zstd:5', got {value!r}"
        )
    normalized = value.strip().lower()
    if normalized in ("", "none", "null"):
        return None
    codec, sep, level_text = normalized.partition(":")
    if codec not in RTK_PAYLOAD_COMPRESSION_DEFAULT_LEVELS:
        raise ValueError(f"rtk_payload_compression codec must be 'gzip' or 'zstd', got {value!r}")
    if not sep:
        return codec, RTK_PAYLOAD_COMPRESSION_DEFAULT_LEVELS[codec]
    if not level_text.isdigit():
        raise ValueError(f"rtk_payload_compression level must be a non-negative integer, got {value!r}")
    level = int(level_text)
    low, high = RTK_PAYLOAD_COMPRESSION_LEVEL_RANGES[codec]
    if not low <= level <= high:
        raise ValueError(f"rtk_payload_compression {codec} level must be between {low} and {high}, got {value!r}")
    return codec, level


def normalize_rtk_payload_compression(value: object) -> str | None:
    """Normalize ``rtk_payload_compression`` without losing an explicit level."""
    parsed = parse_rtk_payload_compression(value)
    if parsed is None:
        return None
    codec, level = parsed
    if isinstance(value, str) and ":" not in value.strip():
        return codec
    return f"{codec}:{level}"


RtkPayloadCompression: TypeAlias = Annotated[str | None, BeforeValidator(normalize_rtk_payload_compression)]


def _warn_invalid(exc: ValueError) -> None:
    from litellm._logging import verbose_logger

    verbose_logger.warning("Ignoring invalid %s; sending uncompressed", exc)


def _parse_setting(value: object) -> tuple[str, int] | None:
    try:
        return parse_rtk_payload_compression(value)
    except ValueError as exc:
        _warn_invalid(exc)
        return None


class _ZstdDictLike(Protocol):
    @property
    def as_digested_dict(self) -> object: ...


class _ZstdDictClass(Protocol):
    def __call__(self, data: bytes) -> _ZstdDictLike: ...


class _ZstdCodec(Protocol):
    ZstdDict: _ZstdDictClass

    def compress(self, data: bytes, level: int, *, zstd_dict: object | None = None) -> bytes: ...


def _load_zstd_codec() -> _ZstdCodec:
    try:
        module = importlib.import_module("compression.zstd")
    except ImportError:
        module = importlib.import_module("backports.zstd")
    return cast(_ZstdCodec, module)


def _compress_zstd(raw: bytes, level: int, codec: _ZstdCodec | None = None) -> bytes:
    return (codec or _load_zstd_codec()).compress(raw, level)


def _log_fallback(message: str, *args: object) -> None:
    from litellm._logging import verbose_logger

    verbose_logger.warning(message, *args)


def _log_compressed(mode: str, raw_size: int, compressed_size: int) -> None:
    from litellm._logging import verbose_logger

    verbose_logger.debug("compressed request body with %s: %d -> %d bytes", mode, raw_size, compressed_size)


_warned_lock: Final = threading.Lock()
_warned_keys: set[tuple[object, ...]] = set()


def _warn_once(key: tuple[object, ...], message: str, *args: object) -> None:
    with _warned_lock:
        if key in _warned_keys:
            return
        _warned_keys.add(key)
    _log_fallback(message, *args)


_cooldown_lock: Final = threading.Lock()
_cooldowns: dict[tuple[str, str], float] = {}


def _cooldown_seconds() -> float:
    raw = os.environ.get(RTK_ZSTD_DICT_COOLDOWN_SECONDS_ENV)
    if raw is None or not raw.strip():
        return RTK_ZSTD_DICT_DEFAULT_COOLDOWN_SECONDS
    try:
        seconds = float(raw)
    except ValueError:
        _warn_once(
            ("cooldown-seconds", raw),
            "Ignoring invalid %s=%r; using %s seconds",
            RTK_ZSTD_DICT_COOLDOWN_SECONDS_ENV,
            raw,
            RTK_ZSTD_DICT_DEFAULT_COOLDOWN_SECONDS,
        )
        return RTK_ZSTD_DICT_DEFAULT_COOLDOWN_SECONDS
    if not math.isfinite(seconds) or seconds < 0:
        _warn_once(
            ("cooldown-seconds", raw),
            "Ignoring invalid %s=%r; using %s seconds",
            RTK_ZSTD_DICT_COOLDOWN_SECONDS_ENV,
            raw,
            RTK_ZSTD_DICT_DEFAULT_COOLDOWN_SECONDS,
        )
        return RTK_ZSTD_DICT_DEFAULT_COOLDOWN_SECONDS
    return seconds


def is_zstd_dict_cooling_down(dict_sha: str, model_label: str) -> bool:
    key = (dict_sha, model_label)
    now = time.monotonic()
    with _cooldown_lock:
        expires_at = _cooldowns.get(key)
        if expires_at is None:
            return False
        if expires_at <= now:
            del _cooldowns[key]
            return False
        return True


def mark_zstd_dict_cooling_down(dict_sha: str, model_label: str) -> None:
    seconds = _cooldown_seconds()
    key = (dict_sha, model_label)
    with _cooldown_lock:
        if seconds <= 0:
            _cooldowns.pop(key, None)
        else:
            _cooldowns[key] = time.monotonic() + seconds


class _CounterMetric(Protocol):
    def labels(self, *labelvalues: str, **labelkwargs: str) -> "_CounterMetric": ...
    def inc(self, amount: float = 1) -> None: ...


@dataclass(frozen=True, slots=True)
class _RtkDictMetrics:
    requests: _CounterMetric
    fallback: _CounterMetric
    retry_success: _CounterMetric
    retry_failure: _CounterMetric
    cooldown_skips: _CounterMetric


_metrics_lock: Final = threading.Lock()
_metrics_ready: bool = False
_metrics: _RtkDictMetrics | None = None


def _get_metrics() -> _RtkDictMetrics | None:
    global _metrics_ready, _metrics
    if _metrics_ready:
        return _metrics
    with _metrics_lock:
        if _metrics_ready:
            return _metrics
        _metrics_ready = True
        try:
            from prometheus_client import REGISTRY, Counter
        except Exception:
            _metrics = None
            return None
        try:
            names_to_collectors: Mapping[str, object] = cast(
                Mapping[str, object], getattr(REGISTRY, "_names_to_collectors", {})
            )

            def _counter(name: str, documentation: str, labelnames: tuple[str, ...]) -> _CounterMetric:
                base_name = name.removesuffix("_total")
                existing = names_to_collectors.get(base_name) or names_to_collectors.get(name)
                if existing is not None:
                    return cast(_CounterMetric, existing)
                try:
                    return cast(_CounterMetric, Counter(name, documentation, labelnames=labelnames))
                except ValueError:
                    existing = names_to_collectors.get(base_name) or names_to_collectors.get(name)
                    if existing is None:
                        raise
                    return cast(_CounterMetric, existing)

            _metrics = _RtkDictMetrics(
                requests=_counter(
                    "litellm_rtk_zstd_dict_requests_total",
                    "Requests compressed by the RTK zstd dictionary path",
                    ("model", "mode"),
                ),
                fallback=_counter(
                    "litellm_rtk_zstd_dict_fallback_total",
                    "RTK zstd dictionary fallbacks to plain zstd",
                    ("model", "reason"),
                ),
                retry_success=_counter(
                    "litellm_rtk_zstd_dict_fallback_retry_success_total",
                    "RTK zstd dictionary fallback retries that succeeded",
                    ("model",),
                ),
                retry_failure=_counter(
                    "litellm_rtk_zstd_dict_fallback_retry_failure_total",
                    "RTK zstd dictionary fallback retries that failed",
                    ("model",),
                ),
                cooldown_skips=_counter(
                    "litellm_rtk_zstd_dict_cooldown_skips_total",
                    "Requests that skipped the zstd dictionary while it was cooling down",
                    ("model",),
                ),
            )
        except Exception:
            _metrics = None
        return _metrics


def _inc_metric(metric_name: str, labels: tuple[str, ...]) -> None:
    metrics = _get_metrics()
    if metrics is None:
        return
    try:
        cast(_CounterMetric, getattr(metrics, metric_name)).labels(*labels).inc()
    except Exception:
        return


def record_zstd_dict_fallback(dict_sha: str, model_label: str, *, reason: str = "unknown_dictionary") -> None:
    _inc_metric("fallback", (model_label, reason))
    mark_zstd_dict_cooling_down(dict_sha, model_label)


def record_zstd_dict_fallback_retry_result(model_label: str, *, success: bool) -> None:
    _inc_metric("retry_success" if success else "retry_failure", (model_label,))


def log_zstd_dict_fallback(
    *,
    model: str,
    dict_sha: str,
    reason: str,
    retry_result: str,
    call_id: str | None = None,
) -> None:
    _log_fallback(
        "rtk zstd dict fallback: call_id=%s model=%s dict_sha=%s reason=%s retry=%s",
        call_id or "unknown",
        model,
        dict_sha,
        reason,
        retry_result,
    )


@dataclass(frozen=True, slots=True)
class _DictDirSnapshot:
    sha_to_bytes: Mapping[str, bytes]
    name_to_sha: Mapping[str, str]
    manifest_error: str | None
    dir_error: str | None


_snapshot_lock: Final = threading.Lock()
_snapshots: dict[str, _DictDirSnapshot] = {}


def _dict_dir() -> Path:
    raw = os.environ.get(RTK_ZSTD_DICT_DIR_ENV)
    if raw is None or not raw.strip():
        return Path(RTK_ZSTD_DICT_DEFAULT_DIR)
    return Path(raw.strip())


def _validate_manifest(raw: object) -> Mapping[str, str]:
    if not isinstance(raw, Mapping):
        raise ValueError("manifest root must be an object")
    manifest = cast(Mapping[str, object], raw)
    version = manifest.get("version")
    if type(version) is not int or version != 1:
        raise ValueError("manifest version must be 1")
    raw_items = manifest.get("dicts")
    if not isinstance(raw_items, list):
        raise ValueError("manifest dicts must be a list")
    resolved: dict[str, str] = {}
    for raw_item in cast(list[object], raw_items):
        if not isinstance(raw_item, Mapping):
            raise ValueError("manifest dict entry must be an object")
        item = cast(Mapping[str, object], raw_item)
        name = item.get("name")
        sha_value = item.get("sha256")
        if not isinstance(name, str) or not name.strip():
            raise ValueError("manifest dict entry needs a name")
        if not isinstance(sha_value, str):
            raise ValueError("manifest dict entry needs a sha256 string")
        sha = _normalize_sha256_value(sha_value)
        if sha is None:
            raise ValueError("manifest dict sha256 is invalid")
        resolved[name.strip()] = sha
    return MappingProxyType(resolved)


def _build_snapshot(dir_path: Path) -> _DictDirSnapshot:
    try:
        with os.scandir(dir_path) as entries:
            names = sorted(entry.name for entry in entries)
    except OSError:
        return _DictDirSnapshot(
            MappingProxyType({}),
            MappingProxyType({}),
            None,
            "not accessible",
        )
    sha_to_bytes: dict[str, bytes] = {}
    manifest_path: Path | None = None
    for name in names:
        if name == "manifest.json":
            path = dir_path / name
            try:
                entry_stat = os.stat(path)
            except OSError:
                continue
            if stat.S_ISREG(entry_stat.st_mode):
                manifest_path = path
            continue
        if not name.endswith(".dict"):
            continue
        path = dir_path / name
        try:
            entry_stat = os.stat(path)
        except OSError:
            continue
        if not stat.S_ISREG(entry_stat.st_mode):
            continue
        try:
            data = path.read_bytes()
        except OSError:
            continue
        sha = f"sha256:{hashlib.sha256(data).hexdigest()}"
        sha_to_bytes.setdefault(sha, data)
    name_to_sha: Mapping[str, str] = MappingProxyType({})
    manifest_error: str | None = None
    if manifest_path is not None:
        try:
            raw_manifest = cast(object, json.loads(manifest_path.read_text(encoding="utf-8")))
            name_to_sha = _validate_manifest(raw_manifest)
        except Exception as exc:
            manifest_error = f"manifest is invalid ({type(exc).__name__})"
            name_to_sha = MappingProxyType({})
    return _DictDirSnapshot(
        MappingProxyType(sha_to_bytes),
        name_to_sha,
        manifest_error,
        None,
    )


def _get_snapshot(dir_path: Path) -> _DictDirSnapshot:
    """Load the dictionary directory once per process and cache it forever."""
    cache_key = str(dir_path)
    with _snapshot_lock:
        cached = _snapshots.get(cache_key)
        if cached is not None:
            return cached
        snapshot = _build_snapshot(dir_path)
        _snapshots[cache_key] = snapshot
        return snapshot


_dict_cache_lock: Final = threading.Lock()
_zstd_dict_cache: dict[str, object] = {}
_zstd_digested_cache: dict[tuple[str, int], object] = {}
_zstd_dict_failures: dict[str, str] = {}


def _resolve_zstd_dict_bytes(setting: str, dir_path: Path) -> tuple[str, bytes] | None:
    snapshot = _get_snapshot(dir_path)
    warn_key = ("dict-resolve", str(dir_path), setting)
    if snapshot.dir_error is not None:
        _warn_once(
            warn_key,
            "rtk_payload_compression_dict=%s cannot be used because %s (%s); using plain zstd",
            setting,
            dir_path,
            snapshot.dir_error,
        )
        return None
    if setting.startswith("sha256:"):
        sha = setting
    else:
        if snapshot.manifest_error is not None:
            _warn_once(
                warn_key,
                "rtk_payload_compression_dict=%s cannot be resolved because %s; using plain zstd",
                setting,
                snapshot.manifest_error,
            )
            return None
        resolved_sha = snapshot.name_to_sha.get(setting)
        if resolved_sha is None:
            _warn_once(
                warn_key,
                "rtk_payload_compression_dict=%s is not listed in manifest.json; using plain zstd",
                setting,
            )
            return None
        sha = resolved_sha
    data = snapshot.sha_to_bytes.get(sha)
    if data is None:
        _warn_once(
            warn_key,
            "rtk_payload_compression_dict=%s has no matching .dict file in %s; using plain zstd",
            setting,
            dir_path,
        )
        return None
    return sha, data


def _get_digested_dict(
    codec: _ZstdCodec,
    sha: str,
    data: bytes,
    level: int,
) -> tuple[object | None, str | None]:
    cache_key = (sha, level)
    with _dict_cache_lock:
        failure = _zstd_dict_failures.get(sha)
        if failure is not None:
            return None, failure
        digested = _zstd_digested_cache.get(cache_key)
        if digested is not None:
            return digested, None
        zstd_dict = _zstd_dict_cache.get(sha)
        if zstd_dict is None:
            try:
                zstd_dict = codec.ZstdDict(data)
            except Exception as exc:
                reason = f"dictionary data is invalid ({type(exc).__name__})"
                _zstd_dict_failures[sha] = reason
                return None, reason
            _zstd_dict_cache[sha] = zstd_dict
        try:
            digested = cast(_ZstdDictLike, zstd_dict).as_digested_dict
        except Exception as exc:
            reason = f"dictionary could not be digested ({type(exc).__name__})"
            _zstd_dict_failures[sha] = reason
            return None, reason
        _zstd_digested_cache[cache_key] = digested
        return digested, None


def _cache_dict_failure(sha: str, reason: str) -> None:
    with _dict_cache_lock:
        _zstd_dict_failures[sha] = reason


def _base64_image_bytes(raw: bytes) -> int:
    """Estimate base64 image payload bytes in a JSON request body.

    Supports OpenAI-style data URIs (``data:image/<mime>;base64,<data>``) and
    Anthropic-style base64 image source blocks (``"media_type":"image/..."``
    followed by ``"data":"<base64>"``). Base64 data cannot contain JSON quote
    characters, so scanning for the next ``"`` is enough and avoids parsing
    the whole JSON body.
    """
    total = 0
    data_uri_prefix = b"data:image/"
    base64_marker = b";base64,"
    search = 0
    while True:
        idx = raw.find(data_uri_prefix, search)
        if idx < 0:
            break
        marker = raw.find(base64_marker, idx + len(data_uri_prefix), idx + 128)
        if marker < 0:
            search = idx + len(data_uri_prefix)
            continue
        start = marker + len(base64_marker)
        end = raw.find(b'"', start)
        if end < 0:
            end = len(raw)
        total += end - start
        search = end

    search = 0
    media_type_key = b'"media_type"'
    data_key = b'"data"'
    while True:
        idx = raw.find(media_type_key, search)
        if idx < 0:
            break
        if b"image/" not in raw[idx : idx + 256]:
            search = idx + len(media_type_key)
            continue
        data_idx = raw.find(data_key, idx, idx + 1024)
        if data_idx < 0:
            search = idx + len(media_type_key)
            continue
        colon = raw.find(b":", data_idx)
        if colon < 0:
            search = idx + len(media_type_key)
            continue
        quote = colon + 1
        while quote < len(raw) and raw[quote] in b" \t\r\n":
            quote += 1
        if quote >= len(raw) or raw[quote] != ord('"'):
            search = idx + len(media_type_key)
            continue
        start = quote + 1
        end = raw.find(b'"', start)
        if end < 0:
            end = len(raw)
        total += end - start
        search = end
    return total


def _base64_image_bytes_from_request_data(
    request_data: Mapping[str, object] | None,
    *,
    min_bytes: float | None = None,
) -> int | None:
    """Count base64 image bytes from the pre-serialization OpenAI-style request dict.

    Walks only ``messages[].content`` blocks and uses ``len(str)`` on the
    already-decoded image strings, avoiding a multi-megabyte scan of the JSON
    bytes. If ``min_bytes`` is provided, returns early once the accumulated
    image bytes cross that threshold (the ratio only needs to pass/fail it).
    Returns ``None`` when the structure is not a chat request with a
    ``messages`` sequence so callers can fall back to scanning the raw body.
    """
    if not isinstance(request_data, Mapping):
        return None
    messages = request_data.get("messages")
    if not isinstance(messages, (list, tuple)):
        return None
    total = 0
    stack: list[object] = []
    for message in messages:
        if type(message) is not dict:
            continue
        content = message.get("content")
        content_type = type(content)
        if content_type is list or content_type is tuple:
            stack.extend(content)
        elif content_type is dict:
            stack.append(content)
    while stack:
        block = stack.pop()
        if type(block) is not dict:
            continue
        block_type = block.get("type")
        if block_type == "image_url" or block_type == "input_image":
            image_url = block.get("image_url")
            url: object = None
            if type(image_url) is dict:
                url = image_url.get("url")
            elif type(image_url) is str:
                url = image_url
            if type(url) is str and url.startswith("data:image/"):
                marker = url.find(";base64,", len("data:image/"), 128)
                if marker >= 0:
                    total += len(url) - marker - len(";base64,")
                    if min_bytes is not None and total >= min_bytes:
                        return total
        elif block_type == "image":
            source = block.get("source")
            if type(source) is dict and source.get("type") == "base64":
                media_type = source.get("media_type")
                data_value = source.get("data")
                if (
                    type(media_type) is str
                    and media_type.startswith("image/")
                    and type(data_value) is str
                ):
                    total += len(data_value)
                    if min_bytes is not None and total >= min_bytes:
                        return total
        nested_content = block.get("content")
        nested_type = type(nested_content)
        if nested_type is list or nested_type is tuple:
            stack.extend(nested_content)
    return total


def _estimate_image_heavy_raw(raw: bytes, min_ratio: float) -> bool:
    """Estimate whether base64 runs cover >= ``min_ratio`` of a large raw body.

    Samples evenly spaced windows across the body and counts windows that are
    almost entirely base64 alphabet bytes. This is O(1) in body size (32 x 256
    bytes of work), avoiding the memory-bandwidth-bound full scan; used only
    when the parsed request data is unavailable and the body is large.
    """
    window_bytes = _RTK_PAYLOAD_COMPRESSION_RAW_SAMPLE_WINDOW_BYTES
    window_count = _RTK_PAYLOAD_COMPRESSION_RAW_SAMPLE_WINDOWS
    step = (len(raw) - window_bytes) // (window_count - 1)
    pure_windows = 0
    for index in range(window_count):
        start = index * step
        sampled = raw[start : start + window_bytes]
        non_base64 = sampled.translate(_BYTES_IDENTITY_TABLE, _BASE64_ALPHABET_BYTES)
        if len(non_base64) <= _RTK_PAYLOAD_COMPRESSION_RAW_SAMPLE_MAX_NON_BASE64_CHARS:
            pure_windows += 1
    return pure_windows >= window_count * min_ratio


def _effective_zstd_level(
    raw: bytes,
    level: int,
    image_bytes: int | None = None,
) -> int:
    """Use a fast zstd level when base64 images dominate the request body."""
    if level <= _RTK_PAYLOAD_COMPRESSION_IMAGE_HEAVY_ZSTD_LEVEL:
        return level
    min_ratio = _RTK_PAYLOAD_COMPRESSION_IMAGE_HEAVY_MIN_RATIO
    threshold = len(raw) * min_ratio
    if image_bytes is not None:
        return _RTK_PAYLOAD_COMPRESSION_IMAGE_HEAVY_ZSTD_LEVEL if image_bytes >= threshold else level
    if len(raw) <= _RTK_PAYLOAD_COMPRESSION_RAW_EXACT_SCAN_MAX_BYTES:
        return _RTK_PAYLOAD_COMPRESSION_IMAGE_HEAVY_ZSTD_LEVEL if _base64_image_bytes(raw) >= threshold else level
    return _RTK_PAYLOAD_COMPRESSION_IMAGE_HEAVY_ZSTD_LEVEL if _estimate_image_heavy_raw(raw, min_ratio) else level


class _ShadowChunkState:
    __slots__ = (
        "chunk_hits",
        "chunk_misses",
        "evictions",
        "hit_bytes",
        "last_log",
        "lock",
        "miss_bytes",
        "requests",
        "seen",
        "seen_bytes",
        "total_bytes",
    )

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.seen: OrderedDict[bytes, int] = OrderedDict()
        self.seen_bytes = 0
        self.requests = 0
        self.total_bytes = 0
        self.hit_bytes = 0
        self.miss_bytes = 0
        self.chunk_hits = 0
        self.chunk_misses = 0
        self.evictions = 0
        self.last_log = 0.0


_shadow_state = _ShadowChunkState()


def _reset_shadow_stats() -> None:
    global _shadow_state
    state = _ShadowChunkState()
    old = _shadow_state
    with old.lock:
        _shadow_state = state


def _shadow_env_enabled() -> bool:
    raw = os.environ.get(RTK_PAYLOAD_COMPRESSION_SHADOW_ENABLED_ENV)
    return isinstance(raw, str) and raw.strip().lower() in {"1", "true", "yes", "on"}


def _shadow_env_positive_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = int(raw.strip())
    except ValueError:
        value = 0
    if value <= 0:
        _warn_once(
            ("shadow-env", name, raw),
            "Ignoring invalid %s=%r; using %s",
            name,
            raw,
            default,
        )
        return default
    return value


def _shadow_chunk_hashes(raw: bytes, chunk_bytes: int) -> list[tuple[bytes, int]]:
    view = memoryview(raw)
    chunks: list[tuple[bytes, int]] = []
    for start in range(0, len(raw), chunk_bytes):
        piece = view[start : start + chunk_bytes]
        chunks.append((hashlib.blake2b(piece, digest_size=16).digest(), len(piece)))
    return chunks


def _record_shadow_chunk_stats(raw: bytes, model_label: str) -> None:
    """Record chunk content-addressed cache byte hit rate without changing wire format."""
    if not _shadow_env_enabled():
        return
    chunk_bytes = _shadow_env_positive_int(
        RTK_PAYLOAD_COMPRESSION_SHADOW_CHUNK_BYTES_ENV,
        RTK_PAYLOAD_COMPRESSION_SHADOW_DEFAULT_CHUNK_BYTES,
    )
    if len(raw) < chunk_bytes:
        return
    cache_cap = _shadow_env_positive_int(
        RTK_PAYLOAD_COMPRESSION_SHADOW_CACHE_BYTES_ENV,
        RTK_PAYLOAD_COMPRESSION_SHADOW_DEFAULT_CACHE_BYTES,
    )
    try:
        chunks = _shadow_chunk_hashes(raw, chunk_bytes)
    except Exception:
        return
    dump_path = os.environ.get(RTK_PAYLOAD_COMPRESSION_SHADOW_DUMP_PATH_ENV)
    if dump_path:
        try:
            record = json.dumps(
                {
                    "ts": time.time(),
                    "pod": os.environ.get("HOSTNAME", ""),
                    "pid": os.getpid(),
                    "model": model_label,
                    "raw_bytes": len(raw),
                    "chunks": [[digest.hex(), size] for digest, size in chunks],
                },
                separators=(",", ":"),
            )
            fd = os.open(
                f"{dump_path}.{os.getpid()}.jsonl",
                os.O_WRONLY | os.O_CREAT | os.O_APPEND,
                0o644,
            )
            try:
                os.write(fd, (record + "\n").encode("utf-8"))
            finally:
                os.close(fd)
        except Exception:
            pass
    now = time.monotonic()
    snapshot: dict[str, object] | None = None
    state = _shadow_state
    with state.lock:
        if state is not _shadow_state:  # pragma: no cover - reset raced with request
            return
        state.requests += 1
        state.total_bytes += len(raw)
        for digest, size in chunks:
            if digest in state.seen:
                state.chunk_hits += 1
                state.hit_bytes += size
                state.seen.move_to_end(digest)
            else:
                state.chunk_misses += 1
                state.miss_bytes += size
                state.seen[digest] = size
                state.seen_bytes += size
                while state.seen_bytes > cache_cap and state.seen:
                    _, evicted_size = state.seen.popitem(last=False)
                    state.seen_bytes -= evicted_size
                    state.evictions += 1
        if state.last_log == 0.0:
            state.last_log = now
        elif now - state.last_log >= RTK_PAYLOAD_COMPRESSION_SHADOW_LOG_INTERVAL_SECONDS:
            state.last_log = now
            total = state.total_bytes
            snapshot = {
                "pod": os.environ.get("HOSTNAME", ""),
                "pid": os.getpid(),
                "last_model": model_label,
                "requests": state.requests,
                "total_bytes": total,
                "hit_bytes": state.hit_bytes,
                "miss_bytes": state.miss_bytes,
                "hit_rate_bytes": round(state.hit_bytes / total, 6) if total else 0.0,
                "chunk_hits": state.chunk_hits,
                "chunk_misses": state.chunk_misses,
                "hit_rate_chunks": round(state.chunk_hits / (state.chunk_hits + state.chunk_misses), 6)
                if (state.chunk_hits + state.chunk_misses)
                else 0.0,
                "cache_bytes": state.seen_bytes,
                "cache_chunks": len(state.seen),
                "cache_cap_bytes": cache_cap,
                "chunk_bytes": chunk_bytes,
                "evictions": state.evictions,
                "ts": time.time(),
            }
    if snapshot is not None:
        try:
            _log_fallback("RTK_SHADOW_STATS %s", json.dumps(snapshot, sort_keys=True))
        except Exception:
            return


def _compress_zstd_payload(
    codec: _ZstdCodec,
    raw: bytes,
    level: int,
    dict_setting: str | None,
    model_label: str,
) -> tuple[bytes, str | None]:
    if dict_setting is not None:
        dir_path = _dict_dir()
        resolved = _resolve_zstd_dict_bytes(dict_setting, dir_path)
        if resolved is not None:
            sha, dict_bytes = resolved
            if is_zstd_dict_cooling_down(sha, model_label):
                _inc_metric("cooldown_skips", (model_label,))
            else:
                digested, failure = _get_digested_dict(codec, sha, dict_bytes, level)
                if digested is None:
                    _warn_once(
                        ("dict-resolve", str(dir_path), dict_setting),
                        "rtk_payload_compression_dict=%s cannot be used (%s); using plain zstd",
                        dict_setting,
                        failure or "dictionary is unusable",
                    )
                else:
                    try:
                        return codec.compress(raw, level, zstd_dict=digested), sha
                    except Exception as exc:
                        reason = f"dictionary compression failed ({type(exc).__name__})"
                        _cache_dict_failure(sha, reason)
                        _warn_once(
                            ("dict-resolve", str(dir_path), dict_setting),
                            "rtk_payload_compression_dict=%s cannot be used (%s); using plain zstd",
                            dict_setting,
                            reason,
                        )
    return _compress_zstd(raw, level, codec), None


def _build_compressed_headers(
    header_items: list[tuple[str, str]],
    encoding: str,
    dict_sha: str | None,
) -> dict[str, object]:
    new_headers: dict[str, object] = {
        key: value
        for key, value in header_items
        if key.lower() not in ("content-length", "transfer-encoding", "x-rtk-zstd-dict")
    }
    new_headers["Content-Encoding"] = encoding
    if dict_sha is not None:
        new_headers[RTK_ZSTD_DICT_HEADER] = dict_sha
    return new_headers


@dataclass(frozen=True, slots=True)
class RtkPayloadCompressionResult:
    headers: dict[str, object] | None
    content: str | bytes | None
    encoding: str | None = None
    dict_sha: str | None = None


def compress_request_body_result(
    rtk_payload_compression: object,
    rtk_payload_compression_dict: object,
    headers: dict[str, object] | None,
    content: str | bytes | None,
    *,
    force_plain: bool = False,
    model_label: str = "unknown",
    request_data: Mapping[str, object] | None = None,
) -> RtkPayloadCompressionResult:
    setting = _parse_setting(rtk_payload_compression)
    if setting is None or content is None:
        return RtkPayloadCompressionResult(headers, content)
    mode, level = setting
    invalid_dict_setting = False
    dict_setting: str | None = None
    try:
        dict_setting = normalize_rtk_payload_compression_dict(rtk_payload_compression_dict)
    except ValueError as exc:
        invalid_dict_setting = True
        _warn_once(
            ("invalid-dict", repr(rtk_payload_compression_dict)),
            "Ignoring invalid %s; using plain zstd",
            exc,
        )
    dict_requested = dict_setting is not None or invalid_dict_setting
    effective_dict_setting: str | None = None
    if not force_plain and dict_setting is not None:
        if mode != "zstd":
            _warn_once(
                ("gzip-dict", dict_setting),
                "rtk_payload_compression_dict=%s ignored because rtk_payload_compression uses gzip",
                dict_setting,
            )
        else:
            effective_dict_setting = dict_setting
    header_items: list[tuple[str, str]] = []
    if headers is not None:
        header_items = [(str(key), str(value)) for key, value in headers.items()]
    lowered = {key.lower(): value for key, value in header_items}
    if "content-encoding" in lowered:
        return RtkPayloadCompressionResult(headers, content)
    if "json" not in lowered.get("content-type", "").lower():
        return RtkPayloadCompressionResult(headers, content)
    raw = content.encode("utf-8") if isinstance(content, str) else bytes(content)
    if len(raw) < _RTK_PAYLOAD_COMPRESSION_MIN_BYTES:
        return RtkPayloadCompressionResult(headers, content)

    encoding = mode
    compressed: bytes | None = None
    dict_sha: str | None = None
    if mode == "zstd":
        try:
            codec = _load_zstd_codec()
            if not force_plain:
                try:
                    _record_shadow_chunk_stats(raw, model_label)
                except Exception:
                    pass
            effective_level = level
            if level > _RTK_PAYLOAD_COMPRESSION_IMAGE_HEAVY_ZSTD_LEVEL:
                image_bytes = (
                    _base64_image_bytes_from_request_data(
                        request_data,
                        min_bytes=len(raw) * _RTK_PAYLOAD_COMPRESSION_IMAGE_HEAVY_MIN_RATIO,
                    )
                    if request_data is not None
                    else None
                )
                effective_level = _effective_zstd_level(raw, level, image_bytes)
            compressed, dict_sha = _compress_zstd_payload(
                codec,
                raw,
                effective_level,
                None if force_plain else effective_dict_setting,
                model_label,
            )
        except Exception as exc:
            _log_fallback("rtk_payload_compression=zstd unavailable (%s); falling back to gzip", exc)
            encoding = "gzip"
            dict_sha = None
            try:
                compressed = gzip.compress(raw, compresslevel=RTK_PAYLOAD_COMPRESSION_DEFAULT_LEVELS["gzip"], mtime=0)
            except Exception as gzip_exc:
                _log_fallback("rtk_payload_compression=gzip failed (%s); sending uncompressed", gzip_exc)
                return RtkPayloadCompressionResult(headers, content)
    else:
        try:
            compressed = gzip.compress(raw, compresslevel=level, mtime=0)
        except Exception as exc:
            _log_fallback("rtk_payload_compression=%s failed (%s); sending uncompressed", mode, exc)
            return RtkPayloadCompressionResult(headers, content)
    if len(compressed) >= len(raw):
        return RtkPayloadCompressionResult(headers, content)
    new_headers = _build_compressed_headers(header_items, encoding, dict_sha)
    if encoding == "zstd" and mode == "zstd" and dict_requested:
        _inc_metric("requests", (model_label, "dict" if dict_sha is not None else "plain"))
    _log_compressed(encoding, len(raw), len(compressed))
    return RtkPayloadCompressionResult(new_headers, compressed, encoding=encoding, dict_sha=dict_sha)


def compress_request_body(
    rtk_payload_compression: object,
    headers: dict[str, object] | None,
    content: str | bytes | None,
    *,
    rtk_payload_compression_dict: object = None,
    force_plain: bool = False,
    model_label: str = "unknown",
    request_data: Mapping[str, object] | None = None,
) -> tuple[dict[str, object] | None, str | bytes | None]:
    result = compress_request_body_result(
        rtk_payload_compression,
        rtk_payload_compression_dict,
        headers,
        content,
        force_plain=force_plain,
        model_label=model_label,
        request_data=request_data,
    )
    return result.headers, result.content


def _metadata_value_from_litellm_params(litellm_params: Mapping[str, object], key: str) -> object:
    for bucket_name in ("metadata", "litellm_metadata"):
        bucket = litellm_params.get(bucket_name)
        if isinstance(bucket, Mapping) and key in bucket:
            return cast(Mapping[str, object], bucket).get(key)
    return None


def _setting_from_litellm_params(litellm_params: Mapping[str, object] | None) -> object:
    if not isinstance(litellm_params, Mapping):
        return None
    return _metadata_value_from_litellm_params(litellm_params, RTK_PAYLOAD_COMPRESSION_METADATA_KEY)


def _metadata_buckets(litellm_params: Mapping[str, object]) -> tuple[Mapping[str, object], ...]:
    buckets: list[Mapping[str, object]] = []
    for bucket_name in ("metadata", "litellm_metadata"):
        bucket = litellm_params.get(bucket_name)
        if isinstance(bucket, Mapping):
            buckets.append(cast(Mapping[str, object], bucket))
    return tuple(buckets)


def model_label_from_litellm_params(litellm_params: Mapping[str, object] | None) -> str:
    if not isinstance(litellm_params, Mapping):
        return "unknown"
    metadata_buckets = _metadata_buckets(litellm_params)
    for bucket in metadata_buckets:
        model_group = bucket.get("model_group")
        if isinstance(model_group, str) and model_group:
            return model_group
    for bucket in metadata_buckets:
        deployment_model_name = bucket.get("deployment_model_name")
        if isinstance(deployment_model_name, str) and deployment_model_name:
            return deployment_model_name
    for key in ("model", "model_name"):
        value = litellm_params.get(key)
        if isinstance(value, str) and value:
            return value
    return "unknown"


def compress_request_body_result_for_litellm_params(
    litellm_params: Mapping[str, object] | None,
    headers: dict[str, object] | None,
    content: str | bytes | None,
    *,
    force_plain: bool = False,
    model_label: str | None = None,
    request_data: Mapping[str, object] | None = None,
) -> RtkPayloadCompressionResult:
    setting = _setting_from_litellm_params(litellm_params)
    dict_setting = (
        _metadata_value_from_litellm_params(litellm_params, RTK_PAYLOAD_COMPRESSION_DICT_METADATA_KEY)
        if isinstance(litellm_params, Mapping)
        else None
    )
    label = model_label if model_label is not None else model_label_from_litellm_params(litellm_params)
    return compress_request_body_result(
        setting,
        dict_setting,
        headers,
        content,
        force_plain=force_plain,
        model_label=label,
        request_data=request_data,
    )


def compress_request_body_for_litellm_params(
    litellm_params: Mapping[str, object] | None,
    headers: dict[str, object] | None,
    content: str | bytes | None,
    *,
    force_plain: bool = False,
    model_label: str | None = None,
    request_data: Mapping[str, object] | None = None,
) -> tuple[dict[str, object] | None, str | bytes | None]:
    result = compress_request_body_result_for_litellm_params(
        litellm_params,
        headers,
        content,
        force_plain=force_plain,
        model_label=model_label,
        request_data=request_data,
    )
    return result.headers, result.content


def _get_header_case_insensitive(headers: object, name: str) -> object | None:
    if headers is None:
        return None
    items: list[tuple[object, object]] | None = None
    if isinstance(headers, Mapping):
        mapping = cast(Mapping[object, object], headers)
        items = list(mapping.items())
    else:
        items_method = getattr(headers, "items", None)
        if callable(items_method):
            try:
                items = list(cast(Iterable[tuple[object, object]], items_method()))
            except Exception:
                return None
    if items is None:
        return None
    for key, value in items:
        if isinstance(key, str) and key.lower() == name:
            return value
    return None


def is_unknown_dictionary_response(status_code: object, headers: object) -> bool:
    if status_code != 428:
        return False
    value = _get_header_case_insensitive(headers, RTK_ERROR_CODE_HEADER.lower())
    return isinstance(value, str) and value.strip().lower() == RTK_ERROR_UNKNOWN_DICTIONARY


class _AsyncPostClient(Protocol):
    async def post(
        self,
        *,
        url: str,
        headers: dict[str, object] | None,
        data: str | bytes | None,
        timeout: float | httpx.Timeout,
        stream: bool,
        logging_obj: object,
    ) -> httpx.Response: ...


class _SyncPostClient(Protocol):
    def post(
        self,
        *,
        url: str,
        headers: dict[str, object] | None,
        data: str | bytes | None,
        timeout: float | httpx.Timeout,
        stream: bool,
        logging_obj: object,
    ) -> httpx.Response: ...


def _fallback_call_id(logging_obj: object, headers: Mapping[str, object] | None) -> str | None:
    for attr in ("litellm_call_id", "litellm_trace_id"):
        value = getattr(logging_obj, attr, None)
        if isinstance(value, str) and value:
            return value
    if isinstance(headers, Mapping):
        for key, value in headers.items():
            if isinstance(key, str) and key.lower() in ("x-litellm-call-id", "x-request-id", "x-litellm-trace-id"):
                if isinstance(value, str) and value:
                    return value
    return None


def _response_is_success(response: object) -> bool:
    status_code = getattr(response, "status_code", None)
    return not (isinstance(status_code, int) and not isinstance(status_code, bool) and status_code >= 400)


def _should_fallback_to_plain(
    compression: RtkPayloadCompressionResult,
    status_code: object,
    response_headers: object,
) -> bool:
    return compression.dict_sha is not None and is_unknown_dictionary_response(status_code, response_headers)


def _record_fallback_retry_outcome(
    *,
    model_label: str,
    dict_sha: str,
    call_id: str | None,
    response: object | None,
    failed: bool = False,
) -> None:
    success = False if failed else _response_is_success(response)
    record_zstd_dict_fallback_retry_result(model_label, success=success)
    log_zstd_dict_fallback(
        model=model_label,
        dict_sha=dict_sha,
        reason=RTK_ERROR_UNKNOWN_DICTIONARY,
        retry_result="success" if success else "failure",
        call_id=call_id,
    )


def _async_compression_min_bytes() -> int:
    raw = os.environ.get(RTK_PAYLOAD_COMPRESSION_ASYNC_MIN_BYTES_ENV)
    if raw is None or not raw.strip():
        return RTK_PAYLOAD_COMPRESSION_DEFAULT_ASYNC_MIN_BYTES
    try:
        value = int(raw.strip())
    except ValueError:
        value = -1
    if value < 0:
        _warn_once(
            ("async-min-bytes", raw),
            "Ignoring invalid %s=%r; using %s bytes",
            RTK_PAYLOAD_COMPRESSION_ASYNC_MIN_BYTES_ENV,
            raw,
            RTK_PAYLOAD_COMPRESSION_DEFAULT_ASYNC_MIN_BYTES,
        )
        return RTK_PAYLOAD_COMPRESSION_DEFAULT_ASYNC_MIN_BYTES
    return value


def _should_offload_compression(content: str | bytes | None, min_bytes: int) -> bool:
    if not content:
        return False
    if isinstance(content, str):
        # UTF-8 byte length is >= character length, so a string at or above
        # the threshold in characters avoids an extra encode for large bodies.
        if len(content) >= min_bytes:
            return True
        return len(content.encode("utf-8")) >= min_bytes
    return len(content) >= min_bytes


def _get_compression_executor() -> ThreadPoolExecutor:
    global _compression_executor
    if _compression_executor is None:
        with _compression_executor_lock:
            if _compression_executor is None:
                _compression_executor = ThreadPoolExecutor(
                    max_workers=_RTK_PAYLOAD_COMPRESSION_MAX_WORKERS,
                    thread_name_prefix="litellm-rtk-compress",
                )
    return _compression_executor


async def _compress_request_body_result_for_litellm_params_async(
    litellm_params: Mapping[str, object] | None,
    headers: dict[str, object] | None,
    content: str | bytes | None,
    *,
    force_plain: bool = False,
    model_label: str | None = None,
    request_data: Mapping[str, object] | None = None,
) -> RtkPayloadCompressionResult:
    if _setting_from_litellm_params(litellm_params) is None or not _should_offload_compression(
        content,
        _async_compression_min_bytes(),
    ):
        return compress_request_body_result_for_litellm_params(
            litellm_params,
            headers,
            content,
            force_plain=force_plain,
            model_label=model_label,
            request_data=request_data,
        )
    executor = _get_compression_executor()
    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(
        executor,
        partial(
            compress_request_body_result_for_litellm_params,
            litellm_params,
            headers,
            content,
            force_plain=force_plain,
            model_label=model_label,
            request_data=request_data,
        ),
    )


async def _retry_plain_zstd_async(
    client: _AsyncPostClient,
    *,
    api_base: str,
    headers: dict[str, object],
    raw_body: str | bytes,
    litellm_params: Mapping[str, object] | None,
    model_label: str,
    request_data: Mapping[str, object] | None = None,
    timeout: float | httpx.Timeout,
    stream: bool,
    logging_obj: object,
    dict_sha: str,
    call_id: str | None,
) -> httpx.Response:
    try:
        retry_compression: Final = await _compress_request_body_result_for_litellm_params_async(
            litellm_params,
            headers,
            raw_body,
            force_plain=True,
            model_label=model_label,
            request_data=request_data,
        )
        response = await client.post(
            url=api_base,
            headers=retry_compression.headers,
            data=retry_compression.content,
            timeout=timeout,
            stream=stream,
            logging_obj=logging_obj,
        )
    except Exception:
        _record_fallback_retry_outcome(
            model_label=model_label,
            dict_sha=dict_sha,
            call_id=call_id,
            response=None,
            failed=True,
        )
        raise
    _record_fallback_retry_outcome(
        model_label=model_label,
        dict_sha=dict_sha,
        call_id=call_id,
        response=response,
    )
    return response


def _retry_plain_zstd_sync(
    client: _SyncPostClient,
    *,
    api_base: str,
    headers: dict[str, object],
    raw_body: str | bytes,
    litellm_params: Mapping[str, object] | None,
    model_label: str,
    request_data: Mapping[str, object] | None = None,
    timeout: float | httpx.Timeout,
    stream: bool,
    logging_obj: object,
    dict_sha: str,
    call_id: str | None,
) -> httpx.Response:
    try:
        retry_compression = compress_request_body_result_for_litellm_params(
            litellm_params,
            headers,
            raw_body,
            force_plain=True,
            model_label=model_label,
            request_data=request_data,
        )
        response = client.post(
            url=api_base,
            headers=retry_compression.headers,
            data=retry_compression.content,
            timeout=timeout,
            stream=stream,
            logging_obj=logging_obj,
        )
    except Exception:
        _record_fallback_retry_outcome(
            model_label=model_label,
            dict_sha=dict_sha,
            call_id=call_id,
            response=None,
            failed=True,
        )
        raise
    _record_fallback_retry_outcome(
        model_label=model_label,
        dict_sha=dict_sha,
        call_id=call_id,
        response=response,
    )
    return response


async def post_request_with_rtk_compression_async(
    async_httpx_client: object,
    *,
    api_base: str,
    headers: dict[str, object],
    raw_body: str | bytes,
    litellm_params: Mapping[str, object] | None,
    timeout: float | httpx.Timeout,
    stream: bool,
    logging_obj: object,
    request_data: Mapping[str, object] | None = None,
) -> httpx.Response:
    """Compress a request and resend once as plain zstd on an unknown dictionary 428."""
    model_label = model_label_from_litellm_params(litellm_params)
    call_id = _fallback_call_id(logging_obj, headers)
    compression: Final = await _compress_request_body_result_for_litellm_params_async(
        litellm_params,
        headers,
        raw_body,
        model_label=model_label,
        request_data=request_data,
    )
    client = cast(_AsyncPostClient, async_httpx_client)
    try:
        response = await client.post(
            url=api_base,
            headers=compression.headers,
            data=compression.content,
            timeout=timeout,
            stream=stream,
            logging_obj=logging_obj,
        )
    except httpx.HTTPStatusError as dict_error:
        if not _should_fallback_to_plain(
            compression,
            dict_error.response.status_code,
            dict_error.response.headers,
        ):
            raise
        dict_sha = cast(str, compression.dict_sha)
        record_zstd_dict_fallback(dict_sha, model_label, reason=RTK_ERROR_UNKNOWN_DICTIONARY)
        return await _retry_plain_zstd_async(
            client,
            api_base=api_base,
            headers=headers,
            raw_body=raw_body,
            litellm_params=litellm_params,
            model_label=model_label,
            request_data=request_data,
            timeout=timeout,
            stream=stream,
            logging_obj=logging_obj,
            dict_sha=dict_sha,
            call_id=call_id,
        )
    if _should_fallback_to_plain(
        compression,
        getattr(response, "status_code", None),
        getattr(response, "headers", None),
    ):
        dict_sha = cast(str, compression.dict_sha)
        record_zstd_dict_fallback(dict_sha, model_label, reason=RTK_ERROR_UNKNOWN_DICTIONARY)
        return await _retry_plain_zstd_async(
            client,
            api_base=api_base,
            headers=headers,
            raw_body=raw_body,
            litellm_params=litellm_params,
            model_label=model_label,
            request_data=request_data,
            timeout=timeout,
            stream=stream,
            logging_obj=logging_obj,
            dict_sha=dict_sha,
            call_id=call_id,
        )
    return response


def post_request_with_rtk_compression_sync(
    sync_httpx_client: object,
    *,
    api_base: str,
    headers: dict[str, object],
    raw_body: str | bytes,
    litellm_params: Mapping[str, object] | None,
    timeout: float | httpx.Timeout,
    stream: bool,
    logging_obj: object,
    request_data: Mapping[str, object] | None = None,
) -> httpx.Response:
    """Sync counterpart of ``post_request_with_rtk_compression_async``."""
    model_label = model_label_from_litellm_params(litellm_params)
    call_id = _fallback_call_id(logging_obj, headers)
    compression = compress_request_body_result_for_litellm_params(
        litellm_params,
        headers,
        raw_body,
        model_label=model_label,
        request_data=request_data,
    )
    client = cast(_SyncPostClient, sync_httpx_client)
    try:
        response = client.post(
            url=api_base,
            headers=compression.headers,
            data=compression.content,
            timeout=timeout,
            stream=stream,
            logging_obj=logging_obj,
        )
    except httpx.HTTPStatusError as dict_error:
        if not _should_fallback_to_plain(
            compression,
            dict_error.response.status_code,
            dict_error.response.headers,
        ):
            raise
        dict_sha = cast(str, compression.dict_sha)
        record_zstd_dict_fallback(dict_sha, model_label, reason=RTK_ERROR_UNKNOWN_DICTIONARY)
        return _retry_plain_zstd_sync(
            client,
            api_base=api_base,
            headers=headers,
            raw_body=raw_body,
            litellm_params=litellm_params,
            model_label=model_label,
            request_data=request_data,
            timeout=timeout,
            stream=stream,
            logging_obj=logging_obj,
            dict_sha=dict_sha,
            call_id=call_id,
        )
    if _should_fallback_to_plain(
        compression,
        getattr(response, "status_code", None),
        getattr(response, "headers", None),
    ):
        dict_sha = cast(str, compression.dict_sha)
        record_zstd_dict_fallback(dict_sha, model_label, reason=RTK_ERROR_UNKNOWN_DICTIONARY)
        return _retry_plain_zstd_sync(
            client,
            api_base=api_base,
            headers=headers,
            raw_body=raw_body,
            litellm_params=litellm_params,
            model_label=model_label,
            request_data=request_data,
            timeout=timeout,
            stream=stream,
            logging_obj=logging_obj,
            dict_sha=dict_sha,
            call_id=call_id,
        )
    return response
