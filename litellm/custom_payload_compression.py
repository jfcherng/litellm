"""Per-model request payload compression helpers.

A deployment may set a top-level ``payload_compression`` field:

    payload_compression: zstd        # level 3
    payload_compression: zstd:5
    payload_compression: gzip        # level 1
    payload_compression: gzip:6

The router's deployment shaping copies the normalized setting into request
metadata under ``PAYLOAD_COMPRESSION_METADATA_KEY`` and the common HTTP call
handlers compress the JSON request body with it before posting.
"""

import gzip
from collections.abc import Mapping
from typing import Annotated, Final, TypeAlias

from pydantic import BeforeValidator

PAYLOAD_COMPRESSION_DEFAULT_LEVELS: Final[Mapping[str, int]] = {"gzip": 1, "zstd": 3}
PAYLOAD_COMPRESSION_LEVEL_RANGES: Final[Mapping[str, tuple[int, int]]] = {"gzip": (0, 9), "zstd": (1, 22)}
PAYLOAD_COMPRESSION_METADATA_KEY: Final = "_payload_compression"
_PAYLOAD_COMPRESSION_MIN_BYTES: Final = 1024


def parse_payload_compression(value: object) -> tuple[str, int] | None:
    """Parse ``payload_compression`` into ``(codec, level)``."""
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError(
            f"payload_compression must be a string like 'gzip', 'gzip:6', 'zstd' or 'zstd:5', got {value!r}"
        )
    normalized = value.strip().lower()
    if normalized in ("", "none", "null"):
        return None
    codec, sep, level_text = normalized.partition(":")
    if codec not in PAYLOAD_COMPRESSION_DEFAULT_LEVELS:
        raise ValueError(f"payload_compression codec must be 'gzip' or 'zstd', got {value!r}")
    if not sep:
        return codec, PAYLOAD_COMPRESSION_DEFAULT_LEVELS[codec]
    if not level_text.isdigit():
        raise ValueError(f"payload_compression level must be a non-negative integer, got {value!r}")
    level = int(level_text)
    low, high = PAYLOAD_COMPRESSION_LEVEL_RANGES[codec]
    if not low <= level <= high:
        raise ValueError(f"payload_compression {codec} level must be between {low} and {high}, got {value!r}")
    return codec, level


def normalize_payload_compression(value: object) -> str | None:
    """Normalize ``payload_compression`` without losing an explicit level."""
    parsed = parse_payload_compression(value)
    if parsed is None:
        return None
    codec, level = parsed
    if isinstance(value, str) and ":" not in value.strip():
        return codec
    return f"{codec}:{level}"


PayloadCompression: TypeAlias = Annotated[str | None, BeforeValidator(normalize_payload_compression)]


def _warn_invalid(exc: ValueError) -> None:
    from litellm._logging import verbose_logger

    verbose_logger.warning("Ignoring invalid %s; sending uncompressed", exc)


def _parse_setting(value: object) -> tuple[str, int] | None:
    try:
        return parse_payload_compression(value)
    except ValueError as exc:
        _warn_invalid(exc)
        return None


def _compress_zstd(raw: bytes, level: int) -> bytes:
    try:
        from compression import zstd as zstd_codec  # Python 3.14+
    except ImportError:
        from backports import zstd as zstd_codec
    return zstd_codec.compress(raw, level)


def _log_fallback(message: str, *args: object) -> None:
    from litellm._logging import verbose_logger

    verbose_logger.warning(message, *args)


def _log_compressed(mode: str, raw_size: int, compressed_size: int) -> None:
    from litellm._logging import verbose_logger

    verbose_logger.debug("compressed request body with %s: %d -> %d bytes", mode, raw_size, compressed_size)


def compress_request_body(
    payload_compression: object,
    headers: dict[str, object] | None,
    content: str | bytes | None,
) -> tuple[dict[str, object] | None, str | bytes | None]:
    setting = _parse_setting(payload_compression)
    if setting is None or content is None or not isinstance(content, (str, bytes, bytearray, memoryview)):
        return headers, content
    mode, level = setting
    header_items: list[tuple[str, str]] = []
    if headers is not None:
        header_items = [(str(key), str(value)) for key, value in headers.items()]
    lowered = {key.lower(): value for key, value in header_items}
    if "content-encoding" in lowered:
        return headers, content
    if "json" not in lowered.get("content-type", "").lower():
        return headers, content
    raw = content.encode("utf-8") if isinstance(content, str) else bytes(content)
    if len(raw) < _PAYLOAD_COMPRESSION_MIN_BYTES:
        return headers, content
    try:
        if mode == "zstd":
            compressed = _compress_zstd(raw, level)
        else:
            compressed = gzip.compress(raw, compresslevel=level, mtime=0)
    except Exception as exc:  # noqa: BLE001 - zstd backend may be absent
        if mode == "zstd":
            _log_fallback("payload_compression=zstd unavailable (%s); falling back to gzip", exc)
            mode = "gzip"
            compressed = gzip.compress(raw, compresslevel=PAYLOAD_COMPRESSION_DEFAULT_LEVELS["gzip"], mtime=0)
        else:
            _log_fallback("payload_compression=%s failed (%s); sending uncompressed", mode, exc)
            return headers, content
    if len(compressed) >= len(raw):
        return headers, content
    new_headers: dict[str, object] = {
        key: value for key, value in header_items if key.lower() not in ("content-length", "transfer-encoding")
    }
    new_headers["Content-Encoding"] = mode
    _log_compressed(mode, len(raw), len(compressed))
    return new_headers, compressed


def _setting_from_litellm_params(litellm_params: Mapping[str, object] | None) -> object:
    if not isinstance(litellm_params, Mapping):
        return None
    for key in ("metadata", "litellm_metadata"):
        bucket = litellm_params.get(key)
        if isinstance(bucket, Mapping) and PAYLOAD_COMPRESSION_METADATA_KEY in bucket:
            return bucket.get(PAYLOAD_COMPRESSION_METADATA_KEY)
    return None


def compress_request_body_for_litellm_params(
    litellm_params: Mapping[str, object] | None,
    headers: dict[str, object] | None,
    content: str | bytes | None,
) -> tuple[dict[str, object] | None, str | bytes | None]:
    return compress_request_body(_setting_from_litellm_params(litellm_params), headers, content)
