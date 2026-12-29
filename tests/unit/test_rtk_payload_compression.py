import asyncio
import base64
import gzip
import hashlib
import json
import logging
import threading
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import httpx
import pytest
from pydantic import ValidationError

from litellm.llms.custom_httpx.llm_http_handler import BaseLLMHTTPHandler
from litellm.proxy._types import ConfigYAML, ModelParams
from litellm.router_python_host import python_host
from litellm.router_rust.invoke.shaping import Shaping, update_kwargs_with_deployment
from litellm.rtk_payload_compression import (
    RTK_PAYLOAD_COMPRESSION_ASYNC_MIN_BYTES_ENV,
    RTK_PAYLOAD_COMPRESSION_DEFAULT_ASYNC_MIN_BYTES,
    RTK_PAYLOAD_COMPRESSION_DICT_METADATA_KEY,
    RTK_PAYLOAD_COMPRESSION_METADATA_KEY,
    RtkPayloadCompressionResult,
    compress_request_body,
    compress_request_body_for_litellm_params,
    normalize_rtk_payload_compression,
    normalize_rtk_payload_compression_dict,
    parse_rtk_payload_compression,
    parse_rtk_zstd_dict_header,
    post_request_with_rtk_compression_async,
)
from litellm.types.router import Deployment, LiteLLM_Params, ModelInfo, updateDeployment, updateLiteLLMParams
from litellm.utils import get_non_default_completion_params


@pytest.fixture(autouse=True)
def _reset_rtk_compression_state():
    from litellm import rtk_payload_compression as rpc

    def clear() -> None:
        rpc._warned_keys.clear()
        rpc._cooldowns.clear()
        rpc._snapshots.clear()
        rpc._zstd_dict_cache.clear()
        rpc._zstd_digested_cache.clear()
        rpc._zstd_dict_failures.clear()
        rpc._reset_shadow_stats()

    clear()
    yield
    clear()


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (None, None),
        ("", None),
        ("none", None),
        (" NULL ", None),
        ("zstd", ("zstd", 3)),
        (" ZSTD ", ("zstd", 3)),
        ("zstd:1", ("zstd", 1)),
        ("zstd:5", ("zstd", 5)),
        ("zstd:05", ("zstd", 5)),
        ("zstd:22", ("zstd", 22)),
        ("gzip", ("gzip", 1)),
        ("GZIP:0", ("gzip", 0)),
        ("gzip:6", ("gzip", 6)),
        ("gzip:9", ("gzip", 9)),
    ],
)
def test_parse_rtk_payload_compression_accepts_valid_settings(value: object, expected: tuple[str, int] | None):
    assert parse_rtk_payload_compression(value) == expected


@pytest.mark.parametrize(
    "value",
    ["lz4", "zstd:0", "zstd:23", "gzip:10", "gzip:-1", "gzip:", "zstd:abc", "zstd:5:1", " zstd : 5 ", 5],
)
def test_parse_rtk_payload_compression_rejects_invalid_settings(value: object):
    with pytest.raises(ValueError):
        parse_rtk_payload_compression(value)


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (None, None),
        ("", None),
        ("none", None),
        ("zstd", "zstd"),
        (" ZSTD:05 ", "zstd:5"),
        ("gzip:6", "gzip:6"),
        ("gzip", "gzip"),
    ],
)
def test_normalize_rtk_payload_compression(value: object, expected: str | None):
    assert normalize_rtk_payload_compression(value) == expected


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (None, None),
        ("", None),
        ("none", None),
        ("zstd", "zstd"),
        (" ZSTD:05 ", "zstd:5"),
        ("gzip:6", "gzip:6"),
    ],
)
def test_pydantic_models_normalize_rtk_payload_compression(value: object, expected: str | None):
    deployment = Deployment(
        model_name="test-model",
        litellm_params=LiteLLM_Params(model="hosted_vllm/test-model", rtk_payload_compression=value),
        model_info=ModelInfo(),
    )
    assert deployment.litellm_params.rtk_payload_compression == expected
    assert deployment.model_dump()["litellm_params"]["rtk_payload_compression"] == expected

    update = updateDeployment(litellm_params=updateLiteLLMParams(rtk_payload_compression=value))
    assert update.litellm_params is not None
    assert update.litellm_params.rtk_payload_compression == expected

    model_params = ModelParams(model_name="test-model", litellm_params={"rtk_payload_compression": value})
    assert model_params.litellm_params["rtk_payload_compression"] == expected


@pytest.mark.parametrize("value", ["lz4", "zstd:0", "zstd:23", "gzip:10", "gzip:", "zstd:5:1", 5])
def test_pydantic_models_reject_invalid_rtk_payload_compression(value: object):
    with pytest.raises(ValidationError):
        Deployment(
            model_name="test-model",
            litellm_params=LiteLLM_Params(model="hosted_vllm/test-model", rtk_payload_compression=value),
            model_info=ModelInfo(),
        )
    with pytest.raises(ValidationError):
        updateDeployment(litellm_params=updateLiteLLMParams(rtk_payload_compression=value))
    with pytest.raises(ValidationError):
        ModelParams(model_name="test-model", litellm_params={"rtk_payload_compression": value})


def test_config_yaml_validates_nested_rtk_payload_compression():
    parsed = ConfigYAML.model_validate(
        {
            "model_list": [
                {
                    "model_name": "test-model",
                    "litellm_params": {"rtk_payload_compression": " ZSTD:05 "},
                },
            ]
        }
    )
    assert parsed.model_list is not None
    assert parsed.model_list[0].litellm_params["rtk_payload_compression"] == "zstd:5"

    with pytest.raises(ValidationError):
        ConfigYAML.model_validate(
            {
                "model_list": [
                    {
                        "model_name": "test-model",
                        "litellm_params": {"rtk_payload_compression": "lz4"},
                    },
                ]
            }
        )


def test_rtk_payload_compression_is_not_forwarded_as_provider_param():
    result = get_non_default_completion_params({"rtk_payload_compression": "zstd:5", "a_provider_specific_param": 1})

    assert result == {"a_provider_specific_param": 1}


def _shaping() -> Shaping:
    return Shaping(
        default_litellm_params={},
        timeout=None,
        explicit_timeout=None,
        request_timeout=None,
        stream_timeout=None,
        cache_responses=False,
        host=python_host,
    )


@pytest.mark.parametrize(
    ("deployment_value", "expected"),
    [
        ("zstd:5", "zstd:5"),
        ("gzip", "gzip"),
        (" ZSTD:07 ", "zstd:7"),
        ("", None),
        (None, None),
    ],
)
def test_shaping_sets_request_metadata_and_strips_client_override(deployment_value: str | None, expected: str | None):
    litellm_params: dict[str, object] = {"model": "hosted_vllm/test-model"}
    if deployment_value is not None:
        litellm_params["rtk_payload_compression"] = deployment_value
    deployment: dict[str, object] = {
        "model_name": "test-model",
        "litellm_params": litellm_params,
        "model_info": {},
    }
    kwargs: dict[str, object] = {
        "model": "test-model",
        "metadata": {"caller": "value", RTK_PAYLOAD_COMPRESSION_METADATA_KEY: "gzip:9"},
        "rtk_payload_compression": "gzip:9",
    }

    update_kwargs_with_deployment(_shaping(), deployment, kwargs, usage=None)

    metadata = kwargs["metadata"]
    assert isinstance(metadata, dict)
    assert metadata["caller"] == "value"
    assert metadata.get(RTK_PAYLOAD_COMPRESSION_METADATA_KEY) == expected
    assert "rtk_payload_compression" not in kwargs


def test_shaping_ignores_compression_settings_outside_litellm_params():
    deployment: dict[str, object] = {
        "model_name": "test-model",
        "litellm_params": {"model": "hosted_vllm/test-model"},
        "model_info": {},
        "rtk_payload_compression": "zstd:5",
        "payload_compression": "gzip:6",
    }
    kwargs: dict[str, object] = {"model": "test-model"}

    update_kwargs_with_deployment(_shaping(), deployment, kwargs, usage=None)

    metadata = kwargs["metadata"]
    assert isinstance(metadata, dict)
    assert RTK_PAYLOAD_COMPRESSION_METADATA_KEY not in metadata
    assert "rtk_payload_compression" not in kwargs


def _json_body() -> str:
    return json.dumps(
        {"messages": [{"role": "user", "content": "hello world " * 300}]},
        separators=(",", ":"),
    )


def _decompress(encoding: str, body: bytes) -> bytes:
    if encoding == "gzip":
        return gzip.decompress(body)
    try:
        from compression import zstd as zstd_codec
    except ImportError:
        from backports import zstd as zstd_codec
    return zstd_codec.decompress(body)


@pytest.mark.parametrize(
    ("setting", "expected_encoding"),
    [
        ("gzip", "gzip"),
        ("gzip:6", "gzip"),
        ("zstd", "zstd"),
        ("zstd:5", "zstd"),
    ],
)
def test_compress_request_body_compresses_json_and_updates_headers(setting: str, expected_encoding: str):
    body = _json_body()
    headers: dict[str, object] = {
        "content-type": "application/json",
        "content-length": str(len(body)),
        "transfer-encoding": "chunked",
        "x-request-id": "abc",
    }

    out_headers, out_body = compress_request_body(setting, headers, body)

    assert out_headers is not None
    assert isinstance(out_body, bytes)
    assert out_headers["Content-Encoding"] == expected_encoding
    assert out_headers["content-type"] == "application/json"
    assert out_headers["x-request-id"] == "abc"
    lowered = {key.lower() for key in out_headers}
    assert "content-length" not in lowered
    assert "transfer-encoding" not in lowered
    assert len(out_body) < len(body.encode("utf-8"))
    assert _decompress(expected_encoding, out_body) == body.encode("utf-8")


def test_compress_request_body_skips_requests_that_should_not_be_compressed():
    body = _json_body()
    headers: dict[str, object] = {"content-type": "application/json"}
    cases: list[tuple[str, dict[str, object], str | bytes | None]] = [
        ("none_setting", headers, body),
        ("no_content", headers, None),
        ("small_body", headers, '{"hello":"world"}'),
        ("non_json", {"content-type": "text/plain"}, body),
        ("existing_encoding", {"content-type": "application/json", "Content-Encoding": "br"}, body),
    ]

    for name, case_headers, case_body in cases:
        if name == "none_setting":
            out_headers, out_body = compress_request_body(None, case_headers, case_body)
        else:
            out_headers, out_body = compress_request_body("zstd", case_headers, case_body)
        assert out_headers is case_headers, name
        assert out_body is case_body, name


@pytest.mark.parametrize("setting", ["gzip", "zstd"])
def test_compress_request_body_skips_incompressible_body(setting: str):
    body = b"".join(hashlib.sha256(i.to_bytes(4, "big")).digest() for i in range(256))
    headers: dict[str, object] = {"content-type": "application/json"}

    out_headers, out_body = compress_request_body(setting, headers, body)

    assert out_headers is headers
    assert out_body is body


def test_compress_request_body_skips_invalid_runtime_setting():
    body = _json_body()
    headers: dict[str, object] = {"content-type": "application/json"}

    out_headers, out_body = compress_request_body("lz4", headers, body)

    assert out_headers is headers
    assert out_body is body


@pytest.mark.parametrize(
    ("litellm_params", "expected_encoding"),
    [
        ({"metadata": {RTK_PAYLOAD_COMPRESSION_METADATA_KEY: "zstd:5"}}, "zstd"),
        ({"litellm_metadata": {RTK_PAYLOAD_COMPRESSION_METADATA_KEY: "gzip:6"}}, "gzip"),
        ({"metadata": {}, "litellm_metadata": {RTK_PAYLOAD_COMPRESSION_METADATA_KEY: "zstd"}}, "zstd"),
        ({"metadata": {}}, None),
        ({"metadata": {}, "litellm_metadata": {}}, None),
        (None, None),
    ],
)
def test_compress_request_body_for_litellm_params_reads_request_metadata(
    litellm_params: dict[str, object] | None, expected_encoding: str | None
):
    body = _json_body()
    headers: dict[str, object] = {"content-type": "application/json"}

    out_headers, out_body = compress_request_body_for_litellm_params(litellm_params, headers, body)

    if expected_encoding is None:
        assert out_headers is headers
        assert out_body is body
    else:
        assert out_headers is not None
        assert isinstance(out_body, bytes)
        assert out_headers["Content-Encoding"] == expected_encoding
        assert _decompress(expected_encoding, out_body) == body.encode("utf-8")


def test_shaped_metadata_drives_compression_in_handler_helper():
    body = _json_body()
    deployment: dict[str, object] = {
        "model_name": "test-model",
        "litellm_params": {
            "model": "hosted_vllm/test-model",
            "rtk_payload_compression": "zstd:5",
        },
        "model_info": {},
    }
    kwargs: dict[str, object] = {"model": "test-model"}
    update_kwargs_with_deployment(_shaping(), deployment, kwargs, usage=None)

    assert isinstance(kwargs["metadata"], dict)
    out_headers, out_body = compress_request_body_for_litellm_params(
        {"metadata": kwargs["metadata"]},
        {"content-type": "application/json"},
        body,
    )

    assert out_headers is not None
    assert isinstance(out_body, bytes)
    assert out_headers["Content-Encoding"] == "zstd"
    assert _decompress("zstd", out_body) == body.encode("utf-8")


_HEX64_LOWER = "0123456789abcdef" * 4
_HEX64_UPPER = _HEX64_LOWER.upper()


def _zstd_codec():
    try:
        from compression import zstd as codec
    except ImportError:
        try:
            from backports import zstd as codec
        except ImportError:
            pytest.skip("zstd module unavailable")
    if not hasattr(codec, "train_dict") or not hasattr(codec, "ZstdDict"):
        pytest.skip("zstd dictionary API unavailable")
    return codec


def _recording_zstd_codec(levels: list[int]):
    codec = _zstd_codec()

    class RecordingCodec:
        @staticmethod
        def compress(data: bytes, level: int, *, zstd_dict: object | None = None) -> bytes:
            levels.append(level)
            return codec.compress(data, level, zstd_dict=zstd_dict)

    return RecordingCodec


def _body_with_base64_image(total_len: int, image_bytes: int = 1000) -> bytes:
    prefix = b'{"a":"data:image/png;base64,'
    mid = b'","pad":"'
    suffix = b'"}'
    filler_len = total_len - len(prefix) - image_bytes - len(mid) - len(suffix)
    assert filler_len >= 0
    return prefix + b"A" * image_bytes + mid + b"x" * filler_len + suffix


def _large_base64_image() -> str:
    return base64.b64encode(bytes(range(256)) * 20).decode()


def test_base64_image_bytes_detects_data_uri_and_anthropic_blocks():
    from litellm.rtk_payload_compression import _base64_image_bytes

    data_uri = b'{"url":"data:image/png;base64,QUJDRA=="}'
    assert _base64_image_bytes(data_uri) == len("QUJDRA==")

    anthropic = b'{ "type" : "base64", "media_type" : "image/jpeg", "data" : "QUJDRA==" }'
    assert _base64_image_bytes(anthropic) == len("QUJDRA==")

    assert _base64_image_bytes(_json_body().encode()) == 0


def test_image_heavy_payload_uses_fast_zstd_level(monkeypatch):
    from litellm import rtk_payload_compression as rpc

    levels: list[int] = []
    monkeypatch.setattr(rpc, "_load_zstd_codec", lambda: _recording_zstd_codec(levels))
    body = _body_with_base64_image(2500, 1000)

    out_headers, out_body = compress_request_body("zstd:5", {"content-type": "application/json"}, body)

    assert out_headers is not None and isinstance(out_body, bytes)
    assert levels == [2]
    assert _decompress("zstd", out_body) == body


def test_image_heavy_payload_does_not_raise_lower_zstd_level(monkeypatch):
    from litellm import rtk_payload_compression as rpc

    levels: list[int] = []
    monkeypatch.setattr(rpc, "_load_zstd_codec", lambda: _recording_zstd_codec(levels))
    body = _body_with_base64_image(2500, 1000)

    out_headers, out_body = compress_request_body("zstd:1", {"content-type": "application/json"}, body)

    assert out_headers is not None and isinstance(out_body, bytes)
    assert levels == [1]


def test_image_fraction_below_threshold_keeps_configured_zstd_level(monkeypatch):
    from litellm import rtk_payload_compression as rpc

    levels: list[int] = []
    monkeypatch.setattr(rpc, "_load_zstd_codec", lambda: _recording_zstd_codec(levels))
    body = _body_with_base64_image(2501, 1000)

    out_headers, out_body = compress_request_body("zstd:5", {"content-type": "application/json"}, body)

    assert out_headers is not None and isinstance(out_body, bytes)
    assert levels == [5]


def test_anthropic_image_block_uses_fast_zstd_level(monkeypatch):
    from litellm import rtk_payload_compression as rpc

    levels: list[int] = []
    monkeypatch.setattr(rpc, "_load_zstd_codec", lambda: _recording_zstd_codec(levels))
    body = json.dumps(
        {
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "describe this"},
                        {
                            "type": "image",
                            "source": {
                                "type": "base64",
                                "media_type": "image/png",
                                "data": _large_base64_image(),
                            },
                        },
                    ],
                }
            ]
        },
        separators=(",", ":"),
    )

    out_headers, out_body = compress_request_body("zstd:5", {"content-type": "application/json"}, body)

    assert out_headers is not None and isinstance(out_body, bytes)
    assert levels == [2]
    assert _decompress("zstd", out_body) == body.encode("utf-8")


def test_base64_image_bytes_from_request_data_counts_supported_shapes():
    from litellm.rtk_payload_compression import _base64_image_bytes_from_request_data

    openai_b64 = base64.b64encode(b"x" * 100).decode()
    anthropic_b64 = base64.b64encode(b"y" * 55).decode()
    request_data = {
        "messages": [
            {"role": "user", "content": "text only"},
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": "https://example.com/a.png"}},
                    {
                        "type": "image_url",
                        "image_url": {"url": "data:image/png;base64," + openai_b64},
                    },
                    {"type": "input_image", "image_url": "data:image/jpeg;base64," + openai_b64},
                    {
                        "type": "tool_result",
                        "content": [
                            {
                                "type": "image",
                                "source": {
                                    "type": "base64",
                                    "media_type": "image/jpeg",
                                    "data": anthropic_b64,
                                },
                            },
                            {
                                "type": "image",
                                "source": {
                                    "type": "base64",
                                    "media_type": "application/pdf",
                                    "data": "ignored",
                                },
                            },
                        ],
                    },
                ],
            },
        ],
        "tools": [{"type": "function", "function": {"name": "tool"}}],
    }

    assert _base64_image_bytes_from_request_data(request_data) == (
        len(openai_b64) * 2 + len(anthropic_b64)
    )
    assert _base64_image_bytes_from_request_data(SimpleNamespace()) is None
    assert _base64_image_bytes_from_request_data({"input": "no messages"}) is None
    assert _base64_image_bytes_from_request_data({"messages": "not a list"}) is None


def test_request_data_fast_path_avoids_raw_scan(monkeypatch):
    from litellm import rtk_payload_compression as rpc

    levels: list[int] = []
    monkeypatch.setattr(rpc, "_load_zstd_codec", lambda: _recording_zstd_codec(levels))

    def fail_raw_scan(raw: bytes) -> int:
        raise AssertionError("raw body scan should not run when request_data has messages")

    monkeypatch.setattr(rpc, "_base64_image_bytes", fail_raw_scan)
    image_b64 = _large_base64_image()
    request_data = {
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64," + image_b64}}
                ],
            }
        ]
    }
    body = json.dumps(request_data, separators=(",", ":"))

    out_headers, out_body = compress_request_body(
        "zstd:5",
        {"content-type": "application/json"},
        body,
        request_data=request_data,
    )

    assert out_headers is not None and isinstance(out_body, bytes)
    assert levels == [2]
    assert _decompress("zstd", out_body) == body.encode("utf-8")


@pytest.mark.asyncio
async def test_make_common_async_call_passes_request_data_to_compression(monkeypatch):
    from litellm import rtk_payload_compression as rpc

    levels: list[int] = []
    monkeypatch.setattr(rpc, "_load_zstd_codec", lambda: _recording_zstd_codec(levels))

    def fail_raw_scan(raw: bytes) -> int:
        raise AssertionError("raw body scan should not run from the HTTP handler fast path")

    monkeypatch.setattr(rpc, "_base64_image_bytes", fail_raw_scan)
    image_b64 = _large_base64_image()
    data: dict[str, object] = {
        "model": "m",
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64," + image_b64}}
                ],
            }
        ],
    }
    client = Mock()
    client.post = AsyncMock(return_value=_http_response(200))
    handler = BaseLLMHTTPHandler()

    result = await handler._make_common_async_call(
        async_httpx_client=client,
        provider_config=_provider_config(),
        api_base="http://upstream/v1/chat/completions",
        headers={"content-type": "application/json"},
        data=data,
        timeout=5.0,
        litellm_params={"metadata": {RTK_PAYLOAD_COMPRESSION_METADATA_KEY: "zstd:5"}},
        logging_obj=SimpleNamespace(litellm_call_id="fast-image-call"),
    )

    assert result.status_code == 200
    assert levels == [2]
    posted = client.post.await_args.kwargs
    assert _lower_headers(posted["headers"])["content-encoding"] == "zstd"
    assert json.loads(_decompress("zstd", posted["data"])) == data


def test_unsupported_request_data_falls_back_to_raw_scan(monkeypatch):
    from litellm import rtk_payload_compression as rpc

    levels: list[int] = []
    monkeypatch.setattr(rpc, "_load_zstd_codec", lambda: _recording_zstd_codec(levels))
    original_scan = rpc._base64_image_bytes
    scans: list[int] = []

    def counting_scan(raw: bytes) -> int:
        scans.append(len(raw))
        return original_scan(raw)

    monkeypatch.setattr(rpc, "_base64_image_bytes", counting_scan)
    body = _body_with_base64_image(2500, 1000)

    out_headers, out_body = compress_request_body(
        "zstd:5",
        {"content-type": "application/json"},
        body,
        request_data={"input": "not a chat request"},
    )

    assert out_headers is not None and isinstance(out_body, bytes)
    assert levels == [2]
    assert scans == [len(body)]


def test_request_data_detection_stops_once_min_bytes_reached():
    from litellm.rtk_payload_compression import _base64_image_bytes_from_request_data

    first_b64 = "A" * 500
    second_b64 = "B" * 700
    request_data = {
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {"url": "data:image/png;base64," + first_b64},
                    },
                    {
                        "type": "image_url",
                        "image_url": {"url": "data:image/png;base64," + second_b64},
                    },
                ],
            }
        ]
    }

    assert _base64_image_bytes_from_request_data(request_data) == 1200
    early = _base64_image_bytes_from_request_data(request_data, min_bytes=500)
    assert early is not None and 500 <= early < 1200


def test_large_raw_fallback_uses_sampled_estimator(monkeypatch):
    from litellm import rtk_payload_compression as rpc

    levels: list[int] = []
    monkeypatch.setattr(rpc, "_load_zstd_codec", lambda: _recording_zstd_codec(levels))

    def fail_exact_scan(raw: bytes) -> int:
        raise AssertionError("large fallback should use sampled estimator, not full scan")

    monkeypatch.setattr(rpc, "_base64_image_bytes", fail_exact_scan)
    image_heavy = _body_with_base64_image(200_000, 100_000)
    assert len(image_heavy) > rpc._RTK_PAYLOAD_COMPRESSION_RAW_EXACT_SCAN_MAX_BYTES

    out_headers, out_body = compress_request_body("zstd:5", {"content-type": "application/json"}, image_heavy)

    assert out_headers is not None and isinstance(out_body, bytes)
    assert levels == [2]


def test_large_raw_fallback_estimator_keeps_level_for_text_or_small_image(monkeypatch):
    from litellm import rtk_payload_compression as rpc

    levels: list[int] = []
    monkeypatch.setattr(rpc, "_load_zstd_codec", lambda: _recording_zstd_codec(levels))

    def fail_exact_scan(raw: bytes) -> int:
        raise AssertionError("large fallback should use sampled estimator, not full scan")

    monkeypatch.setattr(rpc, "_base64_image_bytes", fail_exact_scan)
    text = b"hello world this is plain text " * 5000
    text_only = b'{"a":"' + text + b'"}'
    quarter_image = b'{"a":"data:image/png;base64,' + b"A" * 50_000 + b'","b":"' + text + b'"}'
    assert len(text_only) > rpc._RTK_PAYLOAD_COMPRESSION_RAW_EXACT_SCAN_MAX_BYTES

    for body in (text_only, quarter_image):
        out_headers, out_body = compress_request_body("zstd:5", {"content-type": "application/json"}, body)
        assert out_headers is not None and isinstance(out_body, bytes)

    assert levels == [5, 5]


def _shadow_stats() -> dict[str, int]:
    from litellm import rtk_payload_compression as rpc

    state = rpc._shadow_state
    with state.lock:
        return {
            "requests": state.requests,
            "total_bytes": state.total_bytes,
            "hit_bytes": state.hit_bytes,
            "miss_bytes": state.miss_bytes,
            "chunk_hits": state.chunk_hits,
            "chunk_misses": state.chunk_misses,
            "evictions": state.evictions,
            "seen_bytes": state.seen_bytes,
        }


def test_shadow_chunk_stats_disabled_by_default(monkeypatch):
    monkeypatch.delenv("RTK_PAYLOAD_COMPRESSION_SHADOW_ENABLED", raising=False)
    body = b'{"a":"' + b"a" * 4096 + b'"}'
    compress_request_body("zstd:5", {"content-type": "application/json"}, body)
    assert _shadow_stats()["requests"] == 0


def test_shadow_chunk_stats_counts_hit_and_miss_bytes(monkeypatch):
    from litellm import rtk_payload_compression as rpc

    monkeypatch.setenv("RTK_PAYLOAD_COMPRESSION_SHADOW_ENABLED", "1")
    monkeypatch.setenv("RTK_PAYLOAD_COMPRESSION_SHADOW_CHUNK_BYTES", "1024")
    monkeypatch.setenv("RTK_PAYLOAD_COMPRESSION_SHADOW_CACHE_BYTES", "10000")
    monkeypatch.setattr(rpc, "RTK_PAYLOAD_COMPRESSION_SHADOW_LOG_INTERVAL_SECONDS", 9999.0)
    headers = {"content-type": "application/json"}

    chunk_a = b"a" * 1024
    chunk_b = b"b" * 1024
    chunk_c = b"c" * 1024
    body_a = chunk_a + chunk_b
    body_b = chunk_a + chunk_c
    small = chunk_a[:512]
    for body in (body_a, body_a, body_b, small):
        out_headers, out_body = compress_request_body("zstd:5", headers, body)
        assert out_headers is not None and isinstance(out_body, bytes)

    stats = _shadow_stats()
    assert stats["requests"] == 3
    assert stats["total_bytes"] == 2048 + 2048 + 2048
    assert stats["miss_bytes"] == 2048 + 1024
    assert stats["hit_bytes"] == 2048 + 1024
    assert stats["chunk_misses"] == 3
    assert stats["chunk_hits"] == 3
    assert stats["evictions"] == 0


def test_shadow_chunk_stats_lru_evicts_old_chunks(monkeypatch):
    from litellm import rtk_payload_compression as rpc

    monkeypatch.setenv("RTK_PAYLOAD_COMPRESSION_SHADOW_ENABLED", "true")
    monkeypatch.setenv("RTK_PAYLOAD_COMPRESSION_SHADOW_CHUNK_BYTES", "1024")
    monkeypatch.setenv("RTK_PAYLOAD_COMPRESSION_SHADOW_CACHE_BYTES", "1024")
    monkeypatch.setattr(rpc, "RTK_PAYLOAD_COMPRESSION_SHADOW_LOG_INTERVAL_SECONDS", 9999.0)
    headers = {"content-type": "application/json"}

    for body in (b"a" * 1024, b"b" * 1024, b"a" * 1024):
        compress_request_body("zstd:5", headers, body)

    stats = _shadow_stats()
    assert stats["chunk_misses"] == 3
    assert stats["chunk_hits"] == 0
    assert stats["evictions"] == 2
    assert stats["seen_bytes"] == 1024


def test_shadow_chunk_stats_dump_path_records_chunk_hashes(monkeypatch, tmp_path):
    from litellm import rtk_payload_compression as rpc

    dump_base = tmp_path / "shadow_chunks"
    monkeypatch.setenv("RTK_PAYLOAD_COMPRESSION_SHADOW_ENABLED", "1")
    monkeypatch.setenv("RTK_PAYLOAD_COMPRESSION_SHADOW_CHUNK_BYTES", "1024")
    monkeypatch.setenv("RTK_PAYLOAD_COMPRESSION_SHADOW_CACHE_BYTES", "10000")
    monkeypatch.setenv("RTK_PAYLOAD_COMPRESSION_SHADOW_DUMP_PATH", str(dump_base))
    monkeypatch.setattr(rpc, "RTK_PAYLOAD_COMPRESSION_SHADOW_LOG_INTERVAL_SECONDS", 9999.0)
    headers = {"content-type": "application/json"}

    body_a = b"a" * 1024 + b"b" * 700
    body_b = b"a" * 1024 + b"c" * 1024
    compress_request_body("zstd:5", headers, body_a)
    compress_request_body("zstd:5", headers, body_b)

    dump_files = list(tmp_path.glob("shadow_chunks.*.jsonl"))
    assert len(dump_files) == 1
    records = [json.loads(line) for line in dump_files[0].read_text().splitlines()]
    assert len(records) == 2
    assert records[0]["raw_bytes"] == len(body_a)
    assert [size for _, size in records[0]["chunks"]] == [1024, 700]
    assert all(len(digest) == 32 for digest, _ in records[0]["chunks"])
    assert [size for _, size in records[1]["chunks"]] == [1024, 1024]
    assert records[0]["chunks"][0][0] == records[1]["chunks"][0][0]


def test_shadow_chunk_stats_logs_snapshot(monkeypatch):
    from litellm import rtk_payload_compression as rpc

    monkeypatch.setenv("RTK_PAYLOAD_COMPRESSION_SHADOW_ENABLED", "1")
    monkeypatch.setenv("RTK_PAYLOAD_COMPRESSION_SHADOW_CHUNK_BYTES", "1024")
    monkeypatch.setenv("RTK_PAYLOAD_COMPRESSION_SHADOW_CACHE_BYTES", "10000")
    monkeypatch.setattr(rpc, "RTK_PAYLOAD_COMPRESSION_SHADOW_LOG_INTERVAL_SECONDS", 0.0)
    logs: list[str] = []

    def capture_log(message: str, *args: object) -> None:
        logs.append(message % args if args else message)

    monkeypatch.setattr(rpc, "_log_fallback", capture_log)
    headers = {"content-type": "application/json"}
    body = b"a" * 1024 + b"b" * 1024

    compress_request_body("zstd:5", headers, body)
    compress_request_body("zstd:5", headers, body)

    snapshot_lines = [line for line in logs if line.startswith("RTK_SHADOW_STATS ")]
    assert len(snapshot_lines) == 1
    snap = json.loads(snapshot_lines[0].split("RTK_SHADOW_STATS ", 1)[1])
    assert snap["requests"] == 2
    assert snap["total_bytes"] == 4096
    assert snap["hit_bytes"] == 2048
    assert snap["hit_rate_bytes"] == 0.5
    assert snap["chunk_bytes"] == 1024
    assert snap["cache_cap_bytes"] == 10000


def test_image_heavy_payload_keeps_configured_gzip_level(monkeypatch):
    from litellm import rtk_payload_compression as rpc

    calls: list[int] = []
    real_compress = rpc.gzip.compress

    def recording_compress(data: bytes, compresslevel: int = 9, mtime: int = 0) -> bytes:
        calls.append(compresslevel)
        return real_compress(data, compresslevel=compresslevel, mtime=mtime)

    monkeypatch.setattr(rpc.gzip, "compress", recording_compress)
    body = _body_with_base64_image(2500, 1000)

    out_headers, out_body = compress_request_body("gzip:6", {"content-type": "application/json"}, body)

    assert out_headers is not None and isinstance(out_body, bytes)
    assert calls == [6]


def _dict_samples(seed: str = "hello world") -> list[bytes]:
    return [
        json.dumps(
            {"messages": [{"role": "user", "content": f"{seed} sample {i} " * 8}]},
            separators=(",", ":"),
        ).encode()
        for i in range(64)
    ]


def _trained_dict(codec, seed: str = "hello world"):
    return codec.train_dict(_dict_samples(seed), 1024)


def _setup_dict_dir(
    tmp_path,
    *,
    name: str = "deepseek-v1",
    manifest: bool = True,
    corrupt_manifest: bool = False,
    corrupt_dict: bool = False,
    seed: str = "hello world",
) -> tuple[str, bytes, object]:
    codec = _zstd_codec()
    trained = _trained_dict(codec, seed)
    dict_bytes = b"this is not a zstd dictionary" if corrupt_dict else trained.dict_content
    sha = hashlib.sha256(dict_bytes).hexdigest()
    (tmp_path / f"{name}.dict").write_bytes(dict_bytes)
    if manifest:
        manifest_path = tmp_path / "manifest.json"
        if corrupt_manifest:
            manifest_path.write_text("{not json")
        else:
            manifest_data = {
                "version": 1,
                "dicts": [
                    {
                        "name": name,
                        "sha256": sha,
                        "size": len(dict_bytes),
                        "dict_id": getattr(trained, "dict_id", 0),
                        "level": 6,
                        "trained_at": "2026-12-28",
                        "ratio": 3.4,
                    }
                ],
            }
            manifest_path.write_text(json.dumps(manifest_data))
    return sha, dict_bytes, trained


def _zstd_decompress_with_dict(codec, data: bytes, dict_bytes: bytes) -> bytes:
    return codec.decompress(data, zstd_dict=codec.ZstdDict(dict_bytes).as_digested_dict)


def _lower_headers(headers: dict[str, object]) -> dict[str, object]:
    return {str(key).lower(): value for key, value in headers.items()}


def _provider_config(*, should_retry: bool = False) -> Mock:
    config = Mock()
    config.max_retry_on_unprocessable_entity_error = 1
    config.should_retry_llm_api_inside_llm_translation_on_http_error = Mock(return_value=should_retry)
    config.transform_request_on_unprocessable_entity_error = Mock(side_effect=lambda e, request_data: request_data)
    config.get_error_class = Mock(
        side_effect=lambda error_message, status_code, headers: RuntimeError(f"provider error {status_code}")
    )
    return config


def _http_response(status_code: int, headers: dict[str, str] | None = None) -> httpx.Response:
    return httpx.Response(status_code, headers=headers, content=b'{"error":"x"}')


def _http_status_error(status_code: int, headers: dict[str, str] | None = None) -> httpx.HTTPStatusError:
    request = httpx.Request("POST", "http://upstream/v1/chat/completions")
    response = httpx.Response(status_code, headers=headers, request=request, content=b'{"error":"x"}')
    return httpx.HTTPStatusError(f"HTTP {status_code}", request=request, response=response)


def _metric_sample(name: str, labels: dict[str, str]) -> float:
    from prometheus_client import REGISTRY

    value = REGISTRY.get_sample_value(name, labels)
    return 0.0 if value is None else value


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (None, None),
        ("", None),
        ("none", None),
        (" NONE ", None),
        ("sha256:" + _HEX64_LOWER, "sha256:" + _HEX64_LOWER),
        (_HEX64_LOWER, "sha256:" + _HEX64_LOWER),
        (_HEX64_UPPER, "sha256:" + _HEX64_LOWER),
        (" SHA256:" + _HEX64_UPPER + " ", "sha256:" + _HEX64_LOWER),
    ],
)
def test_parse_rtk_zstd_dict_header(value: object, expected: str | None):
    assert parse_rtk_zstd_dict_header(value) == expected


@pytest.mark.parametrize("value", ["sha256:abc", "sha256:", "not-a-sha", 5])
def test_parse_rtk_zstd_dict_header_rejects_invalid_values(value: object):
    with pytest.raises(ValueError):
        parse_rtk_zstd_dict_header(value)


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (None, None),
        ("", None),
        (" none ", None),
        ("NULL", None),
        ("deepseek-v1", "deepseek-v1"),
        (" deepseek-v1 ", "deepseek-v1"),
        (_HEX64_LOWER, "sha256:" + _HEX64_LOWER),
        (_HEX64_UPPER, "sha256:" + _HEX64_LOWER),
        ("sha256:" + _HEX64_LOWER, "sha256:" + _HEX64_LOWER),
        (" SHA256:" + _HEX64_UPPER + " ", "sha256:" + _HEX64_LOWER),
    ],
)
def test_normalize_rtk_payload_compression_dict(value: object, expected: str | None):
    assert normalize_rtk_payload_compression_dict(value) == expected


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (None, None),
        ("", None),
        ("none", None),
        ("deepseek-v1", "deepseek-v1"),
        (_HEX64_LOWER, "sha256:" + _HEX64_LOWER),
        (" SHA256:" + _HEX64_UPPER + " ", "sha256:" + _HEX64_LOWER),
    ],
)
def test_pydantic_models_normalize_rtk_payload_compression_dict(value: object, expected: str | None):
    deployment = Deployment(
        model_name="test-model",
        litellm_params=LiteLLM_Params(model="hosted_vllm/test-model", rtk_payload_compression_dict=value),
        model_info=ModelInfo(),
    )
    assert deployment.litellm_params.rtk_payload_compression_dict == expected
    assert deployment.model_dump()["litellm_params"]["rtk_payload_compression_dict"] == expected

    update = updateDeployment(litellm_params=updateLiteLLMParams(rtk_payload_compression_dict=value))
    assert update.litellm_params is not None
    assert update.litellm_params.rtk_payload_compression_dict == expected

    model_params = ModelParams(model_name="test-model", litellm_params={"rtk_payload_compression_dict": value})
    assert model_params.litellm_params["rtk_payload_compression_dict"] == expected


@pytest.mark.parametrize("value", [5, ["deepseek-v1"], "sha256:abc", "sha256:", "sha256:" + "a" * 63])
def test_pydantic_models_reject_invalid_rtk_payload_compression_dict(value: object):
    with pytest.raises(ValidationError):
        Deployment(
            model_name="test-model",
            litellm_params=LiteLLM_Params(model="hosted_vllm/test-model", rtk_payload_compression_dict=value),
            model_info=ModelInfo(),
        )
    with pytest.raises(ValidationError):
        updateDeployment(litellm_params=updateLiteLLMParams(rtk_payload_compression_dict=value))
    with pytest.raises(ValidationError):
        ModelParams(model_name="test-model", litellm_params={"rtk_payload_compression_dict": value})


def test_config_yaml_validates_nested_rtk_payload_compression_dict():
    parsed = ConfigYAML.model_validate(
        {
            "model_list": [
                {
                    "model_name": "test-model",
                    "litellm_params": {"rtk_payload_compression_dict": " SHA256:" + _HEX64_UPPER + " "},
                },
            ]
        }
    )
    assert parsed.model_list is not None
    assert parsed.model_list[0].litellm_params["rtk_payload_compression_dict"] == "sha256:" + _HEX64_LOWER

    with pytest.raises(ValidationError):
        ConfigYAML.model_validate(
            {
                "model_list": [
                    {
                        "model_name": "test-model",
                        "litellm_params": {"rtk_payload_compression_dict": "sha256:abc"},
                    },
                ]
            }
        )


def test_rtk_payload_compression_dict_is_not_forwarded_as_provider_param():
    result = get_non_default_completion_params(
        {
            "rtk_payload_compression": "zstd:5",
            "rtk_payload_compression_dict": "deepseek-v1",
            "a_provider_specific_param": 1,
        }
    )

    assert result == {"a_provider_specific_param": 1}


@pytest.mark.parametrize(
    ("deployment_value", "expected"),
    [
        ("deepseek-v1", "deepseek-v1"),
        (" SHA256:" + _HEX64_UPPER + " ", "sha256:" + _HEX64_LOWER),
        ("", None),
        (None, None),
    ],
)
def test_shaping_sets_compression_dict_metadata_and_strips_client_override(
    deployment_value: str | None, expected: str | None
):
    litellm_params: dict[str, object] = {"model": "hosted_vllm/test-model", "rtk_payload_compression": "zstd:5"}
    if deployment_value is not None:
        litellm_params["rtk_payload_compression_dict"] = deployment_value
    deployment: dict[str, object] = {
        "model_name": "test-model",
        "litellm_params": litellm_params,
        "model_info": {},
    }
    kwargs: dict[str, object] = {
        "model": "test-model",
        "metadata": {
            "caller": "value",
            RTK_PAYLOAD_COMPRESSION_DICT_METADATA_KEY: "sha256:" + "b" * 64,
        },
        "rtk_payload_compression_dict": "client-supplied",
    }

    update_kwargs_with_deployment(_shaping(), deployment, kwargs, usage=None)

    metadata = kwargs["metadata"]
    assert isinstance(metadata, dict)
    assert metadata["caller"] == "value"
    assert metadata.get(RTK_PAYLOAD_COMPRESSION_DICT_METADATA_KEY) == expected
    assert "rtk_payload_compression_dict" not in kwargs


def test_shaping_ignores_compression_dict_outside_litellm_params():
    deployment: dict[str, object] = {
        "model_name": "test-model",
        "litellm_params": {"model": "hosted_vllm/test-model"},
        "model_info": {},
        "rtk_payload_compression_dict": "deepseek-v1",
    }
    kwargs: dict[str, object] = {
        "model": "test-model",
        "metadata": {RTK_PAYLOAD_COMPRESSION_DICT_METADATA_KEY: "client-supplied"},
        "rtk_payload_compression_dict": "client-supplied",
    }

    update_kwargs_with_deployment(_shaping(), deployment, kwargs, usage=None)

    metadata = kwargs["metadata"]
    assert isinstance(metadata, dict)
    assert RTK_PAYLOAD_COMPRESSION_DICT_METADATA_KEY not in metadata
    assert "rtk_payload_compression_dict" not in kwargs


def test_compression_with_trained_dictionary_adds_header_and_roundtrips(tmp_path, monkeypatch):
    codec = _zstd_codec()
    sha, dict_bytes, _ = _setup_dict_dir(tmp_path)
    monkeypatch.setenv("RTK_ZSTD_DICT_DIR", str(tmp_path))
    monkeypatch.setenv("RTK_ZSTD_DICT_COOLDOWN_SECONDS", "60")
    body = _json_body()
    headers: dict[str, object] = {"content-type": "application/json", "content-length": str(len(body))}

    out_headers, out_body = compress_request_body(
        "zstd:5",
        headers,
        body,
        rtk_payload_compression_dict="deepseek-v1",
        model_label="test-model",
    )

    assert out_headers is not None
    assert isinstance(out_body, bytes)
    assert out_headers["Content-Encoding"] == "zstd"
    assert _lower_headers(out_headers)["x-rtk-zstd-dict"] == f"sha256:{sha}"
    assert _zstd_decompress_with_dict(codec, out_body, dict_bytes) == body.encode("utf-8")
    if hasattr(codec, "get_frame_info"):
        assert codec.get_frame_info(out_body).dictionary_id == codec.ZstdDict(dict_bytes).dict_id

    plain_headers, plain_body = compress_request_body("zstd:5", headers, body)
    assert plain_headers is not None
    assert isinstance(plain_body, bytes)
    assert "x-rtk-zstd-dict" not in _lower_headers(plain_headers)
    assert codec.decompress(plain_body) == body.encode("utf-8")


def test_dictionary_by_sha_works_without_manifest(tmp_path, monkeypatch):
    codec = _zstd_codec()
    sha, dict_bytes, _ = _setup_dict_dir(tmp_path, manifest=False)
    monkeypatch.setenv("RTK_ZSTD_DICT_DIR", str(tmp_path))
    body = _json_body()
    headers: dict[str, object] = {"content-type": "application/json"}

    out_headers, out_body = compress_request_body(
        "zstd",
        headers,
        body,
        rtk_payload_compression_dict="sha256:" + sha.upper(),
        model_label="test-model",
    )

    assert out_headers is not None and isinstance(out_body, bytes)
    assert _lower_headers(out_headers)["x-rtk-zstd-dict"] == f"sha256:{sha}"
    assert _zstd_decompress_with_dict(codec, out_body, dict_bytes) == body.encode("utf-8")


def test_zstd_dict_and_digested_are_cached_per_dict_and_level(tmp_path, monkeypatch):
    codec = _zstd_codec()
    sha, dict_bytes, _ = _setup_dict_dir(tmp_path)
    monkeypatch.setenv("RTK_ZSTD_DICT_DIR", str(tmp_path))
    from litellm import rtk_payload_compression as rpc

    counts = {"dicts": 0, "digested": 0}

    class CountingZstdDict:
        def __init__(self, data: bytes) -> None:
            counts["dicts"] += 1
            self._inner = codec.ZstdDict(data)

        @property
        def as_digested_dict(self):
            counts["digested"] += 1
            return self._inner.as_digested_dict

    class CountingCodec:
        ZstdDict = CountingZstdDict

        @staticmethod
        def compress(data: bytes, level: int, *, zstd_dict: object | None = None) -> bytes:
            return codec.compress(data, level, zstd_dict=zstd_dict)

    monkeypatch.setattr(rpc, "_load_zstd_codec", lambda: CountingCodec)
    body = _json_body()
    headers: dict[str, object] = {"content-type": "application/json"}

    for _ in range(3):
        out_headers, out_body = compress_request_body(
            "zstd:5",
            headers,
            body,
            rtk_payload_compression_dict="deepseek-v1",
        )
        assert out_headers is not None and isinstance(out_body, bytes)
        assert _lower_headers(out_headers)["x-rtk-zstd-dict"] == f"sha256:{sha}"
        assert _zstd_decompress_with_dict(codec, out_body, dict_bytes) == body.encode("utf-8")

    assert counts == {"dicts": 1, "digested": 1}

    out_headers, out_body = compress_request_body(
        "zstd:7",
        headers,
        body,
        rtk_payload_compression_dict="deepseek-v1",
    )
    assert out_headers is not None and isinstance(out_body, bytes)
    assert out_headers["Content-Encoding"] == "zstd"
    assert counts == {"dicts": 1, "digested": 2}


def _replace_dict_and_manifest(dir_path, name: str, dict_bytes: bytes) -> str:
    sha = hashlib.sha256(dict_bytes).hexdigest()
    dict_path = dir_path / f"{name}.dict"
    dict_tmp = dir_path / f".{name}.dict.tmp"
    dict_tmp.write_bytes(dict_bytes)
    dict_tmp.replace(dict_path)
    manifest_path = dir_path / "manifest.json"
    manifest_tmp = dir_path / ".manifest.json.tmp"
    manifest_tmp.write_text(json.dumps({"version": 1, "dicts": [{"name": name, "sha256": sha}]}))
    manifest_tmp.replace(manifest_path)
    return sha


def test_dict_snapshot_loads_once_and_reuses_bytes_and_hash(tmp_path, monkeypatch):
    codec = _zstd_codec()
    sha, dict_bytes, _ = _setup_dict_dir(tmp_path, seed="alpha")
    monkeypatch.setenv("RTK_ZSTD_DICT_DIR", str(tmp_path))
    from pathlib import Path

    from litellm import rtk_payload_compression as rpc

    original_read_bytes = Path.read_bytes
    original_sha256 = hashlib.sha256
    counts = {"reads": 0, "hashes": 0}

    def counting_read_bytes(self):
        if self.parent == tmp_path:
            counts["reads"] += 1
        return original_read_bytes(self)

    def counting_sha256(data=b"", *args, **kwargs):
        counts["hashes"] += 1
        return original_sha256(data, *args, **kwargs)

    monkeypatch.setattr(Path, "read_bytes", counting_read_bytes)
    monkeypatch.setattr(rpc.hashlib, "sha256", counting_sha256)
    body = _json_body()
    headers: dict[str, object] = {"content-type": "application/json"}

    for _ in range(4):
        out_headers, out_body = compress_request_body(
            "zstd:5",
            headers,
            body,
            rtk_payload_compression_dict="deepseek-v1",
            model_label="test-model",
        )
        assert out_headers is not None and isinstance(out_body, bytes)
        assert _lower_headers(out_headers)["x-rtk-zstd-dict"] == f"sha256:{sha}"
        assert _zstd_decompress_with_dict(codec, out_body, dict_bytes) == body.encode("utf-8")

    assert counts == {"reads": 1, "hashes": 1}


def test_dict_snapshot_does_not_reload_after_file_replacement(tmp_path, monkeypatch):
    codec = _zstd_codec()
    sha_a, dict_bytes_a, _ = _setup_dict_dir(tmp_path, seed="alpha")
    monkeypatch.setenv("RTK_ZSTD_DICT_DIR", str(tmp_path))
    # The old TTL env var is no longer honored; loading is once per process.
    monkeypatch.setenv("RTK_ZSTD_DICT_REFRESH_SECONDS", "0")
    body = _json_body()
    headers: dict[str, object] = {"content-type": "application/json"}

    first_headers, first_body = compress_request_body(
        "zstd:5",
        headers,
        body,
        rtk_payload_compression_dict="deepseek-v1",
        model_label="test-model",
    )
    assert first_headers is not None and isinstance(first_body, bytes)
    assert _lower_headers(first_headers)["x-rtk-zstd-dict"] == f"sha256:{sha_a}"
    assert _zstd_decompress_with_dict(codec, first_body, dict_bytes_a) == body.encode("utf-8")

    dict_bytes_b = _trained_dict(codec, seed="beta").dict_content
    sha_b = _replace_dict_and_manifest(tmp_path, "deepseek-v1", dict_bytes_b)
    assert sha_b != sha_a

    from pathlib import Path

    from litellm import rtk_payload_compression as rpc

    original_read_bytes = Path.read_bytes
    original_build_snapshot = rpc._build_snapshot
    counts = {"reads": 0, "builds": 0}

    def counting_read_bytes(self):
        if self.parent == tmp_path:
            counts["reads"] += 1
        return original_read_bytes(self)

    def counting_build_snapshot(dir_path):
        counts["builds"] += 1
        return original_build_snapshot(dir_path)

    monkeypatch.setattr(Path, "read_bytes", counting_read_bytes)
    monkeypatch.setattr(rpc, "_build_snapshot", counting_build_snapshot)

    for _ in range(3):
        stable_headers, stable_body = compress_request_body(
            "zstd:5",
            headers,
            body,
            rtk_payload_compression_dict="deepseek-v1",
            model_label="test-model",
        )
        assert stable_headers is not None and isinstance(stable_body, bytes)
        assert _lower_headers(stable_headers)["x-rtk-zstd-dict"] == f"sha256:{sha_a}"
        assert _zstd_decompress_with_dict(codec, stable_body, dict_bytes_a) == body.encode("utf-8")

    assert counts == {"reads": 0, "builds": 0}


def test_plain_compression_strips_client_supplied_dict_header():
    out_headers, out_body = compress_request_body(
        "zstd",
        {"content-type": "application/json", "X-RTK-Zstd-Dict": "sha256:" + _HEX64_LOWER},
        _json_body(),
    )

    assert out_headers is not None and isinstance(out_body, bytes)
    assert "x-rtk-zstd-dict" not in _lower_headers(out_headers)
    assert _decompress("zstd", out_body) == _json_body().encode("utf-8")


def test_dict_config_ignored_with_warning_for_gzip(tmp_path, monkeypatch, caplog):
    monkeypatch.setenv("RTK_ZSTD_DICT_DIR", str(tmp_path))
    body = _json_body()
    headers: dict[str, object] = {"content-type": "application/json"}

    with caplog.at_level(logging.WARNING):
        first_headers, first_body = compress_request_body(
            "gzip:6",
            headers,
            body,
            rtk_payload_compression_dict="deepseek-v1",
            model_label="test-model",
        )
        compress_request_body(
            "gzip:6",
            headers,
            body,
            rtk_payload_compression_dict="deepseek-v1",
            model_label="test-model",
        )

    assert first_headers is not None and isinstance(first_body, bytes)
    assert first_headers["Content-Encoding"] == "gzip"
    assert "x-rtk-zstd-dict" not in _lower_headers(first_headers)
    assert _decompress("gzip", first_body) == body.encode("utf-8")
    warnings = [
        record.getMessage()
        for record in caplog.records
        if record.levelno == logging.WARNING and "ignored" in record.getMessage()
    ]
    assert len(warnings) == 1


@pytest.mark.parametrize(
    "scenario",
    ["missing_dir", "missing_file", "unknown_name", "corrupt_manifest", "corrupt_dict"],
)
def test_unusable_dictionary_falls_back_to_plain_zstd_with_single_warning(
    tmp_path, monkeypatch, caplog, scenario: str
):
    dir_path = tmp_path / "dicts"
    if scenario == "missing_dir":
        dir_path = tmp_path / "does-not-exist"
        config_value = "sha256:" + "a" * 64
    else:
        dir_path.mkdir()
        if scenario == "missing_file":
            manifest = {"version": 1, "dicts": [{"name": "deepseek-v1", "sha256": "b" * 64}]}
            (dir_path / "manifest.json").write_text(json.dumps(manifest))
            config_value = "deepseek-v1"
        elif scenario == "unknown_name":
            _setup_dict_dir(dir_path, name="other-dict")
            config_value = "missing-name"
        elif scenario == "corrupt_manifest":
            _setup_dict_dir(dir_path, manifest=False)
            (dir_path / "manifest.json").write_text("{not json")
            config_value = "deepseek-v1"
        else:
            _setup_dict_dir(dir_path, corrupt_dict=True)
            config_value = "deepseek-v1"

    monkeypatch.setenv("RTK_ZSTD_DICT_DIR", str(dir_path))
    body = _json_body()
    headers: dict[str, object] = {"content-type": "application/json"}

    with caplog.at_level(logging.WARNING):
        first_headers, first_body = compress_request_body(
            "zstd:5",
            headers,
            body,
            rtk_payload_compression_dict=config_value,
            model_label="test-model",
        )
        second_headers, second_body = compress_request_body(
            "zstd:5",
            headers,
            body,
            rtk_payload_compression_dict=config_value,
            model_label="test-model",
        )

    for out_headers, out_body in ((first_headers, first_body), (second_headers, second_body)):
        assert out_headers is not None and isinstance(out_body, bytes)
        assert out_headers["Content-Encoding"] == "zstd"
        assert "x-rtk-zstd-dict" not in _lower_headers(out_headers)
        assert _decompress("zstd", out_body) == body.encode("utf-8")
    warnings = [
        record.getMessage()
        for record in caplog.records
        if record.levelno == logging.WARNING and "rtk_payload_compression_dict" in record.getMessage()
    ]
    assert len(warnings) == 1
    assert config_value in warnings[0]


def test_shaped_metadata_drives_dictionary_compression(tmp_path, monkeypatch):
    codec = _zstd_codec()
    sha, dict_bytes, _ = _setup_dict_dir(tmp_path)
    monkeypatch.setenv("RTK_ZSTD_DICT_DIR", str(tmp_path))
    body = _json_body()
    deployment: dict[str, object] = {
        "model_name": "test-model",
        "litellm_params": {
            "model": "hosted_vllm/test-model",
            "rtk_payload_compression": "zstd:5",
            "rtk_payload_compression_dict": "deepseek-v1",
        },
        "model_info": {},
    }
    kwargs: dict[str, object] = {"model": "test-model"}
    update_kwargs_with_deployment(_shaping(), deployment, kwargs, usage=None)

    assert isinstance(kwargs["metadata"], dict)
    out_headers, out_body = compress_request_body_for_litellm_params(
        {"metadata": kwargs["metadata"]},
        {"content-type": "application/json"},
        body,
    )

    assert out_headers is not None and isinstance(out_body, bytes)
    assert _lower_headers(out_headers)["x-rtk-zstd-dict"] == f"sha256:{sha}"
    assert _zstd_decompress_with_dict(codec, out_body, dict_bytes) == body.encode("utf-8")


def _handler_litellm_params(model_label: str = "deepseek-group", dict_value: str = "deepseek-v1") -> dict[str, object]:
    return {
        "metadata": {
            "model_group": model_label,
            RTK_PAYLOAD_COMPRESSION_METADATA_KEY: "zstd:5",
            RTK_PAYLOAD_COMPRESSION_DICT_METADATA_KEY: dict_value,
        }
    }


def _handler_body() -> dict[str, object]:
    return {"model": "m", "messages": [{"role": "user", "content": "SECRET_PROMPT_MARKER " * 300}]}


@pytest.mark.asyncio
async def test_make_common_async_call_retries_plain_zstd_on_unknown_dictionary(
    tmp_path, monkeypatch, caplog
):
    codec = _zstd_codec()
    sha, dict_bytes, _ = _setup_dict_dir(tmp_path)
    monkeypatch.setenv("RTK_ZSTD_DICT_DIR", str(tmp_path))
    monkeypatch.setenv("RTK_ZSTD_DICT_COOLDOWN_SECONDS", "60")
    handler = BaseLLMHTTPHandler()
    data = _handler_body()
    litellm_params = _handler_litellm_params()
    headers: dict[str, object] = {"content-type": "application/json"}
    unknown_dict_response = _http_response(428, {"X-RTK-Error-Code": "unknown_dictionary"})
    ok_response = _http_response(200)
    client = Mock()
    client.post = AsyncMock(side_effect=[unknown_dict_response, ok_response])
    logging_obj = SimpleNamespace(litellm_call_id="call-123")

    with caplog.at_level(logging.WARNING):
        result = await handler._make_common_async_call(
            async_httpx_client=client,
            provider_config=_provider_config(),
            api_base="http://upstream/v1/chat/completions",
            headers=headers,
            data=data,
            timeout=5.0,
            litellm_params=litellm_params,
            logging_obj=logging_obj,
        )

    assert result is ok_response
    assert client.post.await_count == 2
    first_kwargs = client.post.await_args_list[0].kwargs
    second_kwargs = client.post.await_args_list[1].kwargs
    first_headers = _lower_headers(first_kwargs["headers"])
    second_headers = _lower_headers(second_kwargs["headers"])
    assert first_headers["x-rtk-zstd-dict"] == f"sha256:{sha}"
    assert "x-rtk-zstd-dict" not in second_headers
    assert second_headers["content-encoding"] == "zstd"
    assert json.loads(_zstd_decompress_with_dict(codec, first_kwargs["data"], dict_bytes)) == data
    assert json.loads(codec.decompress(second_kwargs["data"])) == data

    logs = "\n".join(record.getMessage() for record in caplog.records)
    assert "call-123" in logs
    assert "deepseek-group" in logs
    assert f"sha256:{sha}" in logs
    assert "unknown_dictionary" in logs
    assert "retry=success" in logs
    assert "SECRET_PROMPT_MARKER" not in logs

    cooled_client = Mock()
    cooled_client.post = AsyncMock(return_value=_http_response(200))
    await handler._make_common_async_call(
        async_httpx_client=cooled_client,
        provider_config=_provider_config(),
        api_base="http://upstream/v1/chat/completions",
        headers=headers,
        data=data,
        timeout=5.0,
        litellm_params=litellm_params,
        logging_obj=logging_obj,
    )
    assert cooled_client.post.await_count == 1
    cooled_kwargs = cooled_client.post.await_args.kwargs
    assert "x-rtk-zstd-dict" not in _lower_headers(cooled_kwargs["headers"])
    assert json.loads(codec.decompress(cooled_kwargs["data"])) == data


def test_make_common_sync_call_retries_plain_zstd_on_raised_428(tmp_path, monkeypatch):
    codec = _zstd_codec()
    sha, dict_bytes, _ = _setup_dict_dir(tmp_path)
    monkeypatch.setenv("RTK_ZSTD_DICT_DIR", str(tmp_path))
    monkeypatch.setenv("RTK_ZSTD_DICT_COOLDOWN_SECONDS", "60")
    handler = BaseLLMHTTPHandler()
    data = _handler_body()
    litellm_params = _handler_litellm_params(model_label="sync-group")
    headers: dict[str, object] = {"content-type": "application/json"}
    ok_response = _http_response(200)
    client = Mock()
    client.post = Mock(
        side_effect=[
            _http_status_error(428, {"X-RTK-Error-Code": "unknown_dictionary"}),
            ok_response,
        ]
    )

    result = handler._make_common_sync_call(
        sync_httpx_client=client,
        provider_config=_provider_config(),
        api_base="http://upstream/v1/chat/completions",
        headers=headers,
        data=data,
        timeout=5.0,
        litellm_params=litellm_params,
        logging_obj=SimpleNamespace(litellm_call_id="sync-call-1"),
    )

    assert result is ok_response
    assert client.post.call_count == 2
    first_kwargs = client.post.call_args_list[0].kwargs
    second_kwargs = client.post.call_args_list[1].kwargs
    assert _lower_headers(first_kwargs["headers"])["x-rtk-zstd-dict"] == f"sha256:{sha}"
    assert "x-rtk-zstd-dict" not in _lower_headers(second_kwargs["headers"])
    assert json.loads(_zstd_decompress_with_dict(codec, first_kwargs["data"], dict_bytes)) == data
    assert json.loads(codec.decompress(second_kwargs["data"])) == data


@pytest.mark.asyncio
async def test_make_common_async_call_does_not_retry_400_invalid_dictionary_header(tmp_path, monkeypatch):
    _zstd_codec()
    _setup_dict_dir(tmp_path)
    monkeypatch.setenv("RTK_ZSTD_DICT_DIR", str(tmp_path))
    handler = BaseLLMHTTPHandler()
    data = _handler_body()
    litellm_params = _handler_litellm_params(model_label="invalid-header-group")
    bad_response = _http_response(400, {"X-RTK-Error-Code": "invalid_dictionary_header"})
    client = Mock()
    client.post = AsyncMock(return_value=bad_response)

    result = await handler._make_common_async_call(
        async_httpx_client=client,
        provider_config=_provider_config(),
        api_base="http://upstream/v1/chat/completions",
        headers={"content-type": "application/json"},
        data=data,
        timeout=5.0,
        litellm_params=litellm_params,
        logging_obj=Mock(),
    )

    assert result is bad_response
    assert client.post.await_count == 1

    next_client = Mock()
    next_client.post = AsyncMock(return_value=_http_response(200))
    await handler._make_common_async_call(
        async_httpx_client=next_client,
        provider_config=_provider_config(),
        api_base="http://upstream/v1/chat/completions",
        headers={"content-type": "application/json"},
        data=data,
        timeout=5.0,
        litellm_params=litellm_params,
        logging_obj=Mock(),
    )
    assert next_client.post.await_count == 1
    assert "x-rtk-zstd-dict" in _lower_headers(next_client.post.await_args.kwargs["headers"])


@pytest.mark.asyncio
async def test_make_common_async_call_428_without_unknown_code_is_not_retried(tmp_path, monkeypatch):
    _zstd_codec()
    _setup_dict_dir(tmp_path)
    monkeypatch.setenv("RTK_ZSTD_DICT_DIR", str(tmp_path))
    handler = BaseLLMHTTPHandler()
    client = Mock()
    response = _http_response(428, {"X-RTK-Error-Code": "other_reason"})
    client.post = AsyncMock(return_value=response)

    result = await handler._make_common_async_call(
        async_httpx_client=client,
        provider_config=_provider_config(),
        api_base="http://upstream/v1/chat/completions",
        headers={"content-type": "application/json"},
        data=_handler_body(),
        timeout=5.0,
        litellm_params=_handler_litellm_params(model_label="other-428-group"),
        logging_obj=Mock(),
    )

    assert result is response
    assert client.post.await_count == 1


@pytest.mark.asyncio
async def test_make_common_async_call_fallback_retry_failure_counts_and_propagates(
    tmp_path, monkeypatch, caplog
):
    pytest.importorskip("prometheus_client")
    _zstd_codec()
    _setup_dict_dir(tmp_path)
    monkeypatch.setenv("RTK_ZSTD_DICT_DIR", str(tmp_path))
    monkeypatch.setenv("RTK_ZSTD_DICT_COOLDOWN_SECONDS", "60")
    handler = BaseLLMHTTPHandler()
    model_label = "failure-group"
    data = _handler_body()
    litellm_params = _handler_litellm_params(model_label=model_label)
    client = Mock()
    client.post = AsyncMock(
        side_effect=[
            _http_response(428, {"X-RTK-Error-Code": "unknown_dictionary"}),
            _http_status_error(500),
        ]
    )
    failure_before = _metric_sample(
        "litellm_rtk_zstd_dict_fallback_retry_failure_total", {"model": model_label}
    )
    success_before = _metric_sample(
        "litellm_rtk_zstd_dict_fallback_retry_success_total", {"model": model_label}
    )

    with caplog.at_level(logging.WARNING):
        with pytest.raises(RuntimeError):
            await handler._make_common_async_call(
                async_httpx_client=client,
                provider_config=_provider_config(),
                api_base="http://upstream/v1/chat/completions",
                headers={"content-type": "application/json"},
                data=data,
                timeout=5.0,
                litellm_params=litellm_params,
                logging_obj=SimpleNamespace(litellm_call_id="call-failure"),
            )

    assert client.post.await_count == 2
    assert (
        _metric_sample("litellm_rtk_zstd_dict_fallback_retry_failure_total", {"model": model_label})
        == failure_before + 1
    )
    assert (
        _metric_sample("litellm_rtk_zstd_dict_fallback_retry_success_total", {"model": model_label})
        == success_before
    )
    logs = "\n".join(record.getMessage() for record in caplog.records)
    assert "call-failure" in logs
    assert "retry=failure" in logs


@pytest.mark.asyncio
async def test_handler_428_fallback_metrics_and_cooldown_skip(tmp_path, monkeypatch):
    pytest.importorskip("prometheus_client")
    codec = _zstd_codec()
    _setup_dict_dir(tmp_path)
    monkeypatch.setenv("RTK_ZSTD_DICT_DIR", str(tmp_path))
    monkeypatch.setenv("RTK_ZSTD_DICT_COOLDOWN_SECONDS", "60")
    handler = BaseLLMHTTPHandler()
    model_label = "metrics-group"
    data = _handler_body()
    litellm_params = _handler_litellm_params(model_label=model_label)
    headers: dict[str, object] = {"content-type": "application/json"}
    client = Mock()
    client.post = AsyncMock(
        side_effect=[
            _http_response(428, {"X-RTK-Error-Code": "unknown_dictionary"}),
            _http_response(200),
        ]
    )
    request_dict_before = _metric_sample(
        "litellm_rtk_zstd_dict_requests_total", {"model": model_label, "mode": "dict"}
    )
    request_plain_before = _metric_sample(
        "litellm_rtk_zstd_dict_requests_total", {"model": model_label, "mode": "plain"}
    )
    fallback_before = _metric_sample(
        "litellm_rtk_zstd_dict_fallback_total",
        {"model": model_label, "reason": "unknown_dictionary"},
    )
    retry_success_before = _metric_sample(
        "litellm_rtk_zstd_dict_fallback_retry_success_total", {"model": model_label}
    )
    cooldown_before = _metric_sample(
        "litellm_rtk_zstd_dict_cooldown_skips_total", {"model": model_label}
    )

    await handler._make_common_async_call(
        async_httpx_client=client,
        provider_config=_provider_config(),
        api_base="http://upstream/v1/chat/completions",
        headers=headers,
        data=data,
        timeout=5.0,
        litellm_params=litellm_params,
        logging_obj=Mock(),
    )

    assert (
        _metric_sample("litellm_rtk_zstd_dict_requests_total", {"model": model_label, "mode": "dict"})
        == request_dict_before + 1
    )
    assert (
        _metric_sample("litellm_rtk_zstd_dict_requests_total", {"model": model_label, "mode": "plain"})
        == request_plain_before + 1
    )
    assert (
        _metric_sample(
            "litellm_rtk_zstd_dict_fallback_total",
            {"model": model_label, "reason": "unknown_dictionary"},
        )
        == fallback_before + 1
    )
    assert (
        _metric_sample(
            "litellm_rtk_zstd_dict_fallback_retry_success_total", {"model": model_label}
        )
        == retry_success_before + 1
    )

    cooled_client = Mock()
    cooled_client.post = AsyncMock(return_value=_http_response(200))
    await handler._make_common_async_call(
        async_httpx_client=cooled_client,
        provider_config=_provider_config(),
        api_base="http://upstream/v1/chat/completions",
        headers=headers,
        data=data,
        timeout=5.0,
        litellm_params=litellm_params,
        logging_obj=Mock(),
    )

    assert (
        _metric_sample(
            "litellm_rtk_zstd_dict_cooldown_skips_total", {"model": model_label}
        )
        == cooldown_before + 1
    )
    assert (
        _metric_sample("litellm_rtk_zstd_dict_requests_total", {"model": model_label, "mode": "plain"})
        == request_plain_before + 2
    )
    cooled_headers = _lower_headers(cooled_client.post.await_args.kwargs["headers"])
    assert "x-rtk-zstd-dict" not in cooled_headers
    assert json.loads(codec.decompress(cooled_client.post.await_args.kwargs["data"])) == data


async def _tick_until_stopped(ticks: list[int], stop: asyncio.Event) -> None:
    while not stop.is_set():
        ticks.append(1)
        await asyncio.sleep(0.005)


@pytest.mark.asyncio
async def test_post_request_with_rtk_compression_async_offloads_compression_from_event_loop(monkeypatch):
    from litellm import rtk_payload_compression as rpc

    monkeypatch.setenv(RTK_PAYLOAD_COMPRESSION_ASYNC_MIN_BYTES_ENV, "0")
    real_compress = rpc.compress_request_body_result_for_litellm_params
    entered = threading.Event()
    release = threading.Event()
    loop_thread = threading.get_ident()
    compression_threads: list[int] = []
    ticks_at_compress_start: list[int] = []
    ticks_at_compress_end: list[int] = []
    ticks: list[int] = []

    def blocked_compress(*args: object, **kwargs: object) -> object:
        compression_threads.append(threading.get_ident())
        ticks_at_compress_start.append(len(ticks))
        entered.set()
        release.wait(timeout=5.0)
        ticks_at_compress_end.append(len(ticks))
        return real_compress(*args, **kwargs)

    monkeypatch.setattr(rpc, "compress_request_body_result_for_litellm_params", blocked_compress)

    body = _json_body()
    ok_response = _http_response(200)
    client = Mock()
    client.post = AsyncMock(return_value=ok_response)
    stop_ticker = asyncio.Event()
    ticker_task = asyncio.create_task(_tick_until_stopped(ticks, stop_ticker))
    post_task = asyncio.create_task(
        post_request_with_rtk_compression_async(
            client,
            api_base="http://upstream/v1/chat/completions",
            headers={"content-type": "application/json"},
            raw_body=body,
            litellm_params={"metadata": {RTK_PAYLOAD_COMPRESSION_METADATA_KEY: "zstd:5"}},
            timeout=5.0,
            stream=False,
            logging_obj=SimpleNamespace(litellm_call_id="async-loop-call"),
        )
    )

    deadline = asyncio.get_running_loop().time() + 5.0
    while not entered.is_set() and asyncio.get_running_loop().time() < deadline:
        await asyncio.sleep(0.005)
    assert entered.is_set()
    await asyncio.sleep(0.05)
    assert not post_task.done()
    release.set()
    response = await post_task
    stop_ticker.set()
    await ticker_task

    assert response is ok_response
    assert len(compression_threads) == 1
    assert compression_threads[0] != loop_thread
    assert ticks_at_compress_end[0] - ticks_at_compress_start[0] > 0
    posted_headers = _lower_headers(client.post.await_args.kwargs["headers"])
    assert posted_headers["content-encoding"] == "zstd"
    assert _decompress("zstd", client.post.await_args.kwargs["data"]) == body.encode("utf-8")


@pytest.mark.asyncio
async def test_post_request_with_rtk_compression_async_offloads_plain_retry_compression(monkeypatch):
    from litellm import rtk_payload_compression as rpc

    monkeypatch.setenv(RTK_PAYLOAD_COMPRESSION_ASYNC_MIN_BYTES_ENV, "0")
    dict_sha = "sha256:" + "a" * 64
    entered = [threading.Event(), threading.Event()]
    release = [threading.Event(), threading.Event()]
    loop_thread = threading.get_ident()
    force_plain_calls: list[bool] = []
    compression_threads: list[int] = []
    ticks_at_compress_start: list[int] = []
    ticks_at_compress_end: list[int] = []
    ticks: list[int] = []

    def blocked_compress(*args: object, **kwargs: object) -> RtkPayloadCompressionResult:
        index = len(force_plain_calls)
        force_plain = bool(kwargs.get("force_plain", False))
        force_plain_calls.append(force_plain)
        compression_threads.append(threading.get_ident())
        ticks_at_compress_start.append(len(ticks))
        entered[index].set()
        release[index].wait(timeout=5.0)
        ticks_at_compress_end.append(len(ticks))
        if force_plain:
            return RtkPayloadCompressionResult(
                headers={"Content-Encoding": "zstd"},
                content=b"retry-plain-zstd",
                encoding="zstd",
                dict_sha=None,
            )
        return RtkPayloadCompressionResult(
            headers={"Content-Encoding": "zstd", "x-rtk-zstd-dict": dict_sha},
            content=b"first-dict-zstd",
            encoding="zstd",
            dict_sha=dict_sha,
        )

    monkeypatch.setattr(rpc, "compress_request_body_result_for_litellm_params", blocked_compress)

    client = Mock()
    client.post = AsyncMock(
        side_effect=[
            _http_response(428, {"X-RTK-Error-Code": "unknown_dictionary"}),
            _http_response(200),
        ]
    )
    stop_ticker = asyncio.Event()
    ticker_task = asyncio.create_task(_tick_until_stopped(ticks, stop_ticker))
    post_task = asyncio.create_task(
        post_request_with_rtk_compression_async(
            client,
            api_base="http://upstream/v1/chat/completions",
            headers={"content-type": "application/json"},
            raw_body=_json_body(),
            litellm_params={
                "metadata": {
                    RTK_PAYLOAD_COMPRESSION_METADATA_KEY: "zstd:5",
                    RTK_PAYLOAD_COMPRESSION_DICT_METADATA_KEY: "deepseek-v1",
                }
            },
            timeout=5.0,
            stream=False,
            logging_obj=SimpleNamespace(litellm_call_id="async-retry-loop-call"),
        )
    )

    for index in range(2):
        deadline = asyncio.get_running_loop().time() + 5.0
        while not entered[index].is_set() and asyncio.get_running_loop().time() < deadline:
            await asyncio.sleep(0.005)
        assert entered[index].is_set()
        await asyncio.sleep(0.05)
        release[index].set()
    response = await post_task
    stop_ticker.set()
    await ticker_task

    assert response.status_code == 200
    assert force_plain_calls == [False, True]
    assert client.post.await_count == 2
    assert all(thread_id != loop_thread for thread_id in compression_threads)
    for index in range(2):
        assert ticks_at_compress_end[index] - ticks_at_compress_start[index] > 0
    first_headers = _lower_headers(client.post.await_args_list[0].kwargs["headers"])
    second_headers = _lower_headers(client.post.await_args_list[1].kwargs["headers"])
    assert first_headers["x-rtk-zstd-dict"] == dict_sha
    assert "x-rtk-zstd-dict" not in second_headers
    assert client.post.await_args_list[1].kwargs["data"] == b"retry-plain-zstd"


def test_async_compression_min_bytes_env_parsing(monkeypatch):
    from litellm import rtk_payload_compression as rpc

    monkeypatch.delenv(RTK_PAYLOAD_COMPRESSION_ASYNC_MIN_BYTES_ENV, raising=False)
    assert rpc._async_compression_min_bytes() == RTK_PAYLOAD_COMPRESSION_DEFAULT_ASYNC_MIN_BYTES == 65536
    monkeypatch.setenv(RTK_PAYLOAD_COMPRESSION_ASYNC_MIN_BYTES_ENV, "   ")
    assert rpc._async_compression_min_bytes() == 65536
    monkeypatch.setenv(RTK_PAYLOAD_COMPRESSION_ASYNC_MIN_BYTES_ENV, " 4096 ")
    assert rpc._async_compression_min_bytes() == 4096
    monkeypatch.setenv(RTK_PAYLOAD_COMPRESSION_ASYNC_MIN_BYTES_ENV, "0")
    assert rpc._async_compression_min_bytes() == 0
    for invalid in ("-1", "12.5", "abc"):
        monkeypatch.setenv(RTK_PAYLOAD_COMPRESSION_ASYNC_MIN_BYTES_ENV, invalid)
        assert rpc._async_compression_min_bytes() == 65536


@pytest.mark.asyncio
async def test_post_request_with_rtk_compression_async_small_body_uses_sync_path(monkeypatch):
    from litellm import rtk_payload_compression as rpc

    monkeypatch.delenv(RTK_PAYLOAD_COMPRESSION_ASYNC_MIN_BYTES_ENV, raising=False)
    body = _json_body()
    assert len(body.encode("utf-8")) < RTK_PAYLOAD_COMPRESSION_DEFAULT_ASYNC_MIN_BYTES
    real_compress = rpc.compress_request_body_result_for_litellm_params
    compression_threads: list[int] = []

    def tracking_compress(*args: object, **kwargs: object) -> object:
        compression_threads.append(threading.get_ident())
        return real_compress(*args, **kwargs)

    monkeypatch.setattr(rpc, "compress_request_body_result_for_litellm_params", tracking_compress)
    client = Mock()
    client.post = AsyncMock(return_value=_http_response(200))
    loop_thread = threading.get_ident()
    response = await post_request_with_rtk_compression_async(
        client,
        api_base="http://upstream/v1/chat/completions",
        headers={"content-type": "application/json"},
        raw_body=body,
        litellm_params={"metadata": {RTK_PAYLOAD_COMPRESSION_METADATA_KEY: "zstd:5"}},
        timeout=5.0,
        stream=False,
        logging_obj=SimpleNamespace(litellm_call_id="small-sync-call"),
    )

    assert response.status_code == 200
    assert compression_threads == [loop_thread]
    assert _lower_headers(client.post.await_args.kwargs["headers"])["content-encoding"] == "zstd"


@pytest.mark.asyncio
@pytest.mark.parametrize(("offset", "expected_offload"), [(0, True), (1, False)])
async def test_post_request_with_rtk_compression_async_threshold_uses_utf8_bytes(
    monkeypatch, offset, expected_offload
):
    from litellm import rtk_payload_compression as rpc

    body = json.dumps(
        {"messages": [{"role": "user", "content": "é" * 600}]},
        ensure_ascii=False,
        separators=(",", ":"),
    )
    encoded_size = len(body.encode("utf-8"))
    assert len(body) < encoded_size
    monkeypatch.setenv(RTK_PAYLOAD_COMPRESSION_ASYNC_MIN_BYTES_ENV, str(encoded_size + offset))
    real_compress = rpc.compress_request_body_result_for_litellm_params
    compression_threads: list[int] = []

    def tracking_compress(*args: object, **kwargs: object) -> object:
        compression_threads.append(threading.get_ident())
        return real_compress(*args, **kwargs)

    monkeypatch.setattr(rpc, "compress_request_body_result_for_litellm_params", tracking_compress)
    client = Mock()
    client.post = AsyncMock(return_value=_http_response(200))
    loop_thread = threading.get_ident()
    response = await post_request_with_rtk_compression_async(
        client,
        api_base="http://upstream/v1/chat/completions",
        headers={"content-type": "application/json"},
        raw_body=body,
        litellm_params={"metadata": {RTK_PAYLOAD_COMPRESSION_METADATA_KEY: "zstd:5"}},
        timeout=5.0,
        stream=False,
        logging_obj=SimpleNamespace(litellm_call_id="utf8-threshold-call"),
    )

    assert response.status_code == 200
    assert len(compression_threads) == 1
    assert (compression_threads[0] != loop_thread) is expected_offload


@pytest.mark.asyncio
async def test_post_request_with_rtk_compression_async_without_setting_uses_sync_path(monkeypatch):
    from litellm import rtk_payload_compression as rpc

    monkeypatch.setenv(RTK_PAYLOAD_COMPRESSION_ASYNC_MIN_BYTES_ENV, "0")
    body = json.dumps({"messages": [{"role": "user", "content": "a" * 70000}]}, separators=(",", ":"))
    real_compress = rpc.compress_request_body_result_for_litellm_params
    compression_threads: list[int] = []

    def tracking_compress(*args: object, **kwargs: object) -> object:
        compression_threads.append(threading.get_ident())
        return real_compress(*args, **kwargs)

    monkeypatch.setattr(rpc, "compress_request_body_result_for_litellm_params", tracking_compress)
    client = Mock()
    client.post = AsyncMock(return_value=_http_response(200))
    loop_thread = threading.get_ident()
    response = await post_request_with_rtk_compression_async(
        client,
        api_base="http://upstream/v1/chat/completions",
        headers={"content-type": "application/json"},
        raw_body=body,
        litellm_params={"metadata": {}},
        timeout=5.0,
        stream=False,
        logging_obj=SimpleNamespace(litellm_call_id="unconfigured-call"),
    )

    assert response.status_code == 200
    assert compression_threads == [loop_thread]
    posted = client.post.await_args.kwargs
    assert "content-encoding" not in _lower_headers(posted["headers"])
    assert posted["data"] == body


@pytest.mark.asyncio
async def test_async_compression_executor_is_bounded_per_worker(monkeypatch):
    from litellm import rtk_payload_compression as rpc

    monkeypatch.setenv(RTK_PAYLOAD_COMPRESSION_ASYNC_MIN_BYTES_ENV, "0")
    active = 0
    max_active = 0
    compression_threads: set[int] = set()
    lock = threading.Lock()

    def slow_compress(*args: object, **kwargs: object) -> RtkPayloadCompressionResult:
        nonlocal active, max_active
        with lock:
            active += 1
            max_active = max(max_active, active)
            compression_threads.add(threading.get_ident())
        try:
            time.sleep(0.03)
            return RtkPayloadCompressionResult(
                headers={"Content-Encoding": "zstd"},
                content=b"compressed",
                encoding="zstd",
                dict_sha=None,
            )
        finally:
            with lock:
                active -= 1

    monkeypatch.setattr(rpc, "compress_request_body_result_for_litellm_params", slow_compress)

    async def one(index: int) -> httpx.Response:
        client = Mock()
        client.post = AsyncMock(return_value=_http_response(200))
        return await post_request_with_rtk_compression_async(
            client,
            api_base="http://upstream/v1/chat/completions",
            headers={"content-type": "application/json"},
            raw_body=_json_body(),
            litellm_params={"metadata": {RTK_PAYLOAD_COMPRESSION_METADATA_KEY: "zstd:5"}},
            timeout=5.0,
            stream=False,
            logging_obj=SimpleNamespace(litellm_call_id=f"bounded-{index}"),
        )

    responses = await asyncio.gather(*(one(i) for i in range(4)))

    assert all(response.status_code == 200 for response in responses)
    assert rpc._RTK_PAYLOAD_COMPRESSION_MAX_WORKERS == 1
    assert rpc._get_compression_executor()._max_workers == 1
    assert max_active == 1
    assert len(compression_threads) == 1
