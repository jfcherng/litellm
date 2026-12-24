import gzip
import hashlib
import json

import pytest
from pydantic import ValidationError

from litellm.proxy._types import ConfigYAML, ModelParams
from litellm.router_python_host import python_host
from litellm.router_rust.invoke.shaping import Shaping, update_kwargs_with_deployment
from litellm.rtk_payload_compression import (
    RTK_PAYLOAD_COMPRESSION_METADATA_KEY,
    compress_request_body,
    compress_request_body_for_litellm_params,
    normalize_rtk_payload_compression,
    parse_rtk_payload_compression,
)
from litellm.types.router import Deployment, LiteLLM_Params, ModelInfo, updateDeployment, updateLiteLLMParams
from litellm.utils import get_non_default_completion_params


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
