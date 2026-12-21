"""Tests for outgoing provider request-body serialization (meteorjson fast path + stdlib fallback)."""

import datetime
import decimal
import json
import math
from typing import Final
from unittest.mock import AsyncMock, Mock

import httpx
import pytest

from litellm.llms.custom_httpx import llm_http_handler
from litellm.llms.custom_httpx.llm_http_handler import BaseLLMHTTPHandler, _dumps_json_request_body


def _parsed(serialized: str | bytes) -> object:
    return json.loads(serialized.decode("utf-8") if isinstance(serialized, bytes) else serialized)


_PLAIN_BODY: Final = {
    "model": "deepseek-ai/DeepSeek-V4.1-Flash",
    "max_tokens": 2048,
    "stream": True,
    "temperature": 0.7,
    "system": [{"type": "text", "text": "You are a helpful coding assistant. " * 10}],
    "messages": [
        {"role": "user", "content": 'Boston, São Paulo, 東京 — \u00e9\U0001f600\n"quoted" \\ tab\t'},
        {"role": "assistant", "content": [{"type": "text", "text": "ok"}]},
    ],
    "tools": [{"name": "tool_0", "input_schema": {"type": "object", "properties": {"a": {"type": "string"}}}}],
    "none": None,
    "true": True,
    "false": False,
    "int": 42,
    "float": -12.5,
}


def test_plain_body_parses_equal_to_stdlib() -> None:
    serialized: Final = _dumps_json_request_body(_PLAIN_BODY)
    assert isinstance(serialized, (str, bytes))
    assert _parsed(serialized) == json.loads(json.dumps(_PLAIN_BODY))


def test_unicode_content_roundtrips() -> None:
    serialized: Final = _dumps_json_request_body({"text": "café — 東京 😀 \u2028"})
    assert _parsed(serialized)["text"] == "café — 東京 😀 \u2028"  # pyright: ignore[reportIndexIssue]


@pytest.mark.parametrize(
    "body",
    (
        {"value": float("nan")},
        {"nested": [1, {"value": float("inf")}]},
        {"value": float("-inf")},
        {"ok": "text", "value": [float("nan"), 1]},
    ),
    ids=("nan", "nested-inf", "neg-inf", "mixed"),
)
def test_non_finite_floats_fall_back_to_stdlib(body: dict[str, object]) -> None:
    """meteorjson writes NaN/Infinity as null; the helper must keep stdlib output instead."""
    serialized: Final = _dumps_json_request_body(body)
    assert isinstance(serialized, str)
    assert serialized == json.dumps(body)


@pytest.mark.parametrize(
    "body",
    (
        {1: "a"},
        {None: "a"},
        {2.5: "a"},
        {True: "a"},
    ),
    ids=("int-key", "none-key", "float-key", "bool-key"),
)
def test_non_str_dict_keys_fall_back_to_stdlib(body: dict[object, object]) -> None:
    serialized: Final = _dumps_json_request_body(body)  # pyright: ignore[reportArgumentType]
    assert isinstance(serialized, str)
    assert serialized == json.dumps(body)


def test_unsupported_dict_key_keeps_stdlib_error() -> None:
    body: Final = {(1, 2): "a"}
    with pytest.raises(TypeError) as stdlib_error:
        json.dumps(body)
    with pytest.raises(TypeError) as helper_error:
        _dumps_json_request_body(body)  # pyright: ignore[reportArgumentType]
    assert str(helper_error.value) == str(stdlib_error.value)


@pytest.mark.parametrize(
    "bad_value",
    (
        datetime.datetime(2026, 1, 2, 3, 4, 5),
        datetime.date(2026, 1, 2),
        decimal.Decimal("1.25"),
        object(),
        {1, 2},
        b"bytes",
        type("StrSubclass", (str,), {})("x"),
        type("FloatSubclass", (float,), {})(1.5),
    ),
    ids=("datetime", "date", "decimal", "object", "set", "bytes", "str-subclass", "float-subclass"),
)
def test_unsupported_values_keep_stdlib_result_or_error(bad_value: object) -> None:
    body: Final = {"value": bad_value}
    try:
        expected: Final = json.dumps(body)
    except TypeError as stdlib_error:
        with pytest.raises(TypeError) as helper_error:
            _dumps_json_request_body(body)
        assert str(helper_error.value) == str(stdlib_error)
    else:
        serialized: Final = _dumps_json_request_body(body)
        assert isinstance(serialized, str)
        assert serialized == expected


def test_oversized_int_falls_back_to_stdlib() -> None:
    """meteorjson rejects ints outside int64; stdlib serializes them exactly."""
    body: Final = {"value": 10**30}
    serialized: Final = _dumps_json_request_body(body)
    assert isinstance(serialized, str)
    assert serialized == json.dumps(body)


def test_lone_surrogate_falls_back_to_stdlib() -> None:
    """meteorjson rejects non-UTF-8 strings; stdlib emits an escaped surrogate as before."""
    body: Final = {"value": "a\ud800b"}
    serialized: Final = _dumps_json_request_body(body)
    assert isinstance(serialized, str)
    assert serialized == json.dumps(body)


def test_stdlib_used_when_meteorjson_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(llm_http_handler, "_meteorjson", None)
    serialized: Final = _dumps_json_request_body(_PLAIN_BODY)
    assert isinstance(serialized, str)
    assert serialized == json.dumps(_PLAIN_BODY)


class _FakeMeteorJSON:
    def __init__(self, *, fail: bool = False) -> None:
        self.calls: list[object] = []
        self.fail = fail

    def dumps(self, value: object) -> bytes:
        self.calls.append(value)
        if self.fail:
            raise TypeError("simulated encoder failure")
        return json.dumps(value, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def test_fast_encoder_used_for_plain_json(monkeypatch: pytest.MonkeyPatch) -> None:
    fake: Final = _FakeMeteorJSON()
    monkeypatch.setattr(llm_http_handler, "_meteorjson", fake)
    serialized: Final = _dumps_json_request_body(_PLAIN_BODY)
    assert isinstance(serialized, bytes)
    assert len(fake.calls) == 1
    assert _parsed(serialized) == json.loads(json.dumps(_PLAIN_BODY))


def test_fast_encoder_error_falls_back_to_stdlib(monkeypatch: pytest.MonkeyPatch) -> None:
    fake: Final = _FakeMeteorJSON(fail=True)
    monkeypatch.setattr(llm_http_handler, "_meteorjson", fake)
    serialized: Final = _dumps_json_request_body(_PLAIN_BODY)
    assert isinstance(serialized, str)
    assert serialized == json.dumps(_PLAIN_BODY)
    assert len(fake.calls) == 1


@pytest.mark.parametrize(
    "body",
    (
        {"value": float("nan")},
        {1: "a"},
        {"value": datetime.datetime(2026, 1, 2)},
        {"value": type("StrSubclass", (str,), {})("x")},
        {"value": object()},
    ),
    ids=("nan", "int-key", "datetime", "str-subclass", "object"),
)
def test_fast_encoder_not_called_for_fallback_payloads(
    monkeypatch: pytest.MonkeyPatch, body: dict[object, object]
) -> None:
    fake: Final = _FakeMeteorJSON()
    monkeypatch.setattr(llm_http_handler, "_meteorjson", fake)
    try:
        expected: Final = json.dumps(body)
    except TypeError:
        with pytest.raises(TypeError):
            _dumps_json_request_body(body)  # pyright: ignore[reportArgumentType]
    else:
        serialized: Final = _dumps_json_request_body(body)  # pyright: ignore[reportArgumentType]
        assert isinstance(serialized, str)
        assert serialized == expected
    assert fake.calls == []


def _provider_config() -> Mock:
    config: Final = Mock()
    config.max_retry_on_unprocessable_entity_error = 1
    return config


def _ok_response() -> Mock:
    response: Final = Mock()
    response.status_code = 200
    return response


@pytest.mark.asyncio
async def test_make_common_async_call_sends_equivalent_json() -> None:
    client: Final = Mock()
    client.post = AsyncMock(return_value=_ok_response())
    await BaseLLMHTTPHandler()._make_common_async_call(
        async_httpx_client=client,
        provider_config=_provider_config(),
        api_base="http://upstream/v1/chat/completions",
        headers={"content-type": "application/json"},
        data=_PLAIN_BODY,
        timeout=5.0,
        litellm_params={},
        logging_obj=Mock(),
        stream=True,
    )
    sent: Final = client.post.await_args.kwargs["data"]
    assert _parsed(sent) == json.loads(json.dumps(_PLAIN_BODY))


@pytest.mark.asyncio
async def test_make_common_async_call_passes_signed_body_through() -> None:
    client: Final = Mock()
    client.post = AsyncMock(return_value=_ok_response())
    signed: Final = b'{"signed":true}'
    await BaseLLMHTTPHandler()._make_common_async_call(
        async_httpx_client=client,
        provider_config=_provider_config(),
        api_base="http://upstream/v1/chat/completions",
        headers={},
        data=_PLAIN_BODY,
        timeout=5.0,
        litellm_params={},
        logging_obj=Mock(),
        signed_json_body=signed,
    )
    assert client.post.await_args.kwargs["data"] is signed


@pytest.mark.asyncio
async def test_make_common_async_call_reserializes_mutated_body_on_retry() -> None:
    error_response: Final = Mock()
    error_response.status_code = 422
    http_error: Final = httpx.HTTPStatusError(
        "unprocessable", request=httpx.Request("POST", "http://upstream"), response=httpx.Response(422)
    )
    client: Final = Mock()
    client.post = AsyncMock(side_effect=[http_error, _ok_response()])
    config: Final = Mock()
    config.max_retry_on_unprocessable_entity_error = 2
    config.should_retry_llm_api_inside_llm_translation_on_http_error = Mock(return_value=True)

    def _mutate(e: httpx.HTTPStatusError, request_data: dict[str, object]) -> dict[str, object]:
        request_data["stream"] = False
        return request_data

    config.transform_request_on_unprocessable_entity_error = _mutate
    await BaseLLMHTTPHandler()._make_common_async_call(
        async_httpx_client=client,
        provider_config=config,
        api_base="http://upstream/v1/chat/completions",
        headers={},
        data={"model": "m", "stream": True},
        timeout=5.0,
        litellm_params={},
        logging_obj=Mock(),
    )
    assert client.post.await_count == 2
    first: Final = _parsed(client.post.await_args_list[0].kwargs["data"])
    second: Final = _parsed(client.post.await_args_list[1].kwargs["data"])
    assert first == {"model": "m", "stream": True}
    assert second == {"model": "m", "stream": False}


def test_make_common_sync_call_sends_equivalent_json() -> None:
    client: Final = Mock()
    client.post = Mock(return_value=_ok_response())
    BaseLLMHTTPHandler()._make_common_sync_call(
        sync_httpx_client=client,
        provider_config=_provider_config(),
        api_base="http://upstream/v1/chat/completions",
        headers={"content-type": "application/json"},
        data=_PLAIN_BODY,
        timeout=5.0,
        litellm_params={},
        logging_obj=Mock(),
        stream=True,
    )
    sent: Final = client.post.call_args.kwargs["data"]
    assert _parsed(sent) == json.loads(json.dumps(_PLAIN_BODY))


def test_make_common_sync_call_falls_back_for_nan_body() -> None:
    client: Final = Mock()
    client.post = Mock(return_value=_ok_response())
    body: Final = {"model": "m", "temperature": float("nan")}
    BaseLLMHTTPHandler()._make_common_sync_call(
        sync_httpx_client=client,
        provider_config=_provider_config(),
        api_base="http://upstream/v1/chat/completions",
        headers={},
        data=body,
        timeout=5.0,
        litellm_params={},
        logging_obj=Mock(),
    )
    sent: Final = client.post.call_args.kwargs["data"]
    assert isinstance(sent, str)
    assert sent == json.dumps(body)
    assert math.isnan(json.loads(sent)["temperature"])
