import inspect
from collections.abc import AsyncIterator, Awaitable, Callable, Coroutine, Iterator, Mapping
from types import MappingProxyType
from typing import Final, TypeAlias, cast  # noqa: TID251  # native binding selects a sync result or an async awaitable

from litellm.constants import COMPLETION_HTTP_FALLBACK_SECONDS
from litellm.exceptions import BadRequestError, UnsupportedParamsError
from litellm.litellm_core_utils.get_llm_provider_logic import get_llm_provider
from litellm.litellm_core_utils.request_timeout_resolver import get_configured_request_timeout
from litellm.llms.anthropic.messages.deferred_tools import usable_deferred_tools_mode
from litellm.llms.anthropic.messages.native import handler as main
from litellm.llms.anthropic.messages.native.utils import provider_messages_config
from litellm.llms.custom_httpx.llm_http_handler import BaseLLMHTTPHandler
from litellm.rust_bridge import catalog, detectors
from litellm.rust_bridge.catalog import Feature, Route, RouteContext, Target
from litellm.rust_bridge.configuration import Rollout
from litellm.rust_bridge.dispatch import PublicDispatch
from litellm.rust_bridge.messages.entrypoints import (
    NATIVE_AMESSAGES,
    NATIVE_MESSAGES,
)
from litellm.rust_bridge.public_call import (
    AsyncFlag,
    NativeCall,
    bind,
    native_acall_hook,
    native_call,
    native_call_hook,
    optional_str,
    signature,
)
from litellm.types.llms.anthropic_messages.anthropic_response import AnthropicMessagesResponse
from litellm.types.router import GenericLiteLLMParams

__all__ = ("anthropic_messages", "anthropic_messages_handler")

MessagesResult: TypeAlias = AnthropicMessagesResponse | Iterator[bytes] | AsyncIterator[object]
PythonMessages: TypeAlias = Callable[..., MessagesResult | Coroutine[object, object, MessagesResult]]
PythonAmessages: TypeAlias = Callable[..., Awaitable[MessagesResult]]


def _python_messages() -> PythonMessages:
    return cast(  # cast-ok: forward the original call shape through the legacy handler
        PythonMessages,
        main.anthropic_messages_handler,  # noqa: TID251  # dispatch boundary owns this Python fallback
    )


def _python_amessages() -> PythonAmessages:
    return cast(  # cast-ok: forward the original call shape through the Python @client decorator
        PythonAmessages,
        main.anthropic_messages,  # noqa: TID251  # dispatch boundary owns this Python fallback
    )


_PYTHON_MESSAGES: Final = _python_messages()
_MESSAGES: Final = signature(_PYTHON_MESSAGES)
_FLAG: Final = AsyncFlag("is_async", sync=_MESSAGES, is_set=bool)
_PYTHON_AMESSAGES: Final = _python_amessages()
_AMESSAGES: Final = signature(_PYTHON_AMESSAGES)

_FastSignature: TypeAlias = tuple[tuple[str, ...], Mapping[str, object]]


def _fast_signature(legacy: inspect.Signature) -> _FastSignature | None:
    """Precomputed parameter facts for the common keyword-only call shape.

    For a call with no positional args, the signature accepts it iff every required
    parameter is present in kwargs (both public entries declare **kwargs), and the
    NativeCall base is just the signature defaults, which can be shared read-only.
    """
    required: list[str] = []
    defaults: dict[str, object] = {}
    accepts_kwargs = False
    for name, parameter in legacy.parameters.items():
        if parameter.kind is inspect.Parameter.VAR_KEYWORD:
            accepts_kwargs = True
            continue
        if parameter.kind is inspect.Parameter.VAR_POSITIONAL:
            continue
        if parameter.kind is inspect.Parameter.POSITIONAL_ONLY:
            return None
        if parameter.default is inspect.Parameter.empty:
            required.append(name)
        else:
            defaults[name] = parameter.default
    if not accepts_kwargs:
        return None
    return tuple(required), MappingProxyType(defaults)


_FAST_MESSAGES: Final = _fast_signature(_MESSAGES)
_FAST_AMESSAGES: Final = _fast_signature(_AMESSAGES)


def _fast_signature_for(legacy: inspect.Signature) -> _FastSignature | None:
    if legacy is _MESSAGES:
        return _FAST_MESSAGES
    if legacy is _AMESSAGES:
        return _FAST_AMESSAGES
    return None


def _bind_request(
    legacy: inspect.Signature, args: tuple[object, ...], kwargs: Mapping[str, object]
) -> NativeCall | None:
    fast: Final = _fast_signature_for(legacy)
    if fast is not None and not args:
        required, defaults = fast
        for name in required:
            if name not in kwargs:
                return None
        return NativeCall(args=args, kwargs=kwargs, base=defaults)
    if bind(legacy, args, kwargs) is None:
        return None
    return native_call(legacy, args, kwargs)


def _native_kwargs(fields: Mapping[str, object], kwargs: Mapping[str, object]) -> Mapping[str, object]:
    """The native call takes one timeout, resolved from timeout, request_timeout and stream_timeout as Python's."""
    timeout_param: Final = kwargs.get("timeout")
    request_timeout: Final = kwargs.get("request_timeout")
    stream_timeout: Final = kwargs.get("stream_timeout")
    stream: Final = bool(fields.get("stream"))
    effective_stream_timeout: Final = stream_timeout if stream else None
    if (
        timeout_param is None
        and request_timeout is None
        and (stream_timeout is None or type(stream_timeout) in (int, float))
        and effective_stream_timeout is None
        and get_configured_request_timeout() is None
    ):
        return kwargs
    # Scalar timeouts never consult provider HTTP-timeout support in CompletionTimeout:
    # resolve them directly, matching BaseLLMHTTPHandler._resolve_anthropic_messages_timeout
    # without building GenericLiteLLMParams or resolving the provider.
    if (
        (timeout_param is None or type(timeout_param) in (int, float))
        and (request_timeout is None or type(request_timeout) in (int, float))
        and (stream_timeout is None or type(stream_timeout) in (int, float))
    ):
        _ = fields["model"]
        global_timeout: Final = get_configured_request_timeout()
        explicit: Final = timeout_param if timeout_param is not None else request_timeout
        request_limit: Final = (
            float(explicit)
            if explicit is not None
            else float(global_timeout if global_timeout is not None else COMPLETION_HTTP_FALLBACK_SECONDS)
        )
        resolved_timeout: Final = (
            float(effective_stream_timeout) if effective_stream_timeout is not None else request_limit
        )
        return {**kwargs, "timeout": resolved_timeout}
    _, provider = _resolved_model(str(fields["model"]), optional_str(fields.get("custom_llm_provider")))
    timeout: Final = BaseLLMHTTPHandler._resolve_anthropic_messages_timeout(  # pyright: ignore[reportPrivateUsage]  # the handler's own timeout resolution
        litellm_params=GenericLiteLLMParams(
            timeout=timeout_param,
            request_timeout=request_timeout,
            stream_timeout=stream_timeout,
        ),
        stream=stream,
        custom_llm_provider=provider or "",
    )
    if timeout is None:
        return kwargs
    return {**kwargs, "timeout": timeout}


def _public_request(
    legacy: inspect.Signature, args: tuple[object, ...], kwargs: Mapping[str, object]
) -> NativeCall | None:
    fast: Final = _fast_signature_for(legacy)
    if fast is not None and not args:
        required, defaults = fast
        for name in required:
            if name not in kwargs:
                return None
        model: Final = kwargs.get("model", defaults.get("model"))
        if not isinstance(model, str):
            return None
        return NativeCall(args=args, kwargs=_native_kwargs(kwargs, kwargs), base=defaults)
    fields: Final = bind(legacy, args, kwargs)
    if fields is None:
        return None
    model: Final = fields.get("model")
    if not isinstance(model, str):
        return None
    return native_call(legacy, args, _native_kwargs(fields, kwargs))


def _resolved_model(model: str, provider: str | None) -> tuple[str, str | None]:
    try:
        resolved_model, resolved_provider, _, _ = get_llm_provider(model, provider)
    except BadRequestError:
        return model, provider
    return resolved_model, resolved_provider


def _resolved(request: NativeCall) -> tuple[str, str | None]:
    resolved: Final = request.resolved
    return _resolved_model(str(resolved["model"]), optional_str(resolved.get("custom_llm_provider")))


def _route_target(
    requested_model: str,
    model: str,
    provider: str | None,
    model_info: object,
    api_base: str | None,
    compacting: bool,
) -> Target:
    if provider_messages_config(model, provider, api_base) is not None:
        return Target.MESSAGES
    if main._deployment_passes_through_anthropic_messages(model_info):  # pyright: ignore[reportPrivateUsage]  # the handler's own passthrough opt-in
        return Target.MESSAGES_PASSTHROUGH
    if not compacting and main._should_route_to_responses_api(  # pyright: ignore[reportPrivateUsage]  # the handler's own translation choice
        provider,
        requested_model,
        model,
        model_info,
        native_deferred_tools=usable_deferred_tools_mode(model_info, provider) == "native",
    ):
        return Target.RESPONSES
    return Target.CHAT_COMPLETIONS


def _target_resolved(resolved: Mapping[str, object], model: str, provider: str | None) -> Target:
    api_base: Final = resolved.get("api_base")
    return _route_target(
        str(resolved["model"]),
        model,
        provider,
        resolved.get("model_info"),
        api_base if isinstance(api_base, str) else None,
        compacting=resolved.get("compaction") is not None,
    )


def _target(request: NativeCall, model: str, provider: str | None) -> Target:
    return _target_resolved(request.resolved, model, provider)


def messages_target(model: str, custom_llm_provider: str | None, model_info: object, api_base: str | None) -> Target:
    resolved_model, resolved_provider = _resolved_model(model, custom_llm_provider)
    return _route_target(model, resolved_model, resolved_provider, model_info, api_base, compacting=False)


_NATIVE_COMMON_FEATURES: Final = frozenset(
    {
        Feature.TIMEOUT_VARIANTS,
        Feature.LATEST_ALIAS,
        Feature.MOCK_RESPONSE,
        Feature.CALLER_CLIENT,
        Feature.TLS_POLICY,
        Feature.AGENTIC_LOOP_HOOK,
        Feature.PROXY_MCP_TOOLS,
    }
)

_FEATURES: Final[detectors.Detectors] = MappingProxyType(
    {feature: detect for feature, detect in detectors.COMMON.items() if feature not in _NATIVE_COMMON_FEATURES}
)


def _context(request: NativeCall, features: detectors.Detectors) -> RouteContext:
    resolved: Final = request.resolved
    requested_model: Final = str(resolved["model"])
    model, provider = _resolved_model(requested_model, optional_str(resolved.get("custom_llm_provider")))
    return RouteContext(
        Route.MESSAGES,
        provider=provider,
        model=requested_model,
        target=_target_resolved(resolved, model, provider),
        features=detectors.detected(features, request),
    )


_DISPATCH: Final = PublicDispatch(
    route=Route.MESSAGES,
    request=lambda args, kwargs: _public_request(_MESSAGES, args, kwargs),
    context=lambda request: _context(request, _FEATURES),
)

_ADISPATCH: Final = PublicDispatch(
    route=Route.MESSAGES,
    request=lambda args, kwargs: _public_request(_AMESSAGES, args, kwargs),
    context=lambda request: _context(request, _FEATURES),
)


def _unsupported_features(features: detectors.Detectors, request: NativeCall) -> tuple[str, ...]:
    try:
        return tuple(sorted(feature.value for feature in detectors.detected(features, request)))
    except Exception:  # noqa: BLE001  # a failing detector names nothing, and the call is refused all the same
        return ()


def _checked_target_resolved(resolved: Mapping[str, object], model: str, provider: str | None) -> Target | None:
    try:
        return _target_resolved(resolved, model, provider)
    except Exception:  # noqa: BLE001  # the provider alone still decides whether the call has a Python path
        return None


def _checked_target(request: NativeCall, model: str, provider: str | None) -> Target | None:
    return _checked_target_resolved(request.resolved, model, provider)


def _rust_only_refusal(
    legacy: inspect.Signature, features: detectors.Detectors, args: tuple[object, ...], kwargs: Mapping[str, object]
) -> UnsupportedParamsError | None:
    request: Final = _bind_request(legacy, args, kwargs)
    if request is None:
        return None
    resolved: Final = request.resolved
    requested_model: Final = resolved.get("model")
    if not isinstance(requested_model, str):
        return None
    model, provider = _resolved_model(requested_model, optional_str(resolved.get("custom_llm_provider")))
    context: Final = RouteContext(
        Route.MESSAGES,
        provider=provider,
        model=requested_model,
        target=_checked_target_resolved(resolved, model, provider),
    )
    if catalog.rollout(context) is not Rollout.RUST_REQUIRED:
        return None
    unsupported: Final = _unsupported_features(features, request)
    return UnsupportedParamsError(
        message=(
            f"provider {provider} on /v1/messages runs only on the Rust path, which does not support "
            f"{', '.join(unsupported) if unsupported else 'this call'}"
        ),
        llm_provider=provider,
        model=requested_model,
    )


def _python_messages_handler(
    *args: object,
    **kwargs: object,  # kwargs-ok: forwards the public call shape
) -> MessagesResult | Coroutine[object, object, MessagesResult]:
    refusal: Final = _rust_only_refusal(_MESSAGES, _FEATURES, args, kwargs)
    if refusal is not None:
        raise refusal
    return _PYTHON_MESSAGES(*args, **kwargs)


async def _python_anthropic_messages(*args: object, **kwargs: object) -> MessagesResult:  # kwargs-ok: public call shape
    refusal: Final = _rust_only_refusal(_AMESSAGES, _FEATURES, args, kwargs)
    if refusal is not None:
        raise refusal
    return await _PYTHON_AMESSAGES(*args, **kwargs)


def anthropic_messages_handler(
    *args: object,
    **kwargs: object,  # kwargs-ok: preserve the public Anthropic Messages call shape
) -> MessagesResult | Coroutine[object, object, MessagesResult]:
    if _FLAG.requested(kwargs):
        return anthropic_messages(**_FLAG.keywords(args, kwargs))
    return _DISPATCH.run(
        args,
        _FLAG.dropped(kwargs),
        python=_python_messages_handler,
        binding=NATIVE_MESSAGES,
        native=native_call_hook,
    )


async def anthropic_messages(*args: object, **kwargs: object) -> MessagesResult:  # kwargs-ok: public call shape
    return await _ADISPATCH.arun(
        args,
        _FLAG.dropped(kwargs),
        python=_python_anthropic_messages,
        binding=NATIVE_AMESSAGES,
        native=native_acall_hook,
    )


anthropic_messages_handler.__doc__ = _PYTHON_MESSAGES.__doc__
anthropic_messages_handler.__wrapped__ = _PYTHON_MESSAGES  # pyright: ignore[reportFunctionMemberAccess]  # inspect.signature follows __wrapped__ to the legacy signature
anthropic_messages.__doc__ = _PYTHON_AMESSAGES.__doc__
anthropic_messages.__wrapped__ = _PYTHON_AMESSAGES  # pyright: ignore[reportFunctionMemberAccess]  # inspect.signature follows __wrapped__ to the legacy signature
