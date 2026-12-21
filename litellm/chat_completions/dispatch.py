import inspect
from collections.abc import Awaitable, Callable, Coroutine, Mapping
from types import MappingProxyType
from typing import Final, TypeAlias, cast  # noqa: TID251  # native binding selects a sync result or an async awaitable

from litellm import main
from litellm.rust_bridge import detectors
from litellm.rust_bridge.catalog import Feature, Route, RouteContext
from litellm.rust_bridge.chat_completions import detectors as route_detectors
from litellm.rust_bridge.chat_completions.entrypoints import (
    NATIVE_ACOMPLETION,
    NATIVE_COMPLETION,
)
from litellm.rust_bridge.dispatch import PublicDispatch
from litellm.rust_bridge.public_call import (
    AsyncFlag,
    NativeCall,
    bind,
    native_acall_hook,
    native_call,
    native_call_hook,
    optional_sequence,
    optional_str,
    signature,
)
from litellm.types.utils import ModelResponse
from litellm.utils import CustomStreamWrapper

__all__ = ("acompletion", "completion")

ChatResult: TypeAlias = ModelResponse | CustomStreamWrapper
PythonCompletion: TypeAlias = Callable[..., ChatResult | Coroutine[object, object, ChatResult]]
PythonAcompletion: TypeAlias = Callable[..., Awaitable[ChatResult]]


def _python_completion() -> PythonCompletion:
    return cast(  # cast-ok: forward the original call shape through the Python @client decorator
        PythonCompletion,
        main.completion,  # noqa: TID251  # dispatch boundary owns this Python fallback
    )


def _python_acompletion() -> PythonAcompletion:
    return cast(  # cast-ok: forward the original call shape through the Python @client decorator
        PythonAcompletion,
        main.acompletion,  # noqa: TID251  # dispatch boundary owns this Python fallback
    )


_PYTHON_COMPLETION: Final = _python_completion()
_COMPLETION: Final = signature(_PYTHON_COMPLETION)
_FLAG: Final = AsyncFlag("acompletion", sync=_COMPLETION)
_PYTHON_ACOMPLETION: Final = _python_acompletion()
_ACOMPLETION: Final = signature(_PYTHON_ACOMPLETION)

_FastSignature: TypeAlias = tuple[tuple[str, ...], Mapping[str, object]]


def _fast_signature(legacy: inspect.Signature) -> _FastSignature | None:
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


_FAST_COMPLETION: Final = _fast_signature(_COMPLETION)
_FAST_ACOMPLETION: Final = _fast_signature(_ACOMPLETION)


def _fast_signature_for(legacy: inspect.Signature) -> _FastSignature | None:
    if legacy is _COMPLETION:
        return _FAST_COMPLETION
    if legacy is _ACOMPLETION:
        return _FAST_ACOMPLETION
    return None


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
        if optional_sequence(kwargs.get("messages", defaults.get("messages"))) is None:
            return None
        return NativeCall(args=args, kwargs=kwargs, base=defaults)
    fields: Final = bind(legacy, args, kwargs)
    if fields is None:
        return None
    model: Final = fields.get("model")
    messages: Final = optional_sequence(fields.get("messages"))
    if not isinstance(model, str) or messages is None:
        return None
    return native_call(legacy, args, kwargs)


_FEATURES: Final[detectors.Detectors] = MappingProxyType(
    {
        **detectors.COMMON,
        Feature.MOCK_RESPONSE: route_detectors.chat_mock_response,
        Feature.AGENTIC_LOOP_HOOK: route_detectors.chat_agentic_loop_hook,
        Feature.RESPONSE_CACHE: detectors.response_cache,
        Feature.STREAMING: detectors.streaming,
        Feature.DROP_PARAMS: detectors.drop_params,
        Feature.MODIFY_PARAMS: detectors.modify_params,
        Feature.EXTRA_BODY: detectors.extra_body,
        Feature.RETRIES_FALLBACKS: route_detectors.chat_retries_fallbacks,
        Feature.PROMPT_MANAGEMENT: detectors.prompt_management,
        Feature.CACHE_CONTROL_INJECTION: detectors.cache_control_injection,
        Feature.MODEL_PARAM_GATING: route_detectors.chat_model_param_gating,
        Feature.MODEL_LIST: route_detectors.model_list,
        Feature.MODEL_ALIAS_MAP: route_detectors.model_alias_map,
    }
)


def _context(request: NativeCall) -> RouteContext:
    resolved: Final = request.resolved
    return RouteContext(
        Route.CHAT_COMPLETIONS,
        provider=optional_str(resolved.get("custom_llm_provider")),
        model=str(resolved["model"]),
        features=detectors.detected(_FEATURES, request),
    )


_DISPATCH: Final = PublicDispatch(
    route=Route.CHAT_COMPLETIONS,
    request=lambda args, kwargs: _public_request(_COMPLETION, args, kwargs),
    context=_context,
)

_ADISPATCH: Final = PublicDispatch(
    route=Route.CHAT_COMPLETIONS,
    request=lambda args, kwargs: _public_request(_ACOMPLETION, args, kwargs),
    context=_context,
)


def completion(
    *args: object,
    **kwargs: object,  # kwargs-ok: preserve the public chat completions call shape
) -> ChatResult | Coroutine[object, object, ChatResult]:
    python: Final = _PYTHON_COMPLETION
    if _FLAG.requested(kwargs):
        return acompletion(**_FLAG.keywords(args, kwargs))
    return _DISPATCH.run(
        args,
        _FLAG.dropped(kwargs),
        python=python,
        binding=NATIVE_COMPLETION,
        native=native_call_hook,
    )


async def acompletion(*args: object, **kwargs: object) -> ChatResult:  # kwargs-ok: preserve the public call shape
    python: Final = _PYTHON_ACOMPLETION
    return await _ADISPATCH.arun(
        args,
        _FLAG.dropped(kwargs),
        python=python,
        binding=NATIVE_ACOMPLETION,
        native=native_acall_hook,
    )


completion.__doc__ = _PYTHON_COMPLETION.__doc__
completion.__wrapped__ = _PYTHON_COMPLETION  # pyright: ignore[reportFunctionMemberAccess]  # inspect.signature follows __wrapped__ to the legacy signature
acompletion.__doc__ = _PYTHON_ACOMPLETION.__doc__
acompletion.__wrapped__ = _PYTHON_ACOMPLETION  # pyright: ignore[reportFunctionMemberAccess]  # inspect.signature follows __wrapped__ to the legacy signature
