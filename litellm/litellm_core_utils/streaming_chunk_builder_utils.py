import base64
import builtins
import time
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from itertools import chain, groupby, takewhile
from types import MappingProxyType
from typing import TYPE_CHECKING, Final, Literal, Optional, Protocol, TypeAlias, TypedDict, TypeVar, Union, cast

from pydantic import BaseModel, TypeAdapter, ValidationError
from typing_extensions import ReadOnly, Required
from typing_extensions import TypedDict as ExtraItemsTypedDict

import litellm
from litellm._logging import verbose_logger
from litellm.constants import STREAM_USAGE_METRICS_FIELD, VLLM_CHOICE_FIELDS, VLLM_STREAM_PROMPT_FIELDS
from litellm.cost.shared.guardrail_cost import BEDROCK_TRACE_FIELDS, object_items, object_mapping
from litellm.litellm_core_utils.core_helpers import (
    PROVIDERS_BILLED_FROM_THEIR_OWN_USAGE_FIELDS,
    UPSTREAM_USAGE_COST,
    as_str_mapping,
    chunk_usage,
    finite_cost,
    provider_reported_usage_cost,
    require_attributes,
    stamp_litellm_bill_on_usage,
)
from litellm.litellm_core_utils.hidden_params import (
    HIDDEN_PARAMS_ATTR,
    get_hidden_params,
    set_hidden_param,
    set_hidden_params,
)
from litellm.litellm_core_utils.llm_response_utils.convert_dict_to_response import partition_annotations
from litellm.litellm_core_utils.model_cost_table import published
from litellm.litellm_core_utils.prompt_templates.common_utils import (
    get_content_from_model_response,  # pyright: ignore[reportUnknownVariableType]  # response param accepts an untyped dict
)
from litellm.litellm_core_utils.redact_messages import drop_token_ids
from litellm.litellm_core_utils.token_counter import usage_tokenizer_model
from litellm.types.llms.openai import (
    AllMessageValues,
    ChatCompletionAssistantContentValue,
    ChatCompletionAudioDelta,
)
from litellm.types.utils import (
    CacheCreationTokenDetails,
    ChatCompletionAudioResponse,
    ChatCompletionCustomToolCallPayload,
    ChatCompletionDeltaCustomToolCall,
    ChatCompletionDeltaCustomToolCallPayload,
    ChatCompletionDeltaToolCall,
    ChatCompletionMessageCustomToolCall,
    ChatCompletionMessageToolCall,
    Choices,
    CompletionTokensDetails,
    CompletionTokensDetailsWrapper,
    Delta,
    Function,
    FunctionCall,
    LlmProviders,
    Logprobs,
    Message,
    ModelResponse,
    ModelResponseStream,
    PromptTokensDetailsWrapper,
    ServerToolUse,
    StreamingChoices,
    TextChoices,
    TextCompletionResponse,
    UnreportedUsage,
    Usage,
    _model_getattr,
)
from litellm.utils import get_base_model_from_metadata, print_verbose, token_counter

if TYPE_CHECKING:
    from litellm.litellm_core_utils.litellm_logging import Logging
    from litellm.types.litellm_core_utils.streaming_chunk_builder_utils import (
        UsagePerChunk,
    )
    from litellm.types.llms.openai import (
        ChatCompletionRedactedThinkingBlock,
        ChatCompletionThinkingBlock,
    )


_NON_TOKEN_MODEL_COST_FIELDS: Final = (
    "cost_per_second",
    "input_cost_per_second",
    "output_cost_per_second",
    "input_cost_per_character",
    "output_cost_per_character",
)


def _is_positive_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and value > 0


def _model_info_bills_without_tokens(model_info: object) -> bool:
    fields: Final = as_str_mapping(model_info)
    return (
        fields is not None
        and fields.get("tiered_pricing") is None
        and not any(map(_is_positive_number, (fields.get("input_cost_per_token"), fields.get("output_cost_per_token"))))
        and any(fields.get(field) is not None for field in _NON_TOKEN_MODEL_COST_FIELDS)
    )


def _logging_uses_non_token_model_pricing(logging_obj: "Logging") -> bool:
    if logging_obj.custom_model_info is not None:
        return _model_info_bills_without_tokens(logging_obj.custom_model_info)
    catalog: Final = published()
    deployment: Final = logging_obj.get_router_model_id()
    if deployment is not None and _model_info_bills_without_tokens(catalog.get(deployment)):
        return True
    model: Final = get_base_model_from_metadata(logging_obj.model_call_details) or logging_obj.model
    if not model:
        return False
    provider_value: Final[object] = logging_obj.get_router_pricing_provider() or logging_obj.model_call_details.get(
        "custom_llm_provider"
    )
    provider: Final = provider_value if isinstance(provider_value, str) else None
    key: Final = litellm.utils.cached_cost_map_key(model, provider)
    entry: Final = catalog.get(key) if key is not None else None
    if entry is not None and not litellm.utils.looks_up_model_info_at_runtime(model, provider):
        return _model_info_bills_without_tokens(entry)
    try:
        return _model_info_bills_without_tokens(
            litellm.utils.cached_get_model_info_helper(model=model, custom_llm_provider=provider)
        )
    except Exception:  # noqa: BLE001  # unmapped models raise plain Exception
        return False


def has_stream_cost_without_token_usage(logging_obj: "Logging") -> bool:
    options: Final = as_str_mapping(getattr(logging_obj, "optional_params", None))
    return (
        logging_obj.custom_cost_per_second is not None
        or logging_obj.a2a_agent_cost_per_query is not None
        or logging_obj.model_call_details.get("additional_response_cost") is not None
        or getattr(logging_obj, "_provider_reported_cost", None) is not None
        or logging_obj.route_priced_cost is not None
        or any(value is not None for value in logging_obj.standard_built_in_tools_params.values())
        or (options is not None and options.get("web_search_options") is not None)
        or _logging_uses_non_token_model_pricing(logging_obj)
    )


_MISSING: Final = object()
_EMPTY_MAP: Final = MappingProxyType({})
_CLASS_ATTR_FALLBACK: dict[tuple[type, str], bool] = {}


def _class_needs_attr_fallback(cls: type, name: str) -> bool:
    key: Final = (cls, name)
    cached: Final = _CLASS_ATTR_FALLBACK.get(key)
    if cached is not None:
        return cached
    needs: Final = any(name in base.__dict__ for base in cls.__mro__)
    if not needs:
        getter: Final = getattr(cls, "__getattr__", None)
        needs = getter is not None and getter is not BaseModel.__getattr__ and getter is not _model_getattr
    _CLASS_ATTR_FALLBACK[key] = needs
    return needs


_FAST_STATE_MODELS: Final = (ModelResponseStream, StreamingChoices, Delta, Usage, ModelResponse)


def _field_or_missing(value: object, name: str) -> object:
    """Attribute or mapping-key lookup that returns ``_MISSING`` when absent.

    Pydantic models keep fields in ``__dict__``/``__pydantic_extra__``/
    ``__pydantic_private__``; reading them directly avoids pydantic's
    ``__getattr__`` on hot missing-field probes (e.g. stream chunks without
    ``usage``).
    """
    if isinstance(value, BaseModel):
        found = value.__dict__.get(name, _MISSING)
        if found is not _MISSING:
            return found
        extra: Final = value.__pydantic_extra__
        if extra is not None:
            found = extra.get(name, _MISSING)
            if found is not _MISSING:
                return found
        private: Final = value.__pydantic_private__
        if private is not None:
            found = private.get(name, _MISSING)
            if found is not _MISSING:
                return found
        cls: Final = type(value)
        if cls in _FAST_STATE_MODELS:
            return _MISSING
        if _class_needs_attr_fallback(cls, name):
            try:
                return getattr(value, name)
            except AttributeError:
                return _MISSING
        return _MISSING
    if isinstance(value, dict):
        return cast(Mapping[str, object], value).get(name, _MISSING)  # cast-ok: chunk dicts are untyped JSON
    if isinstance(value, Mapping):
        return cast(Mapping[str, object], value).get(name, _MISSING)
    if value is None:
        return _MISSING
    try:
        return getattr(value, name)
    except AttributeError:
        return _MISSING


def _field_of(value: object, name: str) -> object:
    if isinstance(value, BaseModel):
        found = value.__dict__.get(name, _MISSING)
        if found is not _MISSING:
            return found
        extra: Final = value.__pydantic_extra__
        if extra is not None:
            found = extra.get(name, _MISSING)
            if found is not _MISSING:
                return found
        private: Final = value.__pydantic_private__
        if private is not None:
            found = private.get(name, _MISSING)
            if found is not _MISSING:
                return found
        cls: Final = type(value)
        if cls in _FAST_STATE_MODELS:
            return None
        if _class_needs_attr_fallback(cls, name):
            return getattr(value, name, None)
        return None
    if isinstance(value, dict):
        return cast(Mapping[str, object], value).get(name)  # cast-ok: chunk dicts are untyped JSON
    if isinstance(value, Mapping):
        return cast(Mapping[str, object], value).get(name)
    if value is None:
        return None
    return getattr(value, name, None)


def _hidden_params_of(chunk: object) -> Mapping[str, object] | None:
    cls: Final = type(chunk)
    if cls is ModelResponseStream or cls is ModelResponse:
        private: Final = chunk.__pydantic_private__  # pyright: ignore[reportAttributeAccessIssue]  # narrowed by cls
        if private is not None:
            hidden = private.get("_hidden_params", _MISSING)
            if hidden is not _MISSING:
                if hidden is None:
                    return None
                if isinstance(hidden, dict):
                    return hidden
                return get_hidden_params(chunk)
    if isinstance(chunk, BaseModel):
        private = chunk.__pydantic_private__
        if private is not None:
            hidden = private.get("_hidden_params", _MISSING)
            if hidden is not _MISSING:
                if hidden is None:
                    return None
                if isinstance(hidden, dict):
                    return hidden
                return get_hidden_params(chunk)
    if isinstance(chunk, Mapping):
        hidden = cast(Mapping[str, object], chunk).get("_hidden_params")
        if isinstance(hidden, Mapping):
            return hidden
        if hidden is None:
            return None
        return get_hidden_params(chunk)
    hidden = _field_of(chunk, "_hidden_params")
    if hidden is None:
        return None
    if isinstance(hidden, dict):
        return hidden
    return get_hidden_params(chunk)


def _reported_usage_from_chunk(chunk: object) -> object:
    if type(chunk) is ModelResponseStream:
        extra = chunk.__pydantic_extra__
        reported: object = extra.get("usage") if extra is not None else None
        if reported is not None and not isinstance(reported, UnreportedUsage):
            return reported
        private = chunk.__pydantic_private__
        hidden = private.get("_hidden_params") if private is not None else None
        if type(hidden) is dict:
            hidden_usage: object = hidden.get("usage")
        else:
            hidden_map = _hidden_params_of(chunk)
            hidden_usage = hidden_map.get("usage") if hidden_map is not None else None
        return None if isinstance(hidden_usage, UnreportedUsage) else hidden_usage
    if isinstance(chunk, BaseModel):
        extra = chunk.__pydantic_extra__
        if extra is not None and "usage" in extra:
            reported = extra["usage"]
        else:
            reported = chunk.__dict__.get("usage")
            if reported is None and _class_needs_attr_fallback(type(chunk), "usage"):
                reported = getattr(chunk, "usage", None)
    elif isinstance(chunk, Mapping):
        reported = chunk_usage(chunk)
    else:
        reported = getattr(chunk, "usage", None)
    if reported is not None and not isinstance(reported, UnreportedUsage):
        return reported
    hidden = _hidden_params_of(chunk)
    usage: Final[object] = hidden.get("usage") if hidden is not None else None
    return None if isinstance(usage, UnreportedUsage) else usage


def chunk_has_reported_usage(chunk: object) -> bool:
    return _reported_usage_from_chunk(chunk) is not None


def _choice_has_annotations(choice: object) -> bool:
    if isinstance(choice, Mapping):
        delta: object = cast(Mapping[str, object], choice).get("delta")
    else:
        delta = _field_of(choice, "delta")
    if delta is None:
        return False
    if isinstance(delta, Mapping):
        annotations: object = cast(Mapping[str, object], delta).get("annotations")
    else:
        annotations = _field_of(delta, "annotations")
    return bool(annotations)


def _chunk_has_annotations(chunk: object, as_mapping: Mapping[str, object] | None) -> bool:
    choices: Final[object] = as_mapping.get("choices") if as_mapping is not None else getattr(chunk, "choices", None)
    if not isinstance(choices, (list, tuple)):
        return False
    typed_choices: Final = cast("Sequence[object]", choices)  # cast-ok: runtime-checked list or tuple
    return any(map(_choice_has_annotations, typed_choices))


def chunk_has_reported_spend(chunk: object) -> bool:
    if chunk_has_reported_usage(chunk):
        return True
    hidden: Final = get_hidden_params(chunk)
    if hidden is not None and (hidden.get(UPSTREAM_USAGE_COST) is not None or hidden.get("response_cost") is not None):
        return True
    as_mapping: Final = as_str_mapping(chunk)
    if _chunk_has_annotations(chunk, as_mapping):
        return True
    fields: Final = as_str_mapping(
        as_mapping.get("provider_specific_fields")
        if as_mapping is not None
        else getattr(chunk, "provider_specific_fields", None)
    )
    return fields is not None and any(field in fields for field in BEDROCK_TRACE_FIELDS)


def should_skip_partial_stream_rebuild(chunks: Iterable[object], logging_obj: "Logging") -> bool:
    return (
        litellm.disable_token_counter is True
        and not any(map(chunk_has_reported_spend, chunks))
        and not has_stream_cost_without_token_usage(logging_obj)
    )


class _UsageFields(ExtraItemsTypedDict, total=False, extra_items=object):
    pass


def _usage_fields(fields: Mapping[str, object]) -> _UsageFields:
    return _UsageFields(**fields)


class _SupportsModelDump(Protocol):
    def model_dump(self) -> Mapping[str, object]: ...


class _ThinkingBlockFragment(TypedDict, total=False):
    type: str | None
    data: str | None
    thinking: str | None
    signature: str | None
    text_offset: ReadOnly[int]


def _closes_a_thinking_block(fragment: "_ThinkingBlockFragment") -> bool:
    return bool(fragment.get("data") if fragment.get("type") == "redacted_thinking" else fragment.get("signature"))


def _with_text_offsets(
    thinking_blocks: Sequence[Union["ChatCompletionThinkingBlock", "ChatCompletionRedactedThinkingBlock"]],
    chunks: Sequence["_ThinkingChunk"],
) -> Iterator[Union["ChatCompletionThinkingBlock", "ChatCompletionRedactedThinkingBlock"]]:
    """
    A provider marks a thinking block written after text with the length of
    that text as ``text_offset``, on the block's first fragment. The combined
    block keeps it, so the turn can go back in the order it was written.
    """
    fragments: Final = tuple(chain.from_iterable(map(_thinking_fragments, chunks)))
    ends: Final = tuple(index + 1 for index, fragment in enumerate(fragments) if _closes_a_thinking_block(fragment))
    if len(ends) != len(thinking_blocks):
        yield from thinking_blocks
        return
    for block, start, end in zip(thinking_blocks, (0, *ends), ends):
        offset = next((f["text_offset"] for f in fragments[start:end] if "text_offset" in f), None)
        if offset is None:
            yield block
        elif block["type"] == "thinking":
            yield {**block, "text_offset": offset}
        else:
            yield {**block, "text_offset": offset}


def _thinking_fragments(chunk: "_ThinkingChunk") -> tuple["_ThinkingBlockFragment", ...]:
    return tuple(
        chain.from_iterable(
            thinking
            for choice in chunk["choices"]
            if isinstance(thinking := choice.get("delta", {}).get("thinking_blocks"), list)
        )
    )


class _ThinkingDelta(TypedDict, total=False):
    thinking_blocks: Sequence[_ThinkingBlockFragment]


class _ThinkingChoice(TypedDict, total=False):
    delta: _ThinkingDelta


class _ThinkingChunk(TypedDict):
    choices: Sequence[_ThinkingChoice]


class _ContentChoice(TypedDict, total=False):
    delta: Mapping[str, str | None]


class _ContentChunk(TypedDict):
    choices: Sequence[_ContentChoice]


class _FunctionCallDelta(TypedDict):
    function_call: ReadOnly[FunctionCall]


class _FunctionCallChoice(TypedDict):
    delta: ReadOnly[_FunctionCallDelta]


class _FunctionCallChunk(TypedDict):
    choices: ReadOnly[Sequence[_FunctionCallChoice]]


class _AudioDelta(TypedDict, total=False):
    audio: ChatCompletionAudioDelta | None


class _AudioChoice(TypedDict, total=False):
    delta: _AudioDelta


class _AudioChunk(TypedDict):
    choices: Sequence[_AudioChoice]


_ChunkHiddenParams: TypeAlias = dict[str, object]


class _BaseChunk(TypedDict, total=False):
    id: ReadOnly[str]
    object: ReadOnly[str]
    created: ReadOnly[int]
    model: ReadOnly[str]
    system_fingerprint: ReadOnly[str | None]
    provider_specific_fields: ReadOnly[Mapping[str, builtins.object] | None]
    service_tier: ReadOnly[str | None]
    choices: ReadOnly[Required[Sequence[StreamingChoices]]]
    _hidden_params: ReadOnly[_ChunkHiddenParams]


class _ToolCallFunctionFragment(TypedDict, total=False):
    name: ReadOnly[str]
    arguments: ReadOnly[str]
    provider_specific_fields: ReadOnly[dict[str, object]]


class _ToolCallCustomFragment(TypedDict, total=False):
    name: ReadOnly[str]
    input: ReadOnly[str]


class _ToolCallFragment(TypedDict, total=False):
    index: ReadOnly[int]
    id: ReadOnly[str | None]
    type: ReadOnly[str | None]
    function: ReadOnly[_ToolCallFunctionFragment | Function | None]
    custom: ReadOnly[_ToolCallCustomFragment | None]
    provider_specific_fields: ReadOnly[dict[str, object] | None]


class _ToolCallDelta(TypedDict, total=False):
    tool_calls: ReadOnly[Sequence[_ToolCallFragment | ChatCompletionDeltaToolCall | ChatCompletionDeltaCustomToolCall]]


class _ToolCallChoice(TypedDict, total=False):
    index: ReadOnly[int]
    delta: ReadOnly[_ToolCallDelta]


_ToolCallKey: TypeAlias = tuple[int, int]


@dataclass(frozen=True, slots=True)
class _ToolCallAccumulator:
    id: str | None = None
    name: str | None = None
    type: str | None = None
    custom_name: str | None = None
    provider_specific_fields: Mapping[str, object] | None = None


class _ToolCallChunk(TypedDict):
    choices: ReadOnly[Sequence[_ToolCallChoice]]


class _CacheTokenFields(Protocol):
    def get(self, key: Literal["cache_creation_input_tokens", "cache_read_input_tokens"], /) -> int | None: ...


class _SystemFingerprintField(Protocol):
    def get(self, key: Literal["system_fingerprint"], default: None, /) -> str | None: ...


class _UsageBearingChunk(TypedDict, total=False):
    usage: Usage | None
    _hidden_params: Mapping[str, str]
    choices: ReadOnly[Sequence[StreamingChoices | Mapping[str, object]]]


class _UsageSummary(TypedDict):
    prompt_tokens: int | None
    completion_tokens: int | None
    cache_creation_input_tokens: int | None
    cache_read_input_tokens: int | None
    completion_tokens_details: CompletionTokensDetails | None
    prompt_tokens_details: PromptTokensDetailsWrapper | None
    cost: float | None


def _reports_prompt_side_usage(usage_summary: "_UsageSummary") -> bool:
    return (
        (usage_summary["prompt_tokens"] or 0) > 0
        or (usage_summary["cache_creation_input_tokens"] or 0) > 0
        or (usage_summary["cache_read_input_tokens"] or 0) > 0
    )


def capture_cache_creation_token_details(
    prompt_tokens_details: PromptTokensDetailsWrapper | None,
    current: CacheCreationTokenDetails | None,
) -> CacheCreationTokenDetails | None:
    incoming: Final = cast(
        CacheCreationTokenDetails | None,
        getattr(prompt_tokens_details, "cache_creation_token_details", None),
    )
    if incoming is not None:
        return incoming
    return current


def attach_cache_creation_token_details(
    prompt_tokens_details: PromptTokensDetailsWrapper | None,
    cache_creation_token_details: CacheCreationTokenDetails | None,
) -> PromptTokensDetailsWrapper | None:
    if prompt_tokens_details is None or cache_creation_token_details is None:
        return prompt_tokens_details
    existing: Final = cast(
        CacheCreationTokenDetails | None,
        getattr(prompt_tokens_details, "cache_creation_token_details", None),
    )
    if existing is not None:
        return prompt_tokens_details
    return prompt_tokens_details.model_copy(update={"cache_creation_token_details": cache_creation_token_details})


def apply_grounding_request_counts(
    prompt_tokens_details: PromptTokensDetailsWrapper | None,
    web_search_requests: int | None,
    google_maps_grounding_requests: int | None,
) -> PromptTokensDetailsWrapper | None:
    updates: Final = MappingProxyType(
        {
            field: value
            for field, value in (
                ("web_search_requests", web_search_requests),
                ("google_maps_grounding_requests", google_maps_grounding_requests),
            )
            if value is not None
        }
    )
    if not updates:
        return prompt_tokens_details
    counted: Final = prompt_tokens_details if prompt_tokens_details is not None else PromptTokensDetailsWrapper()
    return counted.model_copy(update=updates)


_ChunkT = TypeVar("_ChunkT")


class ChunkProcessor:
    def __init__(self, chunks: list, messages: Sequence[object] | None = None):
        self.chunks = self._sort_chunks(chunks)
        self.messages = messages
        self.first_chunk = chunks[0]

    def _sort_chunks(self, chunks: list[_ChunkT]) -> list[_ChunkT]:
        if not chunks:
            return []

        first_chunk: Final = chunks[0]
        first_hidden_params: dict[str, object] = {}
        candidate = _hidden_params_of(first_chunk)
        if isinstance(candidate, dict):
            first_hidden_params = candidate

        if first_hidden_params.get("created_at"):

            def _created_at(chunk: object) -> int | float:
                if type(chunk) is ModelResponseStream:
                    private = chunk.__pydantic_private__
                    params = private.get("_hidden_params") if private is not None else None
                else:
                    params = _hidden_params_of(chunk)
                if isinstance(params, dict):
                    return cast(int | float, params.get("created_at", float("inf")))
                return float("inf")

            return sorted(chunks, key=_created_at)
        return chunks

    def update_model_response_with_hidden_params(
        self, model_response: ModelResponse, chunk: "_BaseChunk | None" = None
    ) -> ModelResponse:
        if chunk is None:
            return model_response
        # set hidden params from chunk to model_response
        if model_response is not None and hasattr(model_response, "_hidden_params"):
            chunk_hidden_params: Final = chunk.get("_hidden_params", {})
            if isinstance(chunk_hidden_params, dict):
                set_hidden_params(model_response, chunk_hidden_params)
            else:
                setattr(model_response, HIDDEN_PARAMS_ATTR, chunk_hidden_params)
        return model_response

    @staticmethod
    def _get_provider_response_model(
        chunks: Sequence["_BaseChunk"],
        first_chunk_model: str,
    ) -> str | None:
        models: list[str] = []
        for chunk in chunks:
            if type(chunk) is ModelResponseStream:
                private = chunk.__pydantic_private__
                hidden_params = private.get("_hidden_params") if private is not None else None
                if type(hidden_params) is not dict:
                    continue
            else:
                hidden_params = _field_of(chunk, "_hidden_params")
                if not isinstance(hidden_params, Mapping):
                    continue
            model = hidden_params.get("provider_response_model")
            if isinstance(model, str) and model:
                models.append(model)
        return next(
            (model for model in models if model != first_chunk_model),
            models[0] if models else None,
        )

    @staticmethod
    def _get_upstream_provider(chunks: Sequence[object]) -> str | None:
        for chunk in chunks:
            hidden_params = _hidden_params_of(chunk)
            if hidden_params is None:
                continue
            provider = hidden_params.get("upstream_provider")
            if isinstance(provider, str) and provider:
                return provider
        return None

    @staticmethod
    def apply_provider_assembled_streaming_metadata(
        response: ModelResponse,
        chunks: list[object],
        logging_obj: "Logging | None" = None,
    ) -> None:
        if not chunks:
            return

        model: Final[str | None] = getattr(response, "model", None)
        if not model:
            return

        custom_llm_provider = None
        if logging_obj is not None:
            custom_llm_provider = logging_obj.model_call_details.get("custom_llm_provider")

        try:
            from litellm.litellm_core_utils.get_llm_provider_logic import (
                get_llm_provider,
            )
            from litellm.types.utils import LlmProviders
            from litellm.utils import ProviderConfigManager

            if custom_llm_provider:
                provider = LlmProviders(custom_llm_provider)
            else:
                _, provider_str, _, _ = get_llm_provider(model)
                provider = LlmProviders(provider_str)

            provider_config: Final = ProviderConfigManager.get_provider_chat_config(
                model=model,
                provider=provider,
            )
            if provider_config is not None:
                provider_config.apply_assembled_streaming_response_metadata(
                    response=response,
                    chunks=chunks,
                )
        except Exception as e:
            verbose_logger.debug(
                "apply_provider_assembled_streaming_metadata failed for model=%s: %s",
                model,
                e,
            )

    @staticmethod
    def _get_chunk_id(chunks: Sequence["_BaseChunk"]) -> str:
        """
        Chunks:
        [{"id": ""}, {"id": "1"}, {"id": "1"}]
        """
        for chunk in chunks:
            if chunk_id := _field_of(chunk, "id"):
                return chunk_id  # pyright: ignore[reportReturnType]  # chunk ids are strings at runtime
        return ""

    @staticmethod
    def _get_role_from_chunks(chunks: Sequence["_BaseChunk"]) -> str:
        for chunk in chunks:
            if type(chunk) is ModelResponseStream:
                choices = chunk.__dict__.get("choices")
            else:
                choices = _field_of(chunk, "choices")
            if choices:
                return ChunkProcessor._role_of_choice(choices[0])  # pyright: ignore[reportIndexIssue]  # checked truthy
        return ChunkProcessor._role_of_choice(None)

    @staticmethod
    def _role_of_choice(choice: object) -> str:
        if type(choice) is StreamingChoices:
            extra = choice.__pydantic_extra__
            delta = extra.get("delta") if extra is not None else None
            if type(delta) is Delta:
                delta_extra = delta.__pydantic_extra__
                role = delta_extra.get("role") if delta_extra is not None else delta.__dict__.get("role")
                if isinstance(role, str) and role:
                    return role
            elif isinstance(delta, Delta):
                role = _field_of(delta, "role")
                if isinstance(role, str) and role:
                    return role
            return "assistant"
        if isinstance(choice, dict):
            delta = cast(Mapping[str, object], choice).get("delta")
            if isinstance(delta, Mapping):
                role = cast(Mapping[str, object], delta).get("role")
                if isinstance(role, str) and role:
                    return role
            return "assistant"
        match choice:
            case StreamingChoices(delta=Delta(role=str() as role)) | {"delta": {"role": str() as role}} if role:
                return role
            case _:
                return "assistant"

    @staticmethod
    def _finish_reason_of_chunks(chunks: Sequence["_BaseChunk"], unreported: str = "stop") -> object:
        finish_reason = unreported
        for chunk in reversed(chunks):
            if type(chunk) is ModelResponseStream:
                choices = chunk.__dict__.get("choices", _MISSING)
            else:
                choices = _field_or_missing(chunk, "choices")
            if choices is _MISSING or len(cast(Sequence[object], choices)) == 0:
                continue
            choice = cast(Sequence[object], choices)[0]
            chunk_finish_reason: object = None
            if type(choice) is StreamingChoices:
                extra = choice.__pydantic_extra__
                chunk_finish_reason = extra.get("finish_reason") if extra is not None else None
            elif type(choice) is Choices:
                chunk_finish_reason = choice.__dict__.get("finish_reason")
            elif isinstance(choice, dict):
                if "finish_reason" in choice:
                    chunk_finish_reason = _CHOICE_FIELD_VALUE.validate_python(
                        cast(Mapping[str, object], choice)["finish_reason"]
                    )
            elif hasattr(choice, "finish_reason"):
                chunk_finish_reason = choice.finish_reason
            elif "finish_reason" in choice:  # pyright: ignore[reportOperatorIssue]  # legacy mapping-like choice
                chunk_finish_reason = _CHOICE_FIELD_VALUE.validate_python(
                    choice["finish_reason"]  # pyright: ignore[reportIndexIssue]  # legacy mapping-like choice
                )
            if chunk_finish_reason is not None:
                return chunk_finish_reason
        return finish_reason

    @staticmethod
    def build_base_choice(index: int, chunks: Sequence["_BaseChunk"]) -> Choices:
        choices: Final = tuple(chain.from_iterable(chunk.get("choices") or () for chunk in chunks))
        provider_specific_fields: Final = _last_provider_specific_fields(choices)
        return Choices(
            index=index,
            finish_reason=ChunkProcessor._finish_reason_of_chunks(
                chunks, unreported="tool_calls" if _carries_tool_calls(chunks) else "stop"
            ),
            message={"role": ChunkProcessor._get_role_from_chunks(chunks), "content": ""},
            provider_specific_fields=dict(provider_specific_fields) if provider_specific_fields is not None else None,
            **_streamed_vllm_choice_fields(choices),
        )

    @staticmethod
    def _get_model_from_chunks(chunks: Sequence["_BaseChunk"], first_chunk_model: str) -> str:
        """
        Get the actual model from chunks, preferring a model that differs from the first chunk.

        For Azure Model Router, the first chunk may have the request model (e.g., 'azure-model-router')
        while subsequent chunks have the actual model (e.g., 'gpt-4.1-nano-2025-04-14').
        This method finds the actual model for accurate cost calculation.
        """
        # Look for a model in chunks that differs from the first chunk's model
        for chunk in chunks:
            chunk_model = _field_of(chunk, "model")
            if chunk_model and chunk_model != first_chunk_model:
                return chunk_model  # pyright: ignore[reportReturnType]  # chunk models are strings at runtime
        # Fall back to first chunk's model if no different model found
        return first_chunk_model

    @staticmethod
    def _get_service_tier_from_chunks(chunks: Sequence["_BaseChunk"]) -> str | None:
        for chunk in reversed(chunks):
            if type(chunk) is ModelResponseStream:
                extra = chunk.__pydantic_extra__
                tier = extra.get("service_tier") if extra is not None else None
            else:
                tier = _field_of(chunk, "service_tier")
            if isinstance(tier, str) and tier:
                return tier
        return None

    def build_base_response(
        self,
        chunks: Sequence["_BaseChunk"],
        choice_streams: Sequence[tuple[int, Sequence["_BaseChunk"]]],
    ) -> ModelResponse:
        chunk = self.first_chunk
        id: Final = ChunkProcessor._get_chunk_id(chunks)
        object: Final = chunk["object"]
        created: Final = chunk["created"]
        first_chunk_model: Final = chunk["model"]
        metadata: Final = _exact_stream_metadata(chunks)
        if metadata is not None:
            (
                role,
                finish_reason,
                first_choices,
                model,
                service_tier,
                prompt_fields,
                metrics_map,
                provider_response_model,
                upstream_provider,
            ) = metadata
        else:
            # Get the actual model - for Azure Model Router, this finds the real model from later chunks
            model = ChunkProcessor._get_model_from_chunks(chunks, first_chunk_model)
            service_tier = ChunkProcessor._get_service_tier_from_chunks(chunks)
            role = ChunkProcessor._get_role_from_chunks(chunks)
            finish_reason = ChunkProcessor._finish_reason_of_chunks(chunks)
            first_choices = _first_choices(chunks)
            prompt_fields = streamed_prompt_fields(chunks)
            metrics_map = streamed_metrics(chunks)
            provider_response_model = self._get_provider_response_model(chunks, first_chunk_model)
            upstream_provider = self._get_upstream_provider(chunks)
        system_fingerprint: Final = _field_of(chunk, "system_fingerprint")
        single_choice_fields: Final = _last_provider_specific_fields(first_choices)

        # Initialize the response dictionary
        response_kwargs: dict[str, object] = {
            "id": id,
            "object": object,
            "created": created,
            "model": model,
            "system_fingerprint": system_fingerprint,
        }
        if system_fingerprint == "fp_ollama":
            response_kwargs["provider_specific_fields"] = _field_of(chunks[0], "provider_specific_fields")
        if service_tier is not None:
            response_kwargs["service_tier"] = service_tier
        if prompt_fields:
            response_kwargs.update(prompt_fields)
        if metrics_map:
            response_kwargs.update(metrics_map)
        response_kwargs["choices"] = (
            [ChunkProcessor.build_base_choice(index, choice_chunks) for index, choice_chunks in choice_streams]
            if len(choice_streams) > 1
            else [
                {
                    "index": 0,
                    "message": {"role": role, "content": ""},
                    "finish_reason": finish_reason,
                    "provider_specific_fields": (
                        dict(single_choice_fields) if single_choice_fields is not None else None
                    ),
                    **_streamed_vllm_choice_fields(first_choices),
                }
            ]
        )
        response_kwargs["usage"] = {
            "prompt_tokens": 0,  # Modify as needed
            "completion_tokens": 0,  # Modify as needed
            "total_tokens": 0,  # Modify as needed
        }
        response = ModelResponse(**response_kwargs)

        response = self.update_model_response_with_hidden_params(model_response=response, chunk=chunk)
        provider_hidden_params: Final[Mapping[str, str]] = MappingProxyType(
            {
                key: value
                for key, value in (
                    ("provider_response_model", provider_response_model),
                    ("upstream_provider", upstream_provider),
                )
                if value is not None
            }
        )
        if provider_hidden_params:
            response_hidden_params: Final[Mapping[str, builtins.object]] = get_hidden_params(response) or {}
            set_hidden_params(
                response,
                dict(response_hidden_params, **provider_hidden_params),
            )
        return response

    @staticmethod
    def _iter_tool_call_fragments(
        tool_call_chunks: Sequence["_ToolCallChunk"],
    ) -> Iterator[tuple[_ToolCallKey, str, str]]:
        for chunk in tool_call_chunks:
            for choice in chunk["choices"]:
                delta = choice.get("delta")
                if not delta:
                    continue
                choice_index = choice.get("index", 0)
                for tool_call in delta.get("tool_calls") or ():
                    if not tool_call:
                        continue
                    if isinstance(tool_call, dict):
                        key = (choice_index, tool_call.get("index", 0))
                        function = tool_call.get("function")
                        if isinstance(function, dict):
                            if fragment_arguments := function.get("arguments"):
                                yield key, "arguments", fragment_arguments
                        elif function_arguments := getattr(function, "arguments", None):
                            yield key, "arguments", function_arguments
                        custom = tool_call.get("custom")
                        if isinstance(custom, dict) and (custom_input := custom.get("input")):
                            yield key, "custom_input", custom_input
                    else:
                        key = (choice_index, getattr(tool_call, "index", 0))
                        function = getattr(tool_call, "function", None)
                        if object_arguments := getattr(function, "arguments", None):
                            yield key, "arguments", object_arguments
                        custom = getattr(tool_call, "custom", None)
                        if object_custom_input := getattr(custom, "input", None):
                            yield key, "custom_input", object_custom_input

    @staticmethod
    def _join_fragments_by_key_and_field(
        fragment_records: Iterator[tuple[_ToolCallKey, str, str]],
    ) -> Mapping[tuple[_ToolCallKey, str], str]:
        def group_key(record: tuple[_ToolCallKey, str, str]) -> tuple[_ToolCallKey, str]:
            return record[0], record[1]

        return MappingProxyType(
            {
                key: "".join(fragment for _, _, fragment in group)
                for key, group in groupby(sorted(fragment_records, key=group_key), key=group_key)
            }
        )

    def get_combined_tool_content(
        self, tool_call_chunks: Sequence["_ToolCallChunk"]
    ) -> list[ChatCompletionMessageToolCall | ChatCompletionMessageCustomToolCall]:
        tool_calls_list: list[ChatCompletionMessageToolCall | ChatCompletionMessageCustomToolCall] = []
        tool_call_map: Final[dict[_ToolCallKey, _ToolCallAccumulator]] = {}

        for chunk in tool_call_chunks:
            choices = chunk["choices"]
            for choice in choices:
                delta = choice.get("delta", {})
                tool_calls = delta.get("tool_calls") or ()
                choice_index = choice.get("index", 0)

                for tool_call in tool_calls:
                    # Handle both dict and object formats
                    if not tool_call:
                        continue

                    # Check if tool_call has function (either as attribute or dict key)
                    has_function = False
                    has_custom = False
                    if isinstance(tool_call, dict):
                        has_function = "function" in tool_call and tool_call["function"] is not None
                        has_custom = "custom" in tool_call and tool_call["custom"] is not None
                    else:
                        has_function = getattr(tool_call, "function", None) is not None
                        has_custom = getattr(tool_call, "custom", None) is not None

                    if not has_function and not has_custom:
                        continue

                    # Get index (handle both dict and object)
                    if isinstance(tool_call, dict):
                        index = (choice_index, tool_call.get("index", 0))
                    else:
                        index = (choice_index, getattr(tool_call, "index", 0))

                    if index not in tool_call_map:
                        tool_call_map[index] = _ToolCallAccumulator()

                    # Extract id, type, and function data (handle both dict and object)
                    if isinstance(tool_call, dict):
                        if fragment_id := tool_call.get("id"):
                            tool_call_map[index] = replace(tool_call_map[index], id=fragment_id)
                        if fragment_type := tool_call.get("type"):
                            tool_call_map[index] = replace(tool_call_map[index], type=fragment_type)

                        function = tool_call.get("function", {})
                        if isinstance(function, dict):
                            if fragment_name := function.get("name"):
                                tool_call_map[index] = replace(tool_call_map[index], name=fragment_name)
                        else:
                            # function is an object
                            if function_name := getattr(function, "name", None):
                                tool_call_map[index] = replace(tool_call_map[index], name=function_name)

                        custom = tool_call.get("custom")
                        if isinstance(custom, dict):
                            if custom_name := custom.get("name"):
                                tool_call_map[index] = replace(tool_call_map[index], custom_name=custom_name)
                    else:
                        # tool_call is an object
                        if hasattr(tool_call, "id") and tool_call.id:
                            tool_call_map[index] = replace(tool_call_map[index], id=tool_call.id)
                        if hasattr(tool_call, "type") and tool_call.type:
                            tool_call_map[index] = replace(tool_call_map[index], type=tool_call.type)
                        if object_function_name := getattr(getattr(tool_call, "function", None), "name", None):
                            tool_call_map[index] = replace(tool_call_map[index], name=object_function_name)

                        object_custom: ChatCompletionDeltaCustomToolCallPayload | None = getattr(
                            tool_call, "custom", None
                        )
                        if object_custom is not None:
                            if getattr(object_custom, "name", None):
                                tool_call_map[index] = replace(tool_call_map[index], custom_name=object_custom.name)

                    # Preserve provider_specific_fields from streaming chunks
                    provider_fields: object = None
                    if isinstance(tool_call, dict):
                        provider_fields = tool_call.get("provider_specific_fields")
                        if not provider_fields and isinstance(fragment_function := tool_call.get("function"), dict):
                            provider_fields = fragment_function.get("provider_specific_fields")
                    else:
                        object_provider_fields: object = getattr(tool_call, "provider_specific_fields", None)
                        if object_provider_fields:
                            provider_fields = object_provider_fields
                        else:
                            function_provider_fields: object = getattr(
                                getattr(tool_call, "function", None),
                                "provider_specific_fields",
                                None,
                            )
                            if function_provider_fields:
                                provider_fields = function_provider_fields

                    if provider_fields:
                        # Merge provider_specific_fields if multiple chunks have them
                        tool_call_map[index] = replace(
                            tool_call_map[index],
                            provider_specific_fields=(
                                {**(tool_call_map[index].provider_specific_fields or {}), **provider_fields}
                                if isinstance(provider_fields, dict)
                                else dict(tool_call_map[index].provider_specific_fields or {})
                            ),
                        )

        joined_fragments: Final = self._join_fragments_by_key_and_field(
            self._iter_tool_call_fragments(tool_call_chunks)
        )

        # Convert the map to a list of tool calls
        for index in sorted(tool_call_map.keys()):
            tool_call_data = tool_call_map[index]
            if tool_call_data.id and tool_call_data.custom_name:
                tool_calls_list.append(
                    ChatCompletionMessageCustomToolCall(
                        id=tool_call_data.id,
                        custom=ChatCompletionCustomToolCallPayload(
                            name=tool_call_data.custom_name,
                            input=joined_fragments.get((index, "custom_input"), ""),
                        ),
                    )
                )
            elif tool_call_data.id and tool_call_data.name:
                combined_arguments = joined_fragments.get((index, "arguments"), "") or "{}"

                # Build function - provider_specific_fields should be on tool_call level, not function level
                function = Function(
                    arguments=combined_arguments,
                    name=tool_call_data.name,
                )

                # Prepare params for ChatCompletionMessageToolCall
                # Add provider_specific_fields if present (for thought signatures in Gemini 3)
                tool_call = ChatCompletionMessageToolCall(
                    id=tool_call_data.id,
                    function=function,
                    type=tool_call_data.type or "function",
                    **(
                        {"provider_specific_fields": dict(tool_call_data.provider_specific_fields)}
                        if tool_call_data.provider_specific_fields
                        else {}
                    ),
                )
                tool_calls_list.append(tool_call)

        return tool_calls_list

    def get_combined_function_call_content(self, function_call_chunks: Sequence["_FunctionCallChunk"]) -> FunctionCall:
        argument_list: Final = []
        delta = function_call_chunks[0]["choices"][0]["delta"]
        function_call = delta.get("function_call", "")
        function_call_name: Final = function_call.name

        for chunk in function_call_chunks:
            choices = chunk["choices"]
            for choice in choices:
                delta = choice.get("delta", {})
                function_call = delta.get("function_call", "")

                # Check if a function call is present
                if function_call:
                    # Now, function_call is expected to be a dictionary
                    arguments = function_call.arguments
                    argument_list.append(arguments)

        combined_arguments: Final = "".join(argument_list)

        return FunctionCall(
            name=function_call_name,
            arguments=combined_arguments,
        )

    def get_combined_content(
        self, chunks: Sequence["_ContentChunk"], delta_key: str = "content"
    ) -> ChatCompletionAssistantContentValue:
        content_list: Final[list[str]] = []
        for chunk in chunks:
            choices = chunk["choices"]
            for choice in choices:
                delta = choice.get("delta", {})
                content = delta.get(delta_key, "")
                if content is None:
                    continue  # openai v1.0.0 sets content = None for chunks
                content_list.append(content)

        # Combine the "content" strings into a single string || combine the 'function' strings into a single string
        combined_content: Final = "".join(content_list)

        # Update the "content" field within the response dictionary
        return combined_content

    def get_combined_thinking_content(
        self, chunks: Sequence["_ThinkingChunk"]
    ) -> list[Union["ChatCompletionThinkingBlock", "ChatCompletionRedactedThinkingBlock"]] | None:
        from litellm.types.llms.openai import (
            ChatCompletionRedactedThinkingBlock,
            ChatCompletionThinkingBlock,
        )

        thinking_blocks: Final[list[ChatCompletionThinkingBlock | ChatCompletionRedactedThinkingBlock]] = []
        current_thinking_text_parts: list[str] = []
        current_signature: str | None = None

        def _flush_thinking_block() -> None:
            nonlocal current_thinking_text_parts, current_signature
            if current_signature:
                thinking_blocks.append(
                    ChatCompletionThinkingBlock(
                        type="thinking",
                        thinking="".join(current_thinking_text_parts),
                        signature=current_signature,
                    )
                )
            current_thinking_text_parts = []
            current_signature = None

        for chunk in chunks:
            choices = chunk["choices"]
            for choice in choices:
                delta = choice.get("delta", {})
                thinking = delta.get("thinking_blocks", None)
                if thinking and isinstance(thinking, list):
                    for thinking_block in thinking:
                        thinking_type = thinking_block.get("type", None)
                        if thinking_type and thinking_type == "redacted_thinking":
                            _flush_thinking_block()
                            redacted_data = thinking_block.get("data", None)
                            if redacted_data:
                                thinking_blocks.append(
                                    ChatCompletionRedactedThinkingBlock(
                                        type="redacted_thinking",
                                        data=redacted_data,
                                    )
                                )
                        else:
                            thinking_text = thinking_block.get("thinking", None)
                            if thinking_text:
                                current_thinking_text_parts.append(thinking_text)
                            signature = thinking_block.get("signature", None)
                            if signature:
                                current_signature = signature
                                _flush_thinking_block()

        _flush_thinking_block()

        if len(thinking_blocks) > 0:
            return list(_with_text_offsets(thinking_blocks, chunks))
        return None

    def get_combined_reasoning_content(self, chunks: Sequence["_ContentChunk"]) -> ChatCompletionAssistantContentValue:
        return self.get_combined_content(chunks, delta_key="reasoning_content")

    def get_combined_audio_content(self, chunks: Sequence["_AudioChunk"]) -> ChatCompletionAudioResponse:
        base64_data_list: Final[list[str]] = []
        transcript_list: Final[list[str]] = []
        expires_at: int | None = None
        id: str | None = None

        for chunk in chunks:
            choices = chunk["choices"]
            for choice in choices:
                delta: _AudioDelta = choice.get("delta") or {}
                audio: ChatCompletionAudioDelta | None = delta.get("audio")
                if audio is not None:
                    for k, v in audio.items():
                        if k == "data" and v is not None and isinstance(v, str):
                            base64_data_list.append(v)
                        elif k == "transcript" and v is not None and isinstance(v, str):
                            transcript_list.append(v)
                        elif k == "expires_at" and v is not None and isinstance(v, int):
                            expires_at = v
                        elif k == "id" and v is not None and isinstance(v, str):
                            id = v

        concatenated_audio: Final = concatenate_base64_list(base64_data_list)
        return ChatCompletionAudioResponse(
            data=concatenated_audio,
            expires_at=expires_at or int(time.time() + 3600),
            transcript="".join(transcript_list),
            id=id,
        )

    def _usage_chunk_calculation_helper(self, usage_chunk: Usage) -> "_UsageSummary":
        prompt_tokens = 0
        completion_tokens = 0
        ## anthropic prompt caching information ##
        cache_creation_input_tokens: int | None = None
        cache_read_input_tokens: int | None = None
        completion_tokens_details: CompletionTokensDetails | None = None
        prompt_tokens_details: PromptTokensDetailsWrapper | None = None
        cost: float | None = None

        if "prompt_tokens" in usage_chunk:
            prompt_tokens = usage_chunk.prompt_tokens or 0
        if "completion_tokens" in usage_chunk:
            completion_tokens = usage_chunk.completion_tokens or 0
        cache_token_fields: Final = require_attributes(usage_chunk, _CacheTokenFields, "get")
        if "cache_creation_input_tokens" in usage_chunk:
            cache_creation_input_tokens = cache_token_fields.get("cache_creation_input_tokens")
        if "cache_read_input_tokens" in usage_chunk:
            cache_read_input_tokens = cache_token_fields.get("cache_read_input_tokens")
        if "cost" in usage_chunk:
            cost = usage_chunk.cost
        if hasattr(usage_chunk, "completion_tokens_details"):
            if isinstance(usage_chunk.completion_tokens_details, dict):
                completion_tokens_details = CompletionTokensDetails(**usage_chunk.completion_tokens_details)
            elif isinstance(usage_chunk.completion_tokens_details, CompletionTokensDetails):
                completion_tokens_details = usage_chunk.completion_tokens_details
        if hasattr(usage_chunk, "prompt_tokens_details"):
            if isinstance(usage_chunk.prompt_tokens_details, dict):
                prompt_tokens_details = PromptTokensDetailsWrapper(**usage_chunk.prompt_tokens_details)
            elif isinstance(usage_chunk.prompt_tokens_details, PromptTokensDetailsWrapper):
                prompt_tokens_details = usage_chunk.prompt_tokens_details

        return {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "cache_creation_input_tokens": cache_creation_input_tokens,
            "cache_read_input_tokens": cache_read_input_tokens,
            "completion_tokens_details": completion_tokens_details,
            "prompt_tokens_details": prompt_tokens_details,
            "cost": cost,
        }

    def count_reasoning_tokens(self, response: ModelResponse) -> int | None:
        reasoning_tokens: int | None = None
        for choice in response.choices:
            if (
                hasattr(cast(Choices, choice).message, "reasoning_content")
                and cast(Choices, choice).message.reasoning_content
            ):
                if reasoning_tokens is None:
                    reasoning_tokens = 0
                reasoning_tokens += token_counter(
                    text=cast(Choices, choice).message.reasoning_content,
                    count_response_tokens=True,
                )

        return reasoning_tokens

    @staticmethod
    def extract_usage_chunk(
        chunk: "_UsageBearingChunk | ModelResponse | ModelResponseStream | TextCompletionResponse",
    ) -> Usage | None:
        if type(chunk) is ModelResponseStream:
            extra = chunk.__pydantic_extra__
            usage_chunk: object = extra.get("usage") if extra is not None else None
            if usage_chunk is None or isinstance(usage_chunk, UnreportedUsage):
                private = chunk.__pydantic_private__
                hidden = private.get("_hidden_params") if private is not None else None
                if type(hidden) is dict:
                    usage_chunk = hidden.get("usage")
                else:
                    hidden_map = _hidden_params_of(chunk)
                    usage_chunk = hidden_map.get("usage") if hidden_map is not None else None
                if isinstance(usage_chunk, UnreportedUsage):
                    return None
            if usage_chunk is None or isinstance(usage_chunk, Usage):
                return usage_chunk
        else:
            usage_chunk = _reported_usage_from_chunk(chunk)

        if isinstance(usage_chunk, dict):
            return Usage(**_usage_fields(usage_chunk))
        if usage_chunk is None or isinstance(usage_chunk, Usage):
            return usage_chunk
        return Usage(**_usage_fields(require_attributes(usage_chunk, _SupportsModelDump, "model_dump").model_dump()))

    def _calculate_usage_per_chunk(
        self,
        chunks: Sequence["_UsageBearingChunk | ModelResponse"],
    ) -> "UsagePerChunk":
        from litellm.types.litellm_core_utils.streaming_chunk_builder_utils import (
            UsagePerChunk,
        )

        # None means no usage chunk reported the count, which is the only case
        # calculate_usage() estimates with the tokenizer. An explicit provider 0
        # is a reported count and stays 0; a reported count is never replaced by
        # a later chunk's 0 (Ollama sends 0/0 on every chunk before the done one).
        prompt_tokens: int | None = None
        completion_tokens: int | None = None
        # Anthropic's `message_start` SSE event carries usage.output_tokens=1 as a
        # cursor/placeholder; the real value only arrives in `message_delta`.
        # If a stream is cancelled before `message_delta` lands, the accumulator
        # below leaves completion_tokens stuck at 1, a reported count that
        # calculate_usage() would keep. Count the completion-bearing
        # usage events so `_reset_anthropic_cursor_completion_tokens` can tell a
        # legitimate single-token reply (Anthropic emits 1 in BOTH message_start
        # AND message_delta, so >=2 events is positive evidence message_delta
        # arrived) from a stale lone cursor.
        completion_usage_updates = 0
        ## anthropic prompt caching information ##
        cache_creation_input_tokens: int | None = None
        cache_read_input_tokens: int | None = None

        server_tool_use: ServerToolUse | None = None
        web_search_requests: int | None = None
        google_maps_grounding_requests: int | None = None
        completion_tokens_details: CompletionTokensDetails | None = None
        prompt_tokens_details: PromptTokensDetailsWrapper | None = None
        # Anthropic emits the cache-creation TTL breakdown (5m/1h split) only on
        # the `message_start` event; the later `message_delta` carries the flat
        # cache-creation count but drops the nested breakdown. prompt_tokens_details
        # is last-wins, so without preserving this separately the 1h breakdown is
        # lost and 1h cache writes get billed at the 5m rate.
        cache_creation_token_details: CacheCreationTokenDetails | None = None
        cost: float | None = None

        usage_list: list[Usage] = []
        append_usage: Final = usage_list.append
        for chunk in chunks:
            if type(chunk) is ModelResponseStream:
                extra = chunk.__pydantic_extra__
                if extra is None or extra.get("usage") is None:
                    private = chunk.__pydantic_private__
                    hidden = private.get("_hidden_params") if private is not None else None
                    if hidden is None:
                        continue
                    if type(hidden) is dict:
                        if hidden.get("usage") is None:
                            continue
                    else:
                        hidden_map = _hidden_params_of(chunk)
                        if hidden_map is None or hidden_map.get("usage") is None:
                            continue
            parsed = self.extract_usage_chunk(chunk)
            if parsed is not None:
                append_usage(parsed)
        usage_chunks: Final = tuple(usage_list)
        for usage_chunk in usage_chunks:
            if usage_chunk is not None:
                usage_chunk_dict = self._usage_chunk_calculation_helper(usage_chunk)
                if usage_chunk_dict["prompt_tokens"] is not None and (
                    usage_chunk_dict["prompt_tokens"] > 0 or prompt_tokens is None
                ):
                    prompt_tokens = usage_chunk_dict["prompt_tokens"]
                if usage_chunk_dict["completion_tokens"] is not None and (
                    usage_chunk_dict["completion_tokens"] > 0 or completion_tokens is None
                ):
                    completion_tokens = usage_chunk_dict["completion_tokens"]
                if usage_chunk_dict["completion_tokens"] is not None and usage_chunk_dict["completion_tokens"] > 0:
                    completion_usage_updates += 1
                if usage_chunk_dict["cache_creation_input_tokens"] is not None and (
                    _reports_prompt_side_usage(usage_chunk_dict) or cache_creation_input_tokens is None
                ):
                    cache_creation_input_tokens = usage_chunk_dict["cache_creation_input_tokens"]
                if usage_chunk_dict["cache_read_input_tokens"] is not None and (
                    _reports_prompt_side_usage(usage_chunk_dict) or cache_read_input_tokens is None
                ):
                    cache_read_input_tokens = usage_chunk_dict["cache_read_input_tokens"]
                if usage_chunk_dict["completion_tokens_details"] is not None:
                    completion_tokens_details = usage_chunk_dict["completion_tokens_details"]
                if hasattr(usage_chunk, "server_tool_use") and usage_chunk.server_tool_use is not None:
                    # Coerce dict to ServerToolUse so downstream cost-calc code
                    # (which accesses .web_search_requests as an attribute)
                    # doesn't raise AttributeError. Some providers / streaming
                    # paths leave server_tool_use as a plain dict on the chunk.
                    if isinstance(usage_chunk.server_tool_use, dict):
                        server_tool_use = ServerToolUse(**usage_chunk.server_tool_use)
                    elif isinstance(usage_chunk.server_tool_use, ServerToolUse):
                        server_tool_use = usage_chunk.server_tool_use
                    else:
                        server_tool_use = ServerToolUse.model_validate(usage_chunk.server_tool_use)
                if usage_chunk_dict["prompt_tokens_details"] is not None:
                    chunk_web_search_requests: int | None = getattr(
                        usage_chunk_dict["prompt_tokens_details"],
                        "web_search_requests",
                        None,
                    )
                    if chunk_web_search_requests is not None:
                        web_search_requests = chunk_web_search_requests
                    chunk_google_maps_grounding_requests: int | None = getattr(
                        usage_chunk_dict["prompt_tokens_details"],
                        "google_maps_grounding_requests",
                        None,
                    )
                    if chunk_google_maps_grounding_requests is not None:
                        google_maps_grounding_requests = chunk_google_maps_grounding_requests

                prompt_tokens_details = usage_chunk_dict["prompt_tokens_details"] or prompt_tokens_details

                cache_creation_token_details = capture_cache_creation_token_details(
                    prompt_tokens_details, cache_creation_token_details
                )

                if Usage.dropped_non_finite_cost(usage_chunk):
                    cost = None
                elif usage_chunk_dict["cost"] is not None:
                    cost = usage_chunk_dict["cost"]

        prompt_tokens_details = attach_cache_creation_token_details(prompt_tokens_details, cache_creation_token_details)

        recovered_completion_tokens: Final = self._reset_anthropic_cursor_completion_tokens(
            chunks=chunks,
            completion_tokens=completion_tokens,
            completion_usage_updates=completion_usage_updates,
        )
        cursor_was_reset: Final = recovered_completion_tokens != completion_tokens

        return UsagePerChunk(
            prompt_tokens=prompt_tokens,
            completion_tokens=recovered_completion_tokens,
            cache_creation_input_tokens=cache_creation_input_tokens,
            cache_read_input_tokens=cache_read_input_tokens,
            server_tool_use=server_tool_use,
            web_search_requests=web_search_requests,
            google_maps_grounding_requests=google_maps_grounding_requests,
            completion_tokens_details=None if cursor_was_reset else completion_tokens_details,
            prompt_tokens_details=prompt_tokens_details,
            cost=cost,
            inference_geo=self._last_provider_pricing_field(usage_chunks, "inference_geo"),
            speed=self._last_provider_pricing_field(usage_chunks, "speed"),
            iterations=next(
                (
                    attempts
                    for usage_chunk in reversed(usage_chunks)
                    if (attempts := _iterations_of(usage_chunk)) is not None
                ),
                None,
            ),
        )

    @staticmethod
    def _last_provider_pricing_field(usage_chunks: Sequence[Usage | None], field: str) -> str | None:
        """
        Last value of a provider-specific usage field that changes pricing but is not a
        declared ``Usage`` field, e.g. Anthropic's ``speed`` (fast mode multiplies
        non-cache token cost) and ``inference_geo``.
        """
        for usage_chunk in reversed(usage_chunks):
            if usage_chunk is None:
                continue
            value = _field_of(usage_chunk, field) if isinstance(usage_chunk, BaseModel) else getattr(usage_chunk, field, None)
            if isinstance(value, str):
                return value
        return None

    @staticmethod
    def _finish_reason_of_choice(choice: object) -> str | None:
        choice_type: Final = type(choice)
        if choice_type is StreamingChoices:
            extra = choice.__pydantic_extra__  # pyright: ignore[reportAttributeAccessIssue]  # narrowed by type
            return cast(str | None, extra.get("finish_reason") if extra is not None else None)
        if choice_type is Choices:
            return cast(str | None, choice.__dict__.get("finish_reason"))  # pyright: ignore[reportAttributeAccessIssue]
        if isinstance(choice, dict):
            reason = cast(Mapping[str, object], choice).get("finish_reason")
            return reason if isinstance(reason, str) else None
        match choice:
            case StreamingChoices(finish_reason=reason) | Choices(finish_reason=reason):
                return reason
            case {"finish_reason": str() as reason}:
                return reason
            case _:
                return None

    @staticmethod
    def _chunk_choices(chunk: "_UsageBearingChunk | ModelResponse | ModelResponseStream") -> Sequence[object]:
        if type(chunk) is ModelResponseStream:
            return cast(Sequence[object], chunk.__dict__.get("choices", ()))
        if isinstance(chunk, dict):
            return cast(list[object], cast(Mapping[str, object], chunk).get("choices", ()))
        choices = _field_or_missing(chunk, "choices")
        if choices is _MISSING:
            return ()
        return cast(Sequence[object], choices)

    @staticmethod
    def choice_indices_with_observed_finish_reason(chunks: Iterable[object]) -> frozenset[int]:
        choices: Final = tuple(chain.from_iterable(object_items(_field_of(chunk, "choices")) for chunk in chunks))
        finished: Final = frozenset(
            _stream_choice_index(choice)
            for choice in choices
            if ChunkProcessor._finish_reason_of_choice(choice) is not None
        )
        if len(frozenset(map(_stream_choice_index, choices))) > 1:
            return finished
        return frozenset({0}) if finished else frozenset()

    @staticmethod
    def _saw_finish_reason(chunks: Sequence["_UsageBearingChunk | ModelResponse"]) -> bool:
        for chunk in reversed(chunks):
            for choice in ChunkProcessor._chunk_choices(chunk):
                if ChunkProcessor._finish_reason_of_choice(choice) is not None:
                    return True
        return False

    @staticmethod
    def _reset_anthropic_cursor_completion_tokens(
        chunks: Sequence["_UsageBearingChunk | ModelResponse"],
        completion_tokens: int | None,
        completion_usage_updates: int,
    ) -> int | None:
        """Reset a stale Anthropic ``message_start`` cursor placeholder to unreported.

        See the ``completion_usage_updates`` comment in
        ``_calculate_usage_per_chunk``. The accumulated value is NOT a stale
        cursor when we saw >= 2 completion-bearing usage events or any chunk
        carried a ``finish_reason`` (positive evidence ``message_delta``
        arrived). Otherwise the only completion update we ever saw was the
        Anthropic ``message_start`` cursor, a small placeholder whose magnitude
        varies per request (1 and 8 both observed live), so reset to None and let
        ``calculate_usage()``'s ``token_counter(...)`` fallback estimate from
        the actually-received text and reasoning instead. Gated on streams
        parsed from Anthropic's message_start SSE shape (``anthropic``, or a
        chunk Anthropic's parser marked as its message_start on any provider
        that reuses it) so the heuristic does not silently affect other
        providers that legitimately report usage from a single event.
        """
        if completion_tokens is None:
            return None
        saw_non_cursor_completion: Final = completion_usage_updates >= 2 or ChunkProcessor._saw_finish_reason(chunks)
        if saw_non_cursor_completion:
            return completion_tokens

        if any(ChunkProcessor._streamed_anthropic_message_start(chunk) for chunk in chunks):
            return None
        return completion_tokens

    @staticmethod
    def _streamed_anthropic_message_start(chunk: "_UsageBearingChunk | ModelResponse") -> bool:
        hidden_params: Final = _hidden_params_of(chunk)
        if hidden_params is None or not all(isinstance(key, str) for key in hidden_params):
            return False
        return (
            hidden_params.get("custom_llm_provider") == "anthropic"
            or hidden_params.get("anthropic_message_start") is True
        )

    def calculate_usage(
        self,
        chunks: Sequence["_UsageBearingChunk | ModelResponse"],
        model: str,
        completion_output: str,
        messages: Sequence[object] | None = None,
        reasoning_tokens: int | None = None,
        count_prompt_tokens: Callable[[], int] | None = None,
    ) -> Usage:
        """
        Calculate usage for the given chunks.
        """
        returned_usage = Usage()
        # # Update usage information if needed

        calculated_usage_per_chunk: Final = self._calculate_usage_per_chunk(chunks=chunks)
        prompt_tokens: Final = calculated_usage_per_chunk["prompt_tokens"]
        completion_tokens: Final = calculated_usage_per_chunk["completion_tokens"]
        ## anthropic prompt caching information ##
        cache_creation_input_tokens: Final[int | None] = calculated_usage_per_chunk["cache_creation_input_tokens"]
        cache_read_input_tokens: Final[int | None] = calculated_usage_per_chunk["cache_read_input_tokens"]

        server_tool_use: Final[ServerToolUse | None] = calculated_usage_per_chunk["server_tool_use"]
        web_search_requests: Final[int | None] = calculated_usage_per_chunk["web_search_requests"]
        google_maps_grounding_requests: Final[int | None] = calculated_usage_per_chunk["google_maps_grounding_requests"]
        completion_tokens_details: Final[CompletionTokensDetails | None] = calculated_usage_per_chunk[
            "completion_tokens_details"
        ]
        prompt_tokens_details: PromptTokensDetailsWrapper | None = calculated_usage_per_chunk["prompt_tokens_details"]
        cost: Final[float | None] = calculated_usage_per_chunk["cost"]

        try:
            returned_usage.prompt_tokens = (
                prompt_tokens
                if prompt_tokens is not None
                else (count_prompt_tokens() if count_prompt_tokens else token_counter(model=model, messages=messages))
            )
        except Exception:  # don't allow this failing to block a complete streaming response from being returned
            print_verbose("token_counter failed, assuming prompt tokens is 0")
            returned_usage.prompt_tokens = 0
        returned_usage.completion_tokens = (
            completion_tokens
            if completion_tokens is not None
            else (
                token_counter(
                    model=model,
                    text=completion_output,
                    count_response_tokens=True,  # count_response_tokens is a Flag to tell token counter this is a response, No need to add extra tokens we do for input messages
                )
                + (reasoning_tokens or 0)
            )
        )
        returned_usage.total_tokens = returned_usage.prompt_tokens + returned_usage.completion_tokens

        if cache_creation_input_tokens is not None:
            returned_usage._cache_creation_input_tokens = cache_creation_input_tokens
            setattr(
                returned_usage,
                "cache_creation_input_tokens",
                cache_creation_input_tokens,
            )  # for anthropic
        if cache_read_input_tokens is not None:
            returned_usage._cache_read_input_tokens = cache_read_input_tokens
            setattr(returned_usage, "cache_read_input_tokens", cache_read_input_tokens)  # for anthropic
        if completion_tokens_details is not None:
            if isinstance(completion_tokens_details, CompletionTokensDetails):
                returned_usage.completion_tokens_details = CompletionTokensDetailsWrapper.model_validate(
                    completion_tokens_details.model_dump()
                )
            else:
                returned_usage.completion_tokens_details = completion_tokens_details

        if reasoning_tokens is not None:
            capped_reasoning_tokens: Final = min(max(0, reasoning_tokens), returned_usage.completion_tokens)
            if returned_usage.completion_tokens_details is None:
                returned_usage.completion_tokens_details = CompletionTokensDetailsWrapper(
                    reasoning_tokens=capped_reasoning_tokens,
                    text_tokens=returned_usage.completion_tokens - capped_reasoning_tokens,
                )
            elif (
                returned_usage.completion_tokens_details is not None
                and returned_usage.completion_tokens_details.reasoning_tokens is None
            ):
                returned_usage.completion_tokens_details.reasoning_tokens = capped_reasoning_tokens
                if returned_usage.completion_tokens_details.text_tokens is None:
                    returned_usage.completion_tokens_details.text_tokens = (
                        returned_usage.completion_tokens - capped_reasoning_tokens
                    )
        if prompt_tokens_details is not None:
            returned_usage.prompt_tokens_details = prompt_tokens_details

        if server_tool_use is not None:
            returned_usage.server_tool_use = server_tool_use
        returned_usage.prompt_tokens_details = apply_grounding_request_counts(
            returned_usage.prompt_tokens_details,
            web_search_requests,
            google_maps_grounding_requests,
        )

        if cost is not None:
            setattr(returned_usage, "cost", cost)

        # Return a new usage object with the new values

        provider_pricing_fields: Final = {
            field: value
            for field, value in (
                ("inference_geo", calculated_usage_per_chunk["inference_geo"]),
                ("speed", calculated_usage_per_chunk["speed"]),
                ("iterations", calculated_usage_per_chunk["iterations"]),
            )
            if value is not None
        }

        returned_usage = Usage(**_usage_fields(returned_usage.model_dump()), **provider_pricing_fields)

        return returned_usage


def concatenate_base64_list(base64_strings: Sequence[str]) -> str:
    """
    Concatenates a list of base64-encoded strings.

    Args:
        base64_strings (List[str]): A list of base64 strings to concatenate.

    Returns:
        str: The concatenated result as a base64-encoded string.
    """
    # Decode each base64 string and collect the resulting bytes
    combined_bytes: Final = b"".join(base64.b64decode(b64_str) for b64_str in base64_strings)

    # Encode the concatenated bytes back to base64
    return base64.b64encode(combined_bytes).decode("utf-8")


_ITERATIONS: Final[TypeAdapter[tuple[object, ...] | None]] = TypeAdapter(tuple[object, ...] | None)


def _iterations_of(usage_chunk: object) -> tuple[object, ...] | None:
    value: Final = _field_of(usage_chunk, "iterations") if isinstance(usage_chunk, BaseModel) else getattr(usage_chunk, "iterations", None)
    if value is None:
        return None
    if isinstance(value, tuple):
        return value
    if isinstance(value, list):
        return tuple(value)
    try:
        return _ITERATIONS.validate_python(value)
    except ValidationError:
        return None


_CHOICE_DICTS: Final = TypeAdapter(list[dict[str, object]])
_CHOICE_FIELD_VALUE: Final = TypeAdapter(object)


def _text_completion_chunk_from_mapping(chunk: Mapping[str, object]) -> TextCompletionResponse:
    try:
        return TextCompletionResponse.model_validate(chunk)
    except ValidationError:
        choices: Final = _CHOICE_DICTS.validate_python(chunk.get("choices", []))
        return TextCompletionResponse.model_validate(
            {**chunk, "choices": [{**choice, "logprobs": None} for choice in choices]}
        )


def _as_text_completion_chunk(
    chunk: TextCompletionResponse | ModelResponseStream | Mapping[str, object],
) -> TextCompletionResponse:
    if isinstance(chunk, TextCompletionResponse):
        return chunk
    if isinstance(chunk, ModelResponseStream):
        return TextCompletionResponse(
            id=chunk.id,
            created=chunk.created,
            model=chunk.model,
            choices=[TextChoices(index=choice.index, finish_reason=choice.finish_reason) for choice in chunk.choices],
            usage=ChunkProcessor.extract_usage_chunk(chunk),
        )
    return _text_completion_chunk_from_mapping(chunk)


_LogprobsValue = TypeVar("_LogprobsValue")


def _joined_or_none(fields: Iterable[Sequence[_LogprobsValue] | None]) -> list[_LogprobsValue] | None:
    sent: Final = tuple(field for field in fields if field is not None)
    return list(chain.from_iterable(sent)) if sent else None


class _CarriesLogprobs(Protocol):
    @property
    def logprobs(self) -> object: ...


def _sent_logprobs(choice: _CarriesLogprobs) -> object:
    return choice.logprobs


def _merged_logprobs(choices: Sequence[TextChoices]) -> object:
    sent: Final = tuple(logprobs for logprobs in map(_sent_logprobs, choices) if logprobs is not None)
    parts: Final = tuple(logprobs for logprobs in sent if isinstance(logprobs, Logprobs))
    if len(parts) < len(sent):
        return sent[-1]
    if not parts:
        return None
    return Logprobs(
        text_offset=_joined_or_none(part.text_offset for part in parts),
        token_logprobs=_joined_or_none(part.token_logprobs for part in parts),
        tokens=_joined_or_none(part.tokens for part in parts),
        top_logprobs=_joined_or_none(part.top_logprobs for part in parts),
    )


def _text_of(choice: TextChoices) -> str:
    return choice.text if isinstance(choice.text, str) else ""


def _index_of(choice: TextChoices) -> int:
    try:
        return int(choice.index or 0)
    except (TypeError, ValueError, OverflowError):
        return 0


def _rebuilt_text_choice(index: int, choices: Sequence[TextChoices]) -> TextChoices:
    return TextChoices(
        text="".join(map(_text_of, choices)),
        index=index,
        logprobs=_merged_logprobs(choices),
        finish_reason=next((choice.finish_reason for choice in reversed(choices) if choice.finish_reason), None),
        **_streamed_vllm_choice_fields(choices),
    )


def _reported_usage(chunk: TextCompletionResponse) -> Usage | None:
    usage: Final = ChunkProcessor.extract_usage_chunk(chunk)
    return usage if usage is not None and (usage.prompt_tokens or usage.completion_tokens) else None


def stream_chunk_builder_text_completion(
    chunks: Sequence[TextCompletionResponse | ModelResponseStream | Mapping[str, object]],
    messages: Sequence[AllMessageValues | Message] | None = None,
) -> TextCompletionResponse:
    text_chunks: Final = tuple(_as_text_completion_chunk(chunk) for chunk in chunks)
    id: Final = text_chunks[0].id
    object: Final = text_chunks[0].object
    created: Final = text_chunks[0].created
    model: Final = text_chunks[0].model
    system_fingerprint: Final = require_attributes(text_chunks[0], _SystemFingerprintField, "get").get(
        "system_fingerprint", None
    )
    all_choices: Final = tuple(chain.from_iterable(chunk.choices for chunk in text_chunks))
    choices: Final = [
        _rebuilt_text_choice(index, tuple(group))
        for index, group in groupby(sorted(all_choices, key=_index_of), key=_index_of)
    ] or [_rebuilt_text_choice(0, ())]
    combined_content: Final = "".join(map(_text_of, choices))

    reported_usages: Final = tuple(reported for reported in map(_reported_usage, text_chunks) if reported is not None)
    usage: Final = ChunkProcessor(list(text_chunks), messages).calculate_usage(
        chunks=tuple(_UsageBearingChunk(usage=reported) for reported in reported_usages),
        model=model or "",
        completion_output=combined_content,
        messages=messages,
    )

    response: Final = {
        "id": id,
        "object": object,
        "created": created,
        "model": model,
        "system_fingerprint": system_fingerprint,
        "choices": choices,
        "usage": usage,
    }
    return TextCompletionResponse(**response)


def _logged_provider(logging_obj: Optional["Logging"]) -> object:
    if logging_obj is None:
        return None
    provider: Final[object] = logging_obj.model_call_details.get("custom_llm_provider")
    return provider


def _stream_builder_response_cost(
    response: ModelResponse, logging_obj: Optional["Logging"], chunks: Sequence[object]
) -> float | None:
    if _logged_provider(logging_obj) == LlmProviders.OPENCODE_GO.value:
        # usage.opencode only survives on the chunks, the assembled Usage keeps declared fields
        reported: Final = (
            provider_reported_usage_cost(chunk_usage(chunk), LlmProviders.OPENCODE_GO.value)
            for chunk in reversed(chunks)
        )
        return next((cost for cost in reported if cost is not None), None)
    if logging_obj is not None:
        return None
    provider_hint: Final = response._hidden_params.get(  # pyright: ignore[reportPrivateUsage]  # no public accessor
        "custom_llm_provider"
    )
    try:
        return litellm.completion_cost(completion_response=response, custom_llm_provider=provider_hint)
    except Exception:
        return _stream_builder_model_map_cost(response)


def _joined_streamed_citations(streamed_citations: "tuple[object, ...]") -> "list[object]":
    if all(isinstance(citation, list) for citation in streamed_citations):
        return list(streamed_citations)
    return [list(streamed_citations)]


def _stream_builder_model_map_cost(response: ModelResponse) -> float | None:
    model_name: Final = response.model
    usage: Final = getattr(response, "usage", None)
    if not model_name or not isinstance(usage, Usage):
        return None
    try:
        prompt_cost, completion_tokens_cost = litellm.cost_per_token(model=model_name, usage_object=usage)
        return prompt_cost + completion_tokens_cost
    except Exception:  # noqa: BLE001  # cost_per_token raises bare Exception for unpriceable models
        return None


def _set_hidden_response_cost(response: ModelResponse, response_cost: float) -> None:
    hidden_params: Final = response._hidden_params  # pyright: ignore[reportPrivateUsage]  # no public accessor
    hidden_params["response_cost"] = response_cost


def _set_stream_builder_response_cost(
    response: ModelResponse, logging_obj: Optional["Logging"], chunks: Sequence[object]
) -> None:
    response_cost: Final = _stream_builder_response_cost(response, logging_obj, chunks)
    if response_cost is None:
        return
    _set_hidden_response_cost(response, response_cost)


def _carry_upstream_usage_cost(response: ModelResponse, chunks: Sequence[object]) -> None:
    for chunk in reversed(chunks):
        hidden = _hidden_params_of(chunk)
        if hidden is not None and UPSTREAM_USAGE_COST in hidden:
            set_hidden_param(response, UPSTREAM_USAGE_COST, hidden[UPSTREAM_USAGE_COST])
            return


def stamp_streaming_usage_cost(usage: Usage, response: ModelResponse, logging_obj: Optional["Logging"]) -> None:
    if logging_obj is None:
        return
    if _logged_provider(logging_obj) in PROVIDERS_BILLED_FROM_THEIR_OWN_USAGE_FIELDS and (
        finite_cost(getattr(usage, "cost", None)) is not None
    ):
        return
    computed_cost: Final = logging_obj.response_cost_calculator(result=response)
    if isinstance(computed_cost, bool) or not isinstance(computed_cost, (int, float)) or computed_cost < 0:
        return
    if (
        computed_cost > 0
        or isinstance(getattr(usage, "cost", None), (int, float))
        or logging_obj.is_usage_explicitly_free(response)
    ):
        stamp_litellm_bill_on_usage(response, usage, float(computed_cost))


def _first_streamed_value(chunks: Sequence[object], field: str) -> object:
    for chunk in chunks:
        value = _field_of(chunk, field)
        if value is not None:
            return value
    return None


def streamed_prompt_fields(chunks: Sequence[object]) -> Mapping[str, object]:
    found: dict[str, object] = {}
    remaining: int = len(VLLM_STREAM_PROMPT_FIELDS)
    for chunk in chunks:
        if type(chunk) is ModelResponseStream:
            extra = chunk.__pydantic_extra__
            if not extra:
                continue
            for field in VLLM_STREAM_PROMPT_FIELDS:
                if field in found:
                    continue
                value = extra.get(field)
                if value is not None:
                    found[field] = value
                    remaining -= 1
        else:
            for field in VLLM_STREAM_PROMPT_FIELDS:
                if field in found:
                    continue
                value = _field_of(chunk, field)
                if value is not None:
                    found[field] = value
                    remaining -= 1
        if remaining == 0:
            break
    if not found:
        return _EMPTY_MAP
    return MappingProxyType({field: found[field] for field in VLLM_STREAM_PROMPT_FIELDS if field in found})


def streamed_metrics(chunks: Sequence[object]) -> Mapping[str, object]:
    metrics: object = None
    for chunk in reversed(chunks):
        if type(chunk) is ModelResponseStream:
            extra = chunk.__pydantic_extra__
            value = extra.get(STREAM_USAGE_METRICS_FIELD) if extra is not None else None
        else:
            value = _field_of(chunk, STREAM_USAGE_METRICS_FIELD)
        if value is not None:
            metrics = value
            break
    return MappingProxyType({} if metrics is None else {STREAM_USAGE_METRICS_FIELD: metrics})


def _first_choices(chunks: Iterable[object]) -> tuple[object, ...]:
    choices: list[object] = []
    append: Final = choices.append
    for chunk in chunks:
        if type(chunk) is ModelResponseStream:
            chunk_choices = chunk.__dict__.get("choices")
        else:
            chunk_choices = _field_of(chunk, "choices")
        if isinstance(chunk_choices, (list, tuple)):
            append(chunk_choices[0] if chunk_choices else None)
        elif chunk_choices is None:
            append(None)
        else:
            append(next(iter(object_items(chunk_choices)), None))
    return tuple(choices)


_EXACT_STREAM_TRACKED_EXTRA_KEYS: Final = frozenset(
    ("service_tier", *VLLM_STREAM_PROMPT_FIELDS, STREAM_USAGE_METRICS_FIELD)
)


def _exact_stream_metadata(chunks: Sequence[object]) -> tuple[object, ...] | None:
    """One pass over exact ``ModelResponseStream`` chunks gathering the response metadata.

    Returns ``(role, finish_reason, first_choices, model, service_tier, prompt_fields,
    metrics_map, provider_response_model, upstream_provider)`` or None when any chunk
    needs the generic per-field helpers.
    """
    first = chunks[0]
    if type(first) is not ModelResponseStream:
        return None
    first_state = first.__dict__  # pyright: ignore[reportAttributeAccessIssue]
    first_model = first_state.get("model", _MISSING)
    if first_model is _MISSING:
        return None
    model: object = first_model
    model_diff_found = False
    service_tier: str | None = None
    role = "assistant"
    role_found = False
    finish_reason: object = None
    finish_found = False
    first_choices: list[object] = []
    prompt_found: dict[str, object] = {}
    metrics: object = None
    first_provider_model: str | None = None
    different_provider_model: str | None = None
    upstream_provider: str | None = None
    prompt_fields_to_scan: Final = VLLM_STREAM_PROMPT_FIELDS
    metrics_field: Final = STREAM_USAGE_METRICS_FIELD
    tracked_extra_fields: Final = _EXACT_STREAM_TRACKED_EXTRA_KEYS
    for chunk in chunks:
        if type(chunk) is not ModelResponseStream:
            return None
        state = chunk.__dict__  # pyright: ignore[reportAttributeAccessIssue]
        private = chunk.__pydantic_private__  # pyright: ignore[reportAttributeAccessIssue]
        hidden = private.get("_hidden_params") if private is not None else None
        if hidden is not None and type(hidden) is not dict:
            return None
        if not model_diff_found:
            chunk_model = state.get("model")
            if chunk_model and chunk_model != first_model:
                model = chunk_model
                model_diff_found = True
        extra = chunk.__pydantic_extra__  # pyright: ignore[reportAttributeAccessIssue]
        if extra and not extra.keys().isdisjoint(tracked_extra_fields):
            tier = extra.get("service_tier")
            if isinstance(tier, str) and tier:
                service_tier = tier
            for field in prompt_fields_to_scan:
                if field not in prompt_found:
                    value = extra.get(field)
                    if value is not None:
                        prompt_found[field] = value
            metric_value = extra.get(metrics_field)
            if metric_value is not None:
                metrics = metric_value
        choices = state.get("choices")
        if choices:
            choice = choices[0]
            if type(choice) is not StreamingChoices:
                return None
            choice_extra = choice.__pydantic_extra__
            if not role_found:
                delta = choice_extra.get("delta") if choice_extra is not None else None
                if type(delta) is not Delta:
                    return None
                delta_extra = delta.__pydantic_extra__
                delta_role = delta_extra.get("role") if delta_extra is not None else delta.__dict__.get("role")
                if isinstance(delta_role, str) and delta_role:
                    role = delta_role
                role_found = True
            reason = choice_extra.get("finish_reason") if choice_extra is not None else None
            if reason is not None:
                finish_reason = reason
                finish_found = True
            first_choices.append(choice)
        else:
            first_choices.append(None)
        if hidden is not None:
            provider_model = hidden.get("provider_response_model")
            if isinstance(provider_model, str) and provider_model:
                if first_provider_model is None:
                    first_provider_model = provider_model
                if different_provider_model is None and provider_model != first_model:
                    different_provider_model = provider_model
            if upstream_provider is None:
                upstream = hidden.get("upstream_provider")
                if isinstance(upstream, str) and upstream:
                    upstream_provider = upstream
    provider_response_model = (
        different_provider_model if different_provider_model is not None else first_provider_model
    )
    if not finish_found:
        finish_reason = "stop"
    prompt_fields: Mapping[str, object] = (
        MappingProxyType({field: prompt_found[field] for field in VLLM_STREAM_PROMPT_FIELDS if field in prompt_found})
        if prompt_found
        else _EMPTY_MAP
    )
    metrics_map: Mapping[str, object] = MappingProxyType(
        {} if metrics is None else {STREAM_USAGE_METRICS_FIELD: metrics}
    )
    return (
        role,
        finish_reason,
        tuple(first_choices),
        model,
        service_tier,
        prompt_fields,
        metrics_map,
        provider_response_model,
        upstream_provider,
    )


def _choice_extras(choice: object) -> Mapping[str, object]:
    if isinstance(choice, BaseModel):
        extra = choice.__pydantic_extra__
        return extra if extra else _EMPTY_MAP
    return object_mapping(choice) or _EMPTY_MAP


def _streamed_vllm_choice_fields(choices: Iterable[object]) -> Mapping[str, object]:
    token_id_runs: list[tuple[object, ...]] = []
    has_token_ids = False
    present_token_ids = False
    present_stop_reason = False
    stop_reason: object = None
    for choice in choices:
        fields = _choice_extras(choice)
        if not fields:
            continue
        if "token_ids" in fields:
            present_token_ids = True
            run = fields["token_ids"]
            if run is not None:
                has_token_ids = True
                token_id_runs.append(object_items(run))
        if "stop_reason" in fields:
            present_stop_reason = True
            reason = fields.get("stop_reason")
            if reason is not None:
                stop_reason = reason
    if not (present_token_ids or present_stop_reason):
        return _EMPTY_MAP
    streamed_values: dict[str, object] = {
        "token_ids": list(chain.from_iterable(token_id_runs)) if has_token_ids else None,
        "stop_reason": stop_reason,
    }
    present_fields: Final = frozenset(
        field
        for field, is_present in (("stop_reason", present_stop_reason), ("token_ids", present_token_ids))
        if is_present
    )
    return MappingProxyType({field: streamed_values[field] for field in VLLM_CHOICE_FIELDS if field in present_fields})


def _last_provider_specific_fields(choices: Iterable[object]) -> Mapping[str, object] | None:
    last: Mapping[str, object] | None = None
    for choice in choices:
        raw = _choice_extras(choice).get("provider_specific_fields")
        if raw is None:
            continue
        if isinstance(raw, dict) and all(isinstance(key, str) for key in raw):
            fields: Mapping[str, object] | None = raw if raw else None
        else:
            fields = object_mapping(raw)
        if fields:
            last = fields
    return last


def _delta_reasoning_items(delta: object) -> Sequence[object]:
    items: Final = _field_of(delta, "reasoning_items")
    return cast(Sequence[object], items) if isinstance(items, list) else ()  # cast-ok: items forwarded verbatim


def _chunk_first_delta(chunk: object) -> object:
    choices: Final = _field_of(chunk, "choices")
    if not isinstance(choices, list) or not choices:
        return None
    return _field_of(cast(Sequence[object], choices)[0], "delta")  # cast-ok: untyped chunk


def _chunk_reasoning_items(chunk: object) -> Sequence[object]:
    return _delta_reasoning_items(_chunk_first_delta(chunk))


def _chunk_refusal(chunk: object) -> str:
    refusal: Final = _field_of(_chunk_first_delta(chunk), "refusal")
    return refusal if isinstance(refusal, str) else ""


_NON_TEXT_DELTA_FIELDS: Final = (
    "tool_calls",
    "function_call",
    "reasoning_content",
    "reasoning_items",
    "thinking_blocks",
    "annotations",
    "audio",
    "images",
    "provider_specific_fields",
    "refusal",
)


def _stream_choice_delta(choice: object) -> object:
    if isinstance(choice, dict):
        return cast(Mapping[str, object], choice).get("delta", {})
    return _field_of(choice, "delta")


_NON_TEXT_DELTA_FIELD_SET: Final = frozenset(_NON_TEXT_DELTA_FIELDS)
_DELTA_ATTR_FALLBACK: dict[type, bool] = {}


def _delta_needs_attr_fallback(cls: type) -> bool:
    cached: Final = _DELTA_ATTR_FALLBACK.get(cls)
    if cached is not None:
        return cached
    getter: Final = getattr(cls, "__getattr__", None)
    needs: Final = getter is not None and getter is not BaseModel.__getattr__ and getter is not _model_getattr
    if not needs:
        needs = any(
            name in base.__dict__ for base in cls.__mro__ for name in _NON_TEXT_DELTA_FIELDS
        )
    _DELTA_ATTR_FALLBACK[cls] = needs
    return needs


def _delta_carries_more_than_text(delta: object) -> bool:
    if isinstance(delta, Mapping):
        for field in _NON_TEXT_DELTA_FIELDS:
            if cast(Mapping[str, object], delta).get(field) is not None:
                return True
        return False
    if isinstance(delta, BaseModel):
        for key, value in delta.__dict__.items():
            if value is not None and key in _NON_TEXT_DELTA_FIELD_SET:
                return True
        extra = delta.__pydantic_extra__
        if extra:
            for key, value in extra.items():
                if value is not None and key in _NON_TEXT_DELTA_FIELD_SET:
                    return True
        if _delta_needs_attr_fallback(type(delta)):
            # Exotic model: fall back to attribute probes for the non-text fields.
            for field in _NON_TEXT_DELTA_FIELDS:
                if getattr(delta, field, None) is not None:
                    return True
        return False
    for field in _NON_TEXT_DELTA_FIELDS:
        if getattr(delta, field, None) is not None:
            return True
    return False


def _delta_content(delta: object) -> object:
    if isinstance(delta, Mapping):
        return cast(Mapping[str, object], delta).get("content")
    return _field_of(delta, "content")


def _simple_text_part(choices: Sequence[object]) -> str | None:
    deltas: list[object] = []
    for choice in choices:
        if type(choice) is StreamingChoices:
            extra = choice.__pydantic_extra__
            delta = extra.get("delta") if extra is not None else None
        elif isinstance(choice, dict):
            delta = cast(Mapping[str, object], choice).get("delta", {})
        else:
            delta = _field_of(choice, "delta")
        if delta is None:
            delta = {}
        deltas.append(delta)
    for delta in deltas:
        if type(delta) is Delta:
            delta_extra = delta.__pydantic_extra__
            if delta_extra:
                for key, value in delta_extra.items():
                    if value is not None and key in _NON_TEXT_DELTA_FIELD_SET:
                        return None
            state = delta.__dict__
            if state:
                for key, value in state.items():
                    if value is not None and key in _NON_TEXT_DELTA_FIELD_SET:
                        return None
        elif isinstance(delta, Mapping):
            for field in _NON_TEXT_DELTA_FIELDS:
                if cast(Mapping[str, object], delta).get(field) is not None:
                    return None
        elif isinstance(delta, BaseModel):
            if _delta_carries_more_than_text(delta):
                return None
        elif not isinstance(delta, (str, int, float, bool)):
            # Anything else was normalized to {} by _stream_choice_delta.
            continue
    first = deltas[0]
    if type(first) is Delta:
        first_extra = first.__pydantic_extra__
        content: object = first_extra.get("content") if first_extra is not None else first.__dict__.get("content")
    elif isinstance(first, Mapping):
        content = cast(Mapping[str, object], first).get("content")
    else:
        content = _field_of(first, "content")
    return content if isinstance(content, str) else ""


_NO_TRACE_FIELDS: Final[Mapping[str, object]] = MappingProxyType({})


def _carry_bedrock_guardrail_trace(chunks: Sequence[object], response: ModelResponse) -> None:
    """Bedrock reports a guardrail trace once per stream, on the final metadata chunk, so the built response carries it
    under the same field as the non-streaming response (``trace`` on Converse, ``amazon-bedrock-trace`` on Invoke)."""
    for chunk in reversed(chunks):
        if type(chunk) is ModelResponseStream:
            extra = chunk.__pydantic_extra__
            raw = extra.get("provider_specific_fields") if extra is not None else None
            if raw is None:
                raw = chunk.__dict__.get("provider_specific_fields")
        else:
            raw = _field_of(chunk, "provider_specific_fields")
        if raw is None:
            continue
        if isinstance(raw, dict) and all(isinstance(key, str) for key in raw):
            fields: Mapping[str, object] = raw
        elif isinstance(raw, Mapping) and all(isinstance(key, str) for key in raw):
            fields = raw
        else:
            fields = object_mapping(raw) or _NO_TRACE_FIELDS
        carried = {field: fields[field] for field in BEDROCK_TRACE_FIELDS if field in fields}
        if carried:
            for field, trace in carried.items():
                setattr(response, field, trace)
            return


def _record_bedrock_guardrail_trace(
    chunks: Sequence[object], response: ModelResponse, logging_obj: Optional["Logging"]
) -> None:
    _carry_bedrock_guardrail_trace(chunks, response)
    if logging_obj is not None:
        logging_obj.record_native_bedrock_guardrail(response)


def _bedrock_trace_fields(chunk: object) -> Mapping[str, object]:
    if isinstance(chunk, Mapping) and chunk.get("provider_specific_fields") is None:
        return {}
    as_mapping: Final = object_mapping(chunk)
    raw: Final = (
        as_mapping.get("provider_specific_fields") if as_mapping else getattr(chunk, "provider_specific_fields", None)
    )
    if raw is None:
        return {}
    fields: Final[Mapping[str, object]] = object_mapping(raw) or {}
    return {field: fields[field] for field in BEDROCK_TRACE_FIELDS if field in fields}


def _stream_choice_index(choice: object) -> int:
    if type(choice) is StreamingChoices:
        extra = choice.__pydantic_extra__
        index = extra.get("index") if extra is not None else None
    else:
        index = _field_of(choice, "index")
    return index if isinstance(index, int) else 0


def _carries_tool_calls(chunks: Sequence[_BaseChunk]) -> bool:
    return any(
        "tool_calls" in choice["delta"] and choice["delta"]["tool_calls"]
        for choice in chain.from_iterable(chunk.get("choices") or () for chunk in chunks)
    )


def _choice_streams(chunks: Sequence[_BaseChunk]) -> tuple[tuple[int, Sequence[_BaseChunk]], ...]:
    first_index: int | None = None
    index_set: set[int] | None = None
    for chunk in chunks:
        if type(chunk) is ModelResponseStream:
            choices = chunk.__dict__.get("choices")
        else:
            choices = _field_of(chunk, "choices")
        if not choices:
            continue
        for choice in cast(Sequence[object], choices):
            if type(choice) is StreamingChoices:
                extra = choice.__pydantic_extra__
                index = extra.get("index") if extra is not None else None
            else:
                index = _field_of(choice, "index")
            normalized_index: Final = index if isinstance(index, int) else 0
            if first_index is None:
                first_index = normalized_index
            elif index_set is not None:
                index_set.add(normalized_index)
            elif normalized_index != first_index:
                index_set = {first_index, normalized_index}
    if index_set is None:
        return ((0, chunks),)
    return tuple((index, _narrowed_to_choice(chunks, index)) for index in sorted(index_set))


def _narrowed_to_choice(chunks: Sequence[_BaseChunk], index: int) -> tuple[_BaseChunk, ...]:
    return tuple(
        _BaseChunk(choices=[choice for choice in chunk.get("choices") or () if _stream_choice_index(choice) == index])
        for chunk in chunks
    )


def _simple_text(chunks: Sequence[_BaseChunk]) -> str | None:
    parts: list[str] = []
    append_part: Final = parts.append
    non_text_fields: Final = _NON_TEXT_DELTA_FIELD_SET
    field_of: Final = _field_of
    for chunk in chunks:
        if type(chunk) is ModelResponseStream:
            choices = chunk.__dict__.get("choices")
        else:
            choices = field_of(chunk, "choices")
        if not choices:
            continue
        if isinstance(choices, (list, tuple)) and len(choices) == 1 and type(choices[0]) is StreamingChoices:
            choice = choices[0]
            extra = choice.__pydantic_extra__
            delta = extra.get("delta") if extra is not None else None
            if type(delta) is Delta:
                state = delta.__dict__
                delta_extra = delta.__pydantic_extra__
                if (
                    len(state) == 1
                    and state.get("provider_specific_fields") is None
                    and delta_extra is not None
                    and len(delta_extra) == 5
                    and delta_extra.get("function_call") is None
                    and delta_extra.get("tool_calls") is None
                    and delta_extra.get("audio") is None
                ):
                    content = delta_extra.get("content")
                    if isinstance(content, str) and content:
                        append_part(content)
                    continue
                for key, value in state.items():
                    if value is not None and key in non_text_fields:
                        return None
                content = None
                if delta_extra:
                    for key, value in delta_extra.items():
                        if value is not None and key in non_text_fields:
                            return None
                    content = delta_extra.get("content")
                else:
                    content = state.get("content")
                if isinstance(content, str) and content:
                    append_part(content)
                continue
        part = _simple_text_part(cast(Sequence[object], choices))
        if part is None:
            return None
        if part:
            parts.append(part)
    return "".join(parts)


def _assembled_message_fields(processor: ChunkProcessor, chunks: Sequence) -> Iterator[tuple[str, object]]:
    tool_call_chunks: Final = [
        chunk
        for chunk in chunks
        if any(
            "tool_calls" in choice["delta"] and choice["delta"]["tool_calls"] is not None
            for choice in chunk.get("choices") or ()
        )
    ]

    if tool_call_chunks:
        tool_calls_list: Final = processor.get_combined_tool_content(tool_call_chunks)
        yield "content", None
        yield "tool_calls", tool_calls_list

    function_call_chunks: Final = [
        chunk
        for chunk in chunks
        if chunk.get("choices")
        and "function_call" in chunk["choices"][0]["delta"]
        and chunk["choices"][0]["delta"]["function_call"] is not None
    ]

    if function_call_chunks:
        yield "content", None
        yield "function_call", processor.get_combined_function_call_content(function_call_chunks)

    content_chunks: Final = [
        chunk
        for chunk in chunks
        if chunk.get("choices")
        and "content" in chunk["choices"][0]["delta"]
        and chunk["choices"][0]["delta"]["content"] is not None
    ]

    if content_chunks:
        yield "content", processor.get_combined_content(content_chunks)

    thinking_blocks: Final = [
        chunk
        for chunk in chunks
        if chunk.get("choices")
        and "thinking_blocks" in chunk["choices"][0]["delta"]
        and chunk["choices"][0]["delta"]["thinking_blocks"] is not None
    ]

    if thinking_blocks:
        yield "thinking_blocks", processor.get_combined_thinking_content(thinking_blocks)

    reasoning_chunks: Final = [
        chunk
        for chunk in chunks
        if chunk.get("choices")
        and "reasoning_content" in chunk["choices"][0]["delta"]
        and chunk["choices"][0]["delta"]["reasoning_content"] is not None
    ]

    if reasoning_chunks:
        yield "reasoning_content", processor.get_combined_reasoning_content(reasoning_chunks)

    typed_chunks: Final = cast(Sequence[object], chunks)  # cast-ok: chunks are untyped upstream
    combined_refusal: Final = "".join(_chunk_refusal(chunk) for chunk in typed_chunks)
    if combined_refusal:
        yield "refusal", combined_refusal
    reasoning_items: Final = tuple(chain.from_iterable(_chunk_reasoning_items(chunk) for chunk in typed_chunks))
    if reasoning_items:
        yield "reasoning_items", list(reasoning_items)

    annotation_chunks: Final = [
        chunk
        for chunk in chunks
        if chunk.get("choices")
        and "annotations" in chunk["choices"][0]["delta"]
        and chunk["choices"][0]["delta"]["annotations"] is not None
    ]

    message_annotations, provider_annotations = (
        partition_annotations(
            list(chain.from_iterable(chunk["choices"][0]["delta"]["annotations"] for chunk in annotation_chunks))
        )
        if annotation_chunks
        else (None, ())
    )
    if message_annotations is not None:
        yield "annotations", message_annotations

    audio_chunks: Final = [
        chunk
        for chunk in chunks
        if chunk.get("choices")
        and "audio" in chunk["choices"][0]["delta"]
        and chunk["choices"][0]["delta"]["audio"] is not None
    ]

    if audio_chunks:
        yield "audio", processor.get_combined_audio_content(audio_chunks)

    # Handle image chunks from models like gemini-2.5-flash-image
    # See: https://github.com/BerriAI/litellm/issues/19478
    image_chunks: Final = [
        chunk
        for chunk in chunks
        if chunk.get("choices")
        and "images" in chunk["choices"][0]["delta"]
        and chunk["choices"][0]["delta"]["images"] is not None
    ]

    if image_chunks:
        # Images come complete in a single chunk, collect all images from all chunks
        all_images: Final = []
        for chunk in image_chunks:
            all_images.extend(chunk["choices"][0]["delta"]["images"])
        yield "images", all_images

    # Combine provider_specific_fields from streaming chunks (e.g., web_search_results, citations)
    # See: https://github.com/BerriAI/litellm/issues/17737
    provider_specific_chunks: Final = [
        chunk
        for chunk in chunks
        if chunk.get("choices")
        and "provider_specific_fields" in chunk["choices"][0]["delta"]
        and chunk["choices"][0]["delta"]["provider_specific_fields"] is not None
    ]

    provider_field_dicts: Final = tuple(
        fields
        for chunk in provider_specific_chunks
        for fields in (chunk["choices"][0]["delta"]["provider_specific_fields"],)
        if isinstance(fields, dict)
    )
    streamed_citations: Final = tuple(
        fields["citation"] for fields in provider_field_dicts if fields.get("citation") is not None
    )
    citation_fields: Final = {"citations": _joined_streamed_citations(streamed_citations)} if streamed_citations else {}
    provider_annotation_fields: Final = {"annotations": list(provider_annotations)} if provider_annotations else {}
    combined_provider_fields: Final = {
        key: value
        for fields in (provider_annotation_fields, citation_fields, *provider_field_dicts)
        for key, value in fields.items()
        if key != "citation"
    }

    if combined_provider_fields:
        yield "provider_specific_fields", combined_provider_fields


def stream_chunk_builder(
    chunks: list,
    messages: Sequence | None = None,
    start_time: object = None,
    end_time: object = None,
    logging_obj: Optional["Logging"] = None,
    count_prompt_tokens: Callable[[], int] | None = None,
) -> ModelResponse | TextCompletionResponse | None:
    response: Final = _assembled_stream_response(chunks, messages, logging_obj, count_prompt_tokens)
    if response is not None and getattr(logging_obj, "drops_stream_token_ids", False) is True:
        for choice in response.choices:
            drop_token_ids(choice)
    return response


def _assembled_stream_response(
    chunks: Sequence[object],
    messages: Sequence[AllMessageValues | Message] | None,
    logging_obj: Optional["Logging"],
    count_prompt_tokens: Callable[[], int] | None,
) -> ModelResponse | TextCompletionResponse | None:
    try:
        if chunks is None:
            raise litellm.APIError(
                status_code=500,
                message="Error building chunks for logging/streaming usage calculation",
                llm_provider="",
                model="",
            )
        if not chunks:
            return None

        processor: Final = ChunkProcessor(list(chunks), messages)
        chunks = processor.chunks

        ### BASE-CASE ###
        if len(chunks) == 0:
            return None
        ## Route to the text completion logic
        first_choice_with_choices: object = None
        for chunk in chunks:
            if type(chunk) is ModelResponseStream:
                chunk_choices = chunk.__dict__.get("choices")
            else:
                chunk_choices = _field_of(chunk, "choices")
            if chunk_choices:
                first_choice_with_choices = cast(Sequence[object], chunk_choices)[0]
                break
        if first_choice_with_choices is not None and (
            isinstance(first_choice_with_choices, TextChoices)
            or (
                isinstance(first_choice_with_choices, Mapping)
                and "text" in first_choice_with_choices
                and "delta" not in first_choice_with_choices
            )
        ):
            return stream_chunk_builder_text_completion(chunks=chunks, messages=messages)

        model: Final = chunks[0]["model"]
        usage_model: Final = usage_tokenizer_model(
            model, get_base_model_from_metadata(logging_obj.model_call_details) if logging_obj is not None else None
        )
        choice_streams: Final = _choice_streams(chunks)
        response: Final = processor.build_base_response(chunks, choice_streams)
        rebuilt_choices: Final = tuple(zip(response.choices, (choice_chunks for _, choice_chunks in choice_streams)))

        simple_texts: Final = tuple(_simple_text(choice_chunks) for _, choice_chunks in choice_streams)
        if None not in simple_texts:
            for (choice, _), simple_text in zip(rebuilt_choices, simple_texts):
                if simple_text:
                    choice.message.content = simple_text
            # Every choice is plain text here (no tool/function calls), so the response content
            # is exactly the concatenation of each choice's assembled text.
            completion_output = "".join(simple_texts)
            usage = processor.calculate_usage(
                chunks=chunks,
                model=usage_model,
                completion_output=completion_output,
                messages=messages,
                reasoning_tokens=0,
                count_prompt_tokens=count_prompt_tokens,
            )
            setattr(response, "usage", usage)

            # Propagate provider_specific_fields and upstream usage cost from the last
            # chunk carrying each, in one reversed scan over the chunks' hidden params.
            provider_fields_found = False
            upstream_cost_found = False
            for chunk in reversed(chunks):
                hidden = _hidden_params_of(chunk)
                if hidden is None:
                    continue
                if not provider_fields_found and "provider_specific_fields" in hidden:
                    response.hidden_params.setdefault("provider_specific_fields", {}).update(
                        hidden["provider_specific_fields"]
                    )
                    provider_fields_found = True
                if not upstream_cost_found and UPSTREAM_USAGE_COST in hidden:
                    set_hidden_param(response, UPSTREAM_USAGE_COST, hidden[UPSTREAM_USAGE_COST])
                    upstream_cost_found = True
                if provider_fields_found and upstream_cost_found:
                    break

            _record_bedrock_guardrail_trace(
                object_items(chunks),  # pyright: ignore[reportUnknownArgumentType]  # chunks is an untyped list param
                response,
                logging_obj,
            )
            stamp_streaming_usage_cost(usage, response, logging_obj)
            _set_stream_builder_response_cost(
                response,
                logging_obj,
                chunks,  # pyright: ignore[reportUnknownArgumentType]  # legacy chunk list is untyped
            )

            processor.apply_provider_assembled_streaming_metadata(response, chunks, logging_obj)
            return response

        for choice, choice_chunks in rebuilt_choices:
            for field, value in _assembled_message_fields(processor, choice_chunks):
                choice.message[field] = value

        completion_output = get_content_from_model_response(response)

        reasoning_tokens: Final = processor.count_reasoning_tokens(response)

        usage = processor.calculate_usage(
            chunks=chunks,
            model=usage_model,
            completion_output=completion_output,
            messages=messages,
            reasoning_tokens=reasoning_tokens,
            count_prompt_tokens=count_prompt_tokens,
        )

        setattr(response, "usage", usage)

        # Propagate provider_specific_fields from the last chunk (contains provider
        # metadata like traffic_type set during streaming)
        for chunk in reversed(chunks):
            hidden = _hidden_params_of(chunk)
            if hidden is not None and "provider_specific_fields" in hidden:
                response.hidden_params.setdefault("provider_specific_fields", {}).update(
                    hidden["provider_specific_fields"]
                )
                break

        _carry_upstream_usage_cost(response, chunks)  # pyright: ignore[reportUnknownArgumentType]  # chunks is an untyped list param
        stamp_streaming_usage_cost(usage, response, logging_obj)
        _set_stream_builder_response_cost(
            response,
            logging_obj,
            chunks,  # pyright: ignore[reportUnknownArgumentType]  # legacy chunk list is untyped
        )

        _record_bedrock_guardrail_trace(
            object_items(chunks),  # pyright: ignore[reportUnknownArgumentType]  # chunks is an untyped list param
            response,
            logging_obj,
        )
        processor.apply_provider_assembled_streaming_metadata(response, chunks, logging_obj)
        return response
    except Exception as e:
        verbose_logger.exception("litellm.main.py::stream_chunk_builder() - Exception occurred - %s", e)
        raise litellm.APIError(
            status_code=500,
            message="Error building chunks for logging/streaming usage calculation",
            llm_provider="",
            model="",
        )
