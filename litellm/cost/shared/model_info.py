import time
from functools import lru_cache
from typing import Final

import litellm
from litellm.constants import DEFAULT_MAX_LRU_CACHE_SIZE, FAILED_MODEL_INFO_LOOKUP_RETRY_SECONDS
from litellm.exceptions import ModelNotMappedError
from litellm.litellm_core_utils.fallback_generalizations import fallback_generalizations_version
from litellm.litellm_core_utils.model_cost_table import ModelCostVersion, model_cost_version
from litellm.types.utils import ModelInfo, ModelInfoBase
from litellm.utils import cached_model_info_for_call, get_model_info_for_call


@lru_cache(maxsize=DEFAULT_MAX_LRU_CACHE_SIZE)
def _cached_model_info_for_cost_at(
    _version: ModelCostVersion,
    _fallback_version: int,
    _retry_bucket: int,
    model: str,
    custom_llm_provider: str | None,
    api_base: str | None,
    api_key: str | None,
) -> tuple[bool, ModelInfoBase | tuple[type[Exception], tuple[object, ...]]]:
    try:
        return True, cached_model_info_for_call(model, custom_llm_provider, api_base, api_key)
    except ModelNotMappedError as exc:
        # The lookup raises (rather than caching a miss), so every cost calculation
        # for an unmapped model repeats the full fallback-rule scan. Keep the miss
        # for the same retry window the cached model-info lookup uses.
        return False, (type(exc), exc.args)


def cached_model_info_for_cost(
    model: str, custom_llm_provider: str | None, api_base: str | None, api_key: str | None
) -> ModelInfoBase:
    """``cached_model_info_for_call`` that also caches not-mapped misses per cost-map version."""
    retry_bucket: Final = int(time.monotonic() // FAILED_MODEL_INFO_LOOKUP_RETRY_SECONDS)
    mapped, payload = _cached_model_info_for_cost_at(
        model_cost_version(),
        fallback_generalizations_version(),
        retry_bucket,
        model,
        custom_llm_provider,
        api_base,
        api_key,
    )
    if mapped:
        return payload  # pyright: ignore[reportReturnType]  # bool discriminates the tuple payload
    error_type, error_args = payload  # pyright: ignore[reportAssignmentType]  # bool discriminates the tuple payload
    raise error_type(*error_args)


def model_info_for_cost(
    model: str, custom_llm_provider: str | None, api_base: str | None = None, api_key: str | None = None
) -> ModelInfo | None:
    try:
        return get_model_info_for_call(
            model=model, custom_llm_provider=custom_llm_provider, api_base=api_base, api_key=api_key
        )
    except Exception as error:
        litellm.verbose_logger.debug("Model pricing lookup failed for %s, %s", model, error)
        return None


def lookup_model_info_or_none(model: str, custom_llm_provider: str | None) -> ModelInfo | None:
    try:
        return litellm.get_model_info(model=model, custom_llm_provider=custom_llm_provider)
    except Exception as error:  # noqa: BLE001  # get_model_info raises bare Exception for unmapped models
        litellm.verbose_logger.debug("Model info lookup failed for %s, %s", model, error)
        return None


def first_price(model_info: ModelInfo | None, *keys: str) -> float | None:
    if model_info is None:
        return None
    prices: Final = (model_info.get(key) for key in keys)
    return next((price for price in prices if isinstance(price, (int, float))), None)


def clear_model_info_for_cost_cache() -> None:
    _cached_model_info_for_cost_at.cache_clear()
