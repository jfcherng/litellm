from collections.abc import Iterator
from typing import Final

import pytest

import litellm
from litellm.litellm_core_utils.fallback_generalizations import (
    get_fallback_generalization_rules,
    set_fallback_generalizations,
)
from litellm.litellm_core_utils.model_cost_table import write
from litellm.utils import (
    ModelInfoLookupMiss,
    lookup_catalog_model_info,
    unmapped_model_generalization,
)


@pytest.fixture(autouse=True)
def isolated_model_cost(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    rules: Final = get_fallback_generalization_rules()
    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    monkeypatch.setattr(litellm, "model_cost", dict(litellm.model_cost))
    litellm.get_model_info.cache_clear()
    yield
    set_fallback_generalizations(rules)
    litellm.get_model_info.cache_clear()


def test_lookup_catalog_model_info_returns_a_fresh_copy() -> None:
    first: Final = lookup_catalog_model_info("gpt-4o", "openai")
    assert not isinstance(first, ModelInfoLookupMiss)
    first["max_input_tokens"] = -1

    second: Final = lookup_catalog_model_info("gpt-4o", "openai")
    assert not isinstance(second, ModelInfoLookupMiss)
    assert second["max_input_tokens"] != -1


def test_lookup_catalog_model_info_miss_is_invalidated_by_a_registration() -> None:
    model: Final = "openai/w1-cached-missing-model"
    assert isinstance(lookup_catalog_model_info(model, "openai"), ModelInfoLookupMiss)

    write(
        litellm.model_cost,
        {
            model: {
                "litellm_provider": "openai",
                "mode": "chat",
                "input_cost_per_token": 1e-6,
                "output_cost_per_token": 2e-6,
            }
        },
    )

    found: Final = lookup_catalog_model_info(model, "openai")
    assert not isinstance(found, ModelInfoLookupMiss)
    assert found["key"] == model


def test_unmapped_model_generalization_cache_tracks_rules_and_returns_copies() -> None:
    model: Final = "w1-rule-model"
    set_fallback_generalizations(
        [{"name": "w1-rule", "pattern": f"^{model}$", "model_info": {"mode": "chat", "max_input_tokens": 111}}]
    )
    first: Final = unmapped_model_generalization(model, None)
    assert first is not None and first.get("max_input_tokens") == 111
    first["max_input_tokens"] = -5
    assert unmapped_model_generalization(model, None)["max_input_tokens"] == 111

    set_fallback_generalizations(
        [{"name": "w1-rule", "pattern": f"^{model}$", "model_info": {"mode": "chat", "max_input_tokens": 222}}]
    )
    assert unmapped_model_generalization(model, None)["max_input_tokens"] == 222
