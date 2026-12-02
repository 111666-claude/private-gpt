"""Per-model reasoning effort config must reach the provider LLM instances.

These tests exercise the real factories and patched LLM classes (no network
calls are made: only parameter conversion methods are invoked).
"""

from types import SimpleNamespace
from typing import Any

import pytest

from private_gpt.components.llm.factories.completions.openai import (
    OpenAICompletionsFactory,
)
from private_gpt.components.llm.factories.completions.openailike import (
    OpenAILikeCompletionsFactory,
)
from private_gpt.components.llm.factories.responses.openai import (
    OpenAIResponsesFactory,
)
from private_gpt.components.llm.factories.responses.openailike import (
    OpenAILikeResponsesFactory,
)
from private_gpt.components.llm.models import ReasoningEffort
from private_gpt.settings.settings import LLMModelConfig


def _settings() -> Any:
    return SimpleNamespace(
        openai=SimpleNamespace(
            api_base="http://localhost:1/v1",
            api_key="test",
            request_timeout=120,
        )
    )


FACTORIES = [
    OpenAICompletionsFactory,
    OpenAILikeCompletionsFactory,
    OpenAIResponsesFactory,
    OpenAILikeResponsesFactory,
]


@pytest.mark.parametrize("factory_cls", FACTORIES)
def test_unconfigured_model_keeps_legacy_accept_all(factory_cls: Any) -> None:
    config = LLMModelConfig(name="legacy", mode="openai")
    llm, _ = factory_cls(_settings())._create_llm(config)

    assert llm.supported_reasoning_efforts is None


@pytest.mark.parametrize("factory_cls", FACTORIES)
def test_factory_passes_configured_efforts_to_llm(factory_cls: Any) -> None:
    config = LLMModelConfig(
        name="limited",
        mode="openai",
        reasoning_efforts=["low", "medium"],
    )
    llm, _ = factory_cls(_settings())._create_llm(config)

    assert llm.supported_reasoning_efforts == frozenset(
        {ReasoningEffort.LOW, ReasoningEffort.MEDIUM}
    )


def test_chat_completions_conversion_rejects_unsupported_level() -> None:
    from private_gpt.components.llm.custom.openai import PatchedOpenAILLM

    llm = PatchedOpenAILLM(
        api_key="x",
        model="limited",
        supported_reasoning_efforts=frozenset({ReasoningEffort.LOW}),
    )

    # Supported level is converted with the existing provider mapping.
    assert llm._ensure_valid_reasoning_effort("low") == "low"
    assert llm._ensure_valid_reasoning_effort(None) is None

    # Unsupported level raises instead of being sent to the provider.
    with pytest.raises(ValueError, match="does not support reasoning effort"):
        llm._ensure_valid_reasoning_effort("xhigh")


def test_chat_completions_legacy_mapping_preserved() -> None:
    from private_gpt.components.llm.custom.openai import PatchedOpenAILLM

    llm = PatchedOpenAILLM(api_key="x", model="legacy")

    assert llm._ensure_valid_reasoning_effort("max") == "xhigh"
    assert llm._ensure_valid_reasoning_effort("xhigh") == "xhigh"


def test_responses_conversion_rejects_unsupported_level() -> None:
    from private_gpt.components.llm.custom.openairesponses import (
        PatchedOpenAIResponsesLLM,
    )

    llm = PatchedOpenAIResponsesLLM(
        api_key="x",
        model="limited",
        supported_reasoning_efforts=frozenset({ReasoningEffort.LOW}),
    )

    assert llm._ensure_valid_reasoning_effort("low") == {
        "effort": "low",
        "summary": "auto",
    }
    assert llm._ensure_valid_reasoning_effort(None) is None

    with pytest.raises(ValueError, match="does not support reasoning effort"):
        llm._ensure_valid_reasoning_effort("high")


def test_responses_legacy_mapping_preserved() -> None:
    from private_gpt.components.llm.custom.openairesponses import (
        PatchedOpenAIResponsesLLM,
    )

    llm = PatchedOpenAIResponsesLLM(api_key="x", model="legacy")

    # Unconfigured legacy models still map max -> high for the Responses API.
    assert llm._ensure_valid_reasoning_effort("max") == {
        "effort": "high",
        "summary": "auto",
    }
