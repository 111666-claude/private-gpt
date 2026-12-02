import pytest

from private_gpt.components.llm.models import (
    CONFIGURABLE_REASONING_EFFORTS,
    ReasoningEffort,
    is_reasoning_effort_supported,
    parse_reasoning_efforts,
    supported_reasoning_efforts,
)
from private_gpt.settings.settings import LLMModelConfig


def test_configurable_efforts_exclude_none() -> None:
    assert ReasoningEffort.NONE not in CONFIGURABLE_REASONING_EFFORTS
    assert (
        frozenset(
            {
                ReasoningEffort.LOW,
                ReasoningEffort.MEDIUM,
                ReasoningEffort.HIGH,
                ReasoningEffort.MAX,
                ReasoningEffort.XHIGH,
            }
        )
        == CONFIGURABLE_REASONING_EFFORTS
    )


def test_unconfigured_model_keeps_legacy_accept_all_behavior() -> None:
    assert parse_reasoning_efforts(None) is None
    # A reasoning-capable model without explicit config accepts every level.
    assert supported_reasoning_efforts(None, support_reasoning=True) is None
    for effort in CONFIGURABLE_REASONING_EFFORTS:
        assert is_reasoning_effort_supported(effort, None)
        assert is_reasoning_effort_supported(effort, None, support_reasoning=True)


def test_explicit_config_restricts_supported_levels() -> None:
    configured = ["low", "medium"]
    supported = supported_reasoning_efforts(configured, support_reasoning=True)

    assert supported == frozenset({ReasoningEffort.LOW, ReasoningEffort.MEDIUM})
    assert is_reasoning_effort_supported(ReasoningEffort.LOW, configured)
    assert is_reasoning_effort_supported("medium", configured)
    for unsupported in ("high", "max", "xhigh"):
        assert not is_reasoning_effort_supported(unsupported, configured)


def test_model_without_reasoning_supports_no_level() -> None:
    assert supported_reasoning_efforts(None, support_reasoning=False) == frozenset()
    assert not is_reasoning_effort_supported(
        ReasoningEffort.LOW, None, support_reasoning=False
    )
    # NONE (reasoning disabled) is always valid.
    assert is_reasoning_effort_supported(
        ReasoningEffort.NONE, None, support_reasoning=False
    )


def test_none_level_in_config_is_dropped() -> None:
    parsed = parse_reasoning_efforts(["none", "low"])
    assert parsed == frozenset({ReasoningEffort.LOW})


def test_parse_rejects_unknown_level() -> None:
    with pytest.raises(ValueError, match="Unknown reasoning effort level"):
        parse_reasoning_efforts(["bogus"])


def test_model_config_validates_and_normalizes_efforts() -> None:
    config = LLMModelConfig(
        name="m",
        mode="mock",
        reasoning_efforts=["LOW", "high", "high"],
    )
    # Lower-cased and de-duplicated, order preserved.
    assert config.reasoning_efforts == ["low", "high"]


def test_model_config_rejects_invalid_effort() -> None:
    with pytest.raises(ValueError, match="Invalid reasoning_efforts"):
        LLMModelConfig(name="m", mode="mock", reasoning_efforts=["low", "bogus"])


def test_model_config_defaults_to_unconfigured() -> None:
    config = LLMModelConfig(name="m", mode="mock")
    assert config.reasoning_efforts is None
