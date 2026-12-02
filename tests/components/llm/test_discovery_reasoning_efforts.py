from private_gpt.chat.input_models import (
    CapabilitySupportOutput,
    EffortCapabilityOutput,
)
from private_gpt.components.llm.discovery import _discovered_reasoning_efforts


def test_discovered_efforts_none_without_capability_payload() -> None:
    assert _discovered_reasoning_efforts(None) is None
    assert _discovered_reasoning_efforts({}) is None


def test_discovered_efforts_from_mapping() -> None:
    # LM Studio style payload: only low/medium/high are supported.
    effort = {
        "supported": True,
        "low": {"supported": True},
        "medium": {"supported": True},
        "high": {"supported": True},
        "max": {"supported": False},
        "xhigh": {"supported": False},
    }

    assert _discovered_reasoning_efforts(effort) == ["low", "medium", "high"]


def test_discovered_efforts_from_pydantic_model() -> None:
    effort = EffortCapabilityOutput(
        supported=True,
        low=CapabilitySupportOutput(supported=True),
        medium=CapabilitySupportOutput(supported=False),
        high=CapabilitySupportOutput(supported=False),
        max=CapabilitySupportOutput(supported=False),
        xhigh=CapabilitySupportOutput(supported=False),
    )

    assert _discovered_reasoning_efforts(effort) == ["low"]


def test_discovered_efforts_all_levels() -> None:
    effort = {
        level: {"supported": True}
        for level in ("low", "medium", "high", "max", "xhigh")
    }

    assert _discovered_reasoning_efforts(effort) == [
        "low",
        "medium",
        "high",
        "max",
        "xhigh",
    ]
