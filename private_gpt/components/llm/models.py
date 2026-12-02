import enum
from collections.abc import Iterable, Sequence


class ReasoningEffort(enum.StrEnum):
    NONE = "none"
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    MAX = "max"
    XHIGH = "xhigh"

    @classmethod
    def from_str(cls, effort_str: str) -> "ReasoningEffort":
        effort_str = effort_str.lower()
        if effort_str in cls._value2member_map_:
            return cls(effort_str)
        raise ValueError(f"Unknown reasoning effort level: {effort_str}")

    @property
    def is_thinking_enabled(self) -> bool:
        return self != ReasoningEffort.NONE


# Effort levels a client can request on a thinking-enabled chat. NONE is the
# internal "reasoning disabled" marker and is not part of this list.
CONFIGURABLE_REASONING_EFFORTS: frozenset[ReasoningEffort] = frozenset(
    effort for effort in ReasoningEffort if effort is not ReasoningEffort.NONE
)


def parse_reasoning_efforts(
    values: Iterable[str | ReasoningEffort] | None,
) -> frozenset[ReasoningEffort] | None:
    """Parse a configured list of reasoning effort levels.

    Returns ``None`` when no level is configured, so callers can keep the
    legacy "all levels accepted" behaviour for unconfigured models.
    """
    if values is None:
        return None
    efforts = {
        effort
        if isinstance(effort, ReasoningEffort)
        else ReasoningEffort.from_str(effort)
        for effort in values
    }
    efforts.discard(ReasoningEffort.NONE)
    return frozenset(efforts)


def supported_reasoning_efforts(
    configured: Sequence[ReasoningEffort | str] | frozenset[ReasoningEffort] | None,
    *,
    support_reasoning: bool | None = None,
) -> frozenset[ReasoningEffort] | None:
    """Resolve the effort levels effectively supported by a model.

    - Explicit configuration wins: the configured levels are returned as a set.
    - When nothing is configured but the model supports reasoning, ``None``
      signals the legacy behaviour where every level is accepted.
    - Otherwise reasoning is unavailable and an empty set is returned.
    """
    parsed = parse_reasoning_efforts(configured)
    if parsed is not None:
        return parsed
    if support_reasoning is False:
        return frozenset()
    # None means "unconfigured legacy model": every level is accepted.
    return None


def is_reasoning_effort_supported(
    effort: ReasoningEffort | str,
    configured: Sequence[ReasoningEffort | str] | frozenset[ReasoningEffort] | None,
    *,
    support_reasoning: bool | None = None,
) -> bool:
    """Whether ``effort`` may be sent to a model with the given configuration."""
    effort_enum = (
        effort
        if isinstance(effort, ReasoningEffort)
        else ReasoningEffort.from_str(effort)
    )
    if effort_enum is ReasoningEffort.NONE:
        return True
    supported = supported_reasoning_efforts(
        configured, support_reasoning=support_reasoning
    )
    # None means "unconfigured legacy model": keep accepting every level.
    return supported is None or effort_enum in supported


def normalize_reasoning_effort(
    reasoning_effort: ReasoningEffort | str | None,
) -> ReasoningEffort:
    """Normalize values crossing untyped or serialized LLM boundaries."""
    if reasoning_effort is None:
        return ReasoningEffort.NONE
    if isinstance(reasoning_effort, ReasoningEffort):
        return reasoning_effort
    if isinstance(reasoning_effort, str):
        return ReasoningEffort.from_str(reasoning_effort)
    raise TypeError(
        "reasoning_effort must be a ReasoningEffort, string, or None; "
        f"got {type(reasoning_effort).__name__}"
    )


def _get_exception_types() -> tuple[type[BaseException], ...]:
    base_exceptions = (ConnectionError, TimeoutError, OSError)

    try:
        from grpc.aio import AioRpcError  # ty:ignore[unresolved-import]
        from tritonclient.utils import (  # ty:ignore[unresolved-import]
            InferenceServerException,
        )

        return *base_exceptions, AioRpcError, InferenceServerException
    except ImportError:
        return base_exceptions


MODEL_NOT_AVAILABLE_EXCEPTION_TYPES = _get_exception_types()
