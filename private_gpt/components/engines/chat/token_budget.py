"""Shared per-chat token budget accounting.

A single chat request may run several model iterations (and tool rounds)
inside the iteration cap. The total token budget is a property of that one
chat turn, so usage reported by every model response is accumulated through
this single helper regardless of whether the turn is driven by:

* the in-process ``ChatLoopEngine`` (sync ``/messages`` folding or SSE
  streaming), or
* the job-native ``AsyncChatEngine`` and its resumable
  ``ResumableChatRunner`` checkpoints.

The tracker is a plain mutable value object. The engines keep the existing
``ChatRuntimeState`` / ``IterationCheckpointPayload`` counters in sync with
it, which is what makes cumulative usage survive a worker resume without
double counting: a resumed phase rebuilds the tracker from the persisted
cumulative totals and then *overwrites* (never re-adds) the counters that
were re-derived from materialized history.

Missing usage is handled defensively: providers that omit usage (or stream
chunks without a final usage frame) contribute no counted tokens for the
missing category and the protocol ``Usage`` keeps ``None`` for it. The
accounting never raises on ``None`` / non-integer values, which keeps the
budget path safe and deterministic for recorded streams without usage.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from private_gpt.events.models import StopReasonEnum, Usage

if TYPE_CHECKING:
    from llama_index.core.base.llms.types import ChatMessage

#: Stop reason emitted when the cumulative chat usage reaches the budget.
TOKEN_BUDGET_EXCEEDED_REASON: str = StopReasonEnum.TOKEN_BUDGET_EXCEEDED.value


def normalize_token_budget(value: int | None) -> int | None:
    """Normalize a configured budget to ``None`` (disabled) or a positive int.

    ``0`` and negative values mean "unset" in this codebase's settings
    conventions (the YAML/env defaults use ``0``), so they disable the
    budget instead of producing an immediately-exhausted tracker.
    """
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(
            f"Token budget must be a positive integer or None, got {value!r}"
        )
    return value if value > 0 else None


def _coerce_token_count(value: Any) -> int | None:
    """Return a non-negative int token count, or ``None`` when unavailable.

    Booleans are rejected even though ``bool`` subclasses ``int``: a
    ``True`` usage field is a malformed provider payload, not one token.
    """
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value if value >= 0 else None


def extract_message_usage(
    message: ChatMessage | None,
) -> tuple[int | None, int | None]:
    """Read the unified ``input_tokens`` / ``output_tokens`` usage kwargs.

    The engines fold every stream chunk's ``additional_kwargs`` into the
    final assistant message, so usage lands on the message even when the
    provider only sends it in the last streamed chunk.
    """
    if message is None:
        return None, None
    kwargs = getattr(message, "additional_kwargs", None) or {}
    return (
        _coerce_token_count(kwargs.get("input_tokens")),
        _coerce_token_count(kwargs.get("output_tokens")),
    )


@dataclass
class TokenBudgetTracker:
    """Accumulate usage for one chat turn and decide budget exhaustion.

    Args:
        budget: Maximum total (input + output) tokens for the chat. ``None``
            disables budgeting and every check reports "not exhausted".
        input_tokens/output_tokens: Already-accumulated counts (used when
            restoring a tracker from a checkpoint).
        has_input_usage/has_output_usage: Whether each category was ever
            reported; controls whether the protocol ``Usage`` exposes the
            count or ``None`` (unknown).
    """

    budget: int | None = None
    input_tokens: int = 0
    output_tokens: int = 0
    has_input_usage: bool = False
    has_output_usage: bool = False

    def __post_init__(self) -> None:
        self.budget = normalize_token_budget(self.budget)
        self.input_tokens = max(0, self.input_tokens)
        self.output_tokens = max(0, self.output_tokens)

    @classmethod
    def from_accounting(
        cls,
        budget: int | None,
        *,
        input_tokens: int = 0,
        output_tokens: int = 0,
        has_input_usage: bool = False,
        has_output_usage: bool = False,
    ) -> TokenBudgetTracker:
        """Build a tracker from persisted cumulative accounting."""
        return cls(
            budget=budget,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            has_input_usage=has_input_usage,
            has_output_usage=has_output_usage,
        )

    def record_usage(
        self,
        input_tokens: Any = None,
        output_tokens: Any = None,
    ) -> None:
        """Add one model response's usage, ignoring missing/malformed values."""
        input_count = _coerce_token_count(input_tokens)
        if input_count is not None:
            self.input_tokens += input_count
            self.has_input_usage = True

        output_count = _coerce_token_count(output_tokens)
        if output_count is not None:
            self.output_tokens += output_count
            self.has_output_usage = True

    def record_message(self, message: ChatMessage | None) -> None:
        """Accumulate usage carried by one (finalized) assistant message."""
        input_tokens, output_tokens = extract_message_usage(message)
        self.record_usage(input_tokens, output_tokens)

    @property
    def used_tokens(self) -> int:
        """Total counted tokens across both usage categories."""
        return self.input_tokens + self.output_tokens

    @property
    def remaining_tokens(self) -> int | None:
        """Tokens left before the budget is reached; ``None`` when disabled."""
        if self.budget is None:
            return None
        return max(0, self.budget - self.used_tokens)

    @property
    def exhausted(self) -> bool:
        """True once cumulative usage reaches (or exceeds) the budget."""
        return self.budget is not None and self.used_tokens >= self.budget

    @property
    def usage_reported(self) -> bool:
        """Whether any usage category has been observed for this chat."""
        return self.has_input_usage or self.has_output_usage

    def stop_reason_if_exhausted(self, fallback: str | None = None) -> str | None:
        """Return the budget stop reason when exhausted, else ``fallback``."""
        if self.exhausted:
            return TOKEN_BUDGET_EXCEEDED_REASON
        return fallback

    def build_usage(self) -> Usage:
        """Build the cumulative protocol ``Usage`` for terminal events.

        Categories the model never reported stay ``None`` so clients can
        distinguish "zero tokens" from "usage unavailable".
        """
        return Usage(
            input_tokens=self.input_tokens if self.has_input_usage else None,
            output_tokens=self.output_tokens if self.has_output_usage else None,
        )
