"""Tests for the configurable per-chat token budget.

Covers the unified accumulation across the three execution shapes:

* ``ChatLoopEngine`` driven directly (the same event stream the SSE endpoint
  and ``fold``-based non-streaming path consume),
* ``AsyncChatEngine.execute`` (the job-native in-process path),
* ``AsyncChatEngine.resume`` across an async-tool checkpoint with the exact
  payload/runtime reconstruction ``ResumableChatRunner`` performs, plus a
  runner-level round-trip through the in-memory checkpoint store/broker.

The model streams are *recorded scripts*: each turn replays text/tool
deltas and a final usage frame with explicit token counts, so the
interruption point and the cumulative billed amounts are deterministic.
"""

import asyncio
from dataclasses import dataclass, field
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from httpx import AsyncClient
from llama_index.core.base.llms.types import (
    ChatMessage,
    ChatResponse,
    MessageRole,
)
from llama_index.core.llms.llm import ToolSelection

from private_gpt.components.chat.models.chat_config_models import (
    CitationConfig,
    ResolvedChatRequest,
    ResolvedSystemConfig,
    ResolvedToolConfig,
    ToolSpec,
)
from private_gpt.components.engines.chat.async_chat_engine import (
    AsyncChatCheckpoint,
    AsyncChatEngine,
    IterationCheckpointPayload,
    LocalEventChannel,
)
from private_gpt.components.engines.chat.chat_engine import ChatLoopEngine
from private_gpt.components.engines.chat.checkpoint_store import (
    InMemoryChatCheckpointStore,
)
from private_gpt.components.engines.chat.event_broker import (
    InMemoryEngineEventBroker,
)
from private_gpt.components.engines.chat.models.chat_state import (
    ChatInputState,
    ChatStatus,
)
from private_gpt.components.engines.chat.resumable_runner import (
    ResumableChatRunner,
)
from private_gpt.components.engines.chat.token_budget import (
    TOKEN_BUDGET_EXCEEDED_REASON,
    TokenBudgetTracker,
    normalize_token_budget,
)
from private_gpt.components.llm.llm_component import LLMComponent
from private_gpt.components.tools.remote_execution import (
    ToolExecutionRequest,
    ToolExecutionResponse,
    build_rebuild_metadata,
    execute_tool_request,
)
from private_gpt.components.tools.tool_scheduler import (
    BaseToolScheduler,
    LocalToolScheduler,
)
from private_gpt.events.event_folding import fold
from private_gpt.events.models import (
    RawContentBlockStartEvent,
    RawMessageDeltaEvent,
    StopReasonEnum,
    ToolResultBlock,
    ToolUseBlock,
    Usage,
)
from private_gpt.server.chat.chat_models import ChatBody
from private_gpt.server.chat.chat_request_mapper import ChatRequestMapper
from private_gpt.settings.settings import ChatSettings, unsafe_typed_settings
from tests.fixtures.mock_function_llm import _FunctionCallingZylonLLM
from tests.fixtures.mock_injector import MockInjector

# ---------------------------------------------------------------------------
# Recorded multi-turn model stream with explicit usage frames
# ---------------------------------------------------------------------------


@dataclass
class RecordedTurn:
    """One recorded model turn: content/tool deltas + terminal usage."""

    deltas: list[Any] = field(default_factory=list)
    input_tokens: int | None = None
    output_tokens: int | None = None
    stop_reason: str | None = None


class _RecordedUsageLLM:
    """Scripted FunctionCallingLLM replay with per-turn usage accounting.

    Mirrors ``tests.fixtures.mock_function_llm.get_mock_function_calling_llm``
    but appends a final usage/stop frame the way real providers do (usage is
    only present in the last streamed chunk).
    """

    def __init__(self, turns: list[RecordedTurn]) -> None:
        self._turns = turns
        self.call_count = 0
        self.turn_histories: list[list[ChatMessage]] = []
        self._block = 0

        mock_llm = MagicMock(spec=_FunctionCallingZylonLLM)
        mock_llm.metadata.context_window = 4096
        mock_llm.metadata.num_output = 1024
        mock_llm.metadata.is_function_calling_model = True
        mock_llm.get_metadata.return_value = mock_llm.metadata
        mock_llm.callback_manager = MagicMock()
        mock_llm.completion_to_prompt = lambda prompt, **kwargs: prompt
        mock_llm.messages_to_prompt = lambda messages, **kwargs: "\n".join(
            [m.content for m in messages or [] if m and m.content]
        )

        def get_tool_calls_from_response(
            response: ChatResponse,
            error_on_no_tool_call: bool = True,
            **kwargs: Any,
        ) -> list[ToolSelection]:
            del error_on_no_tool_call, kwargs
            return response.additional_kwargs.get("tool_calls", [])

        mock_llm.get_tool_calls_from_response = get_tool_calls_from_response

        async def astream_chat_with_tools(
            tools: Any,
            user_msg: str | ChatMessage | None = None,
            chat_history: list[ChatMessage] | None = None,
            verbose: bool = False,
            allow_parallel_tool_calls: bool = False,
            **kwargs: Any,
        ) -> Any:
            del tools, user_msg, verbose, allow_parallel_tool_calls, kwargs
            self.call_count += 1
            self.turn_histories.append(list(chat_history or []))
            if self._block >= len(self._turns):
                raise AssertionError(
                    f"Recording exhausted after {len(self._turns)} turns; "
                    "the engine issued an unexpected extra model call"
                )
            turn = self._turns[self._block]
            self._block += 1

            for delta in turn.deltas:
                is_tool = isinstance(delta, ToolSelection)
                message = ChatMessage(
                    content=None
                    if is_tool
                    else (delta if isinstance(delta, str) else None),
                    role=MessageRole.ASSISTANT,
                    additional_kwargs={
                        "tool_calls": [delta] if is_tool else None,
                    },
                )
                yield ChatResponse(
                    message=message,
                    raw=message,
                    delta=None
                    if is_tool
                    else delta
                    if isinstance(delta, str)
                    else None,
                    additional_kwargs=dict(message.additional_kwargs),
                )

            terminal_kwargs: dict[str, Any] = {}
            if turn.input_tokens is not None:
                terminal_kwargs["input_tokens"] = turn.input_tokens
            if turn.output_tokens is not None:
                terminal_kwargs["output_tokens"] = turn.output_tokens
            if turn.stop_reason is not None:
                terminal_kwargs["stop_reason"] = turn.stop_reason
            if terminal_kwargs:
                message = ChatMessage(
                    role=MessageRole.ASSISTANT,
                    content=None,
                    additional_kwargs=dict(terminal_kwargs),
                )
                yield ChatResponse(
                    message=message,
                    raw=message,
                    additional_kwargs=dict(terminal_kwargs),
                )

        async def coro(*args: Any, **kwargs: Any) -> Any:
            return astream_chat_with_tools(*args, **kwargs)

        mock_llm.astream_chat_with_tools = coro
        self.llm = mock_llm


def _llm_component(recorder: _RecordedUsageLLM) -> MagicMock:
    component = MagicMock(spec=LLMComponent)
    component.get_llm.return_value = recorder.llm
    return component


# ---------------------------------------------------------------------------
# Tool fakes (same wiring as tests/engines/test_async_chat_engine.py)
# ---------------------------------------------------------------------------


async def _noop_tool(value: str) -> str:
    await asyncio.sleep(0.005)
    return f"ok:{value}"


def _rebuild_server_tool(name: str) -> ToolSpec:
    return ToolSpec.from_defaults(
        name=name,
        type=name,
        runtime="server",
        async_fn=_noop_tool,
    )


def _server_tool_spec(name: str = "budget_tool") -> ToolSpec:
    return ToolSpec.from_defaults(
        name=name,
        type=name,
        runtime="server",
        async_fn=_noop_tool,
        execution_metadata=build_rebuild_metadata(_rebuild_server_tool, {"name": name}),
    )


class _CountingTool:
    """Server tool that records every execution."""

    def __init__(self, name: str = "budget_tool") -> None:
        self.name = name
        self.executions: list[str] = []

    def spec(self) -> ToolSpec:
        executions = self.executions

        async def _tool(value: str) -> str:
            await asyncio.sleep(0.005)
            executions.append(value)
            return f"counted:{value}"

        return ToolSpec.from_defaults(
            name=self.name,
            type=self.name,
            runtime="server",
            async_fn=_tool,
        )


class _FakeAsyncToolScheduler(BaseToolScheduler):
    """Async server scheduler: queues calls; tests complete them later."""

    def __init__(self) -> None:
        self.pending: dict[str, tuple[ToolExecutionRequest, str]] = {}
        self.completed: int = 0

    @property
    def is_async(self) -> bool:
        return True

    async def execute(
        self,
        request: ToolExecutionRequest,
        state_ctx: Any = None,
        interceptors: Any = None,
    ) -> ToolExecutionResponse:
        del request, state_ctx, interceptors
        raise NotImplementedError

    async def async_execute(
        self,
        request: ToolExecutionRequest,
        state_ctx: Any = None,
        interceptors: Any = None,
    ) -> str:
        del state_ctx, interceptors
        handle = f"handle-{len(self.pending) + 1}"
        self.pending[request.tool_id] = (request, handle)
        return handle

    async def cancel(
        self,
        request: ToolExecutionRequest,
        task_id: str | None = None,
    ) -> bool:
        del request, task_id
        return False

    async def complete_pending(self) -> list[ToolExecutionResponse]:
        responses: list[ToolExecutionResponse] = []
        for tool_id in list(self.pending):
            request, _ = self.pending.pop(tool_id)
            responses.append(await execute_tool_request(request))
        self.completed += len(responses)
        return responses


def _request(
    *,
    token_budget: int | None = None,
    tools: list[ToolSpec] | None = None,
) -> ResolvedChatRequest:
    return ResolvedChatRequest(
        messages=[ChatMessage(role=MessageRole.USER, content="run the tool")],
        system=ResolvedSystemConfig(prompt="test"),
        tool_config=ResolvedToolConfig(tools=tools or []),
        citation=CitationConfig(enabled=False),
        token_budget=token_budget,
    )


def _terminal_delta(events: list[Any]) -> RawMessageDeltaEvent | None:
    deltas = [
        event
        for event in events
        if isinstance(event, RawMessageDeltaEvent)
        and event.delta is not None
        and event.delta.stop_reason is not None
    ]
    return deltas[-1] if deltas else None


def _tool_block_counts(events: list[Any]) -> tuple[int, int]:
    use_starts = [
        event
        for event in events
        if isinstance(event, RawContentBlockStartEvent)
        and isinstance(event.content_block, ToolUseBlock)
    ]
    result_starts = [
        event
        for event in events
        if isinstance(event, RawContentBlockStartEvent)
        and isinstance(event.content_block, ToolResultBlock)
    ]
    return len(use_starts), len(result_starts)


async def _run_loop_engine(
    request: ResolvedChatRequest,
    recorder: _RecordedUsageLLM,
    *,
    token_budget: int | None = None,
    tool_scheduler: BaseToolScheduler | None = None,
) -> list[Any]:
    engine = ChatLoopEngine(
        llm_component=_llm_component(recorder),
        request_interceptors=[],
        response_interceptors=[],
        max_iterations=6,
        token_budget=token_budget,
        tool_scheduler=tool_scheduler or LocalToolScheduler(),
    )
    execution = await engine.run(request)
    events = [event async for event in execution.events]
    await execution.final_state_task
    return events


async def _drain_channel(channel: LocalEventChannel) -> list[Any]:
    await channel.close()
    return [event async for event in channel.stream()]


def _checkpoint_from_state(
    state: Any, responses: list[ToolExecutionResponse]
) -> AsyncChatCheckpoint:
    # The real ResumableChatRunner appends completed tool messages to the
    # serialized request before rebuilding the resume checkpoint.
    resumed_request = state.input.request.model_copy(deep=True)
    resumed_request.messages = [
        *resumed_request.messages,
        *(response.tool_message for response in responses),
    ]
    return AsyncChatCheckpoint(
        checkpoint=state.output.pause_type,
        input=ChatInputState(
            request=resumed_request,
            context_stack=state.input.context_stack,
        ),
        iteration=state.runtime.iteration,
        next_block_count=state.runtime.next_block_count,
        payload=IterationCheckpointPayload(
            model_id=state.runtime.model_id,
            pending_async_tools=state.output.pending_async_tools,
            tool_responses=responses,
            pending_external_tool_calls=state.output.pending_external_tool_calls,
            total_input_tokens=state.runtime.total_input_tokens,
            total_output_tokens=state.runtime.total_output_tokens,
            has_input_usage=state.runtime.has_input_usage,
            has_output_usage=state.runtime.has_output_usage,
        ),
        original_input=state.original_input,
        runtime_cache=state.runtime.cache,
        runtime=state.runtime,
    )


# ---------------------------------------------------------------------------
# 1. Pure tracker semantics (including missing usage)
# ---------------------------------------------------------------------------


def test_tracker_disabled_when_budget_unset() -> None:
    tracker = TokenBudgetTracker(budget=None)
    tracker.record_usage(100, 20)
    assert tracker.budget is None
    assert tracker.exhausted is False
    assert tracker.remaining_tokens is None
    assert tracker.used_tokens == 120
    assert tracker.build_usage() == Usage(input_tokens=100, output_tokens=20)


def test_tracker_stops_at_boundary_and_reports_breakdown() -> None:
    tracker = TokenBudgetTracker(budget=240)
    tracker.record_usage(100, 20)  # 120
    assert tracker.exhausted is False
    assert tracker.remaining_tokens == 120
    tracker.record_usage(100, 20)  # 240 -> reached (>=)
    assert tracker.exhausted is True
    assert tracker.remaining_tokens == 0
    assert tracker.stop_reason_if_exhausted("end_turn") == (
        TOKEN_BUDGET_EXCEEDED_REASON
    )
    usage = tracker.build_usage()
    assert usage.input_tokens == 200
    assert usage.output_tokens == 40


def test_tracker_handles_missing_and_malformed_usage_safely() -> None:
    tracker = TokenBudgetTracker(budget=10)
    # None / missing categories must not raise and must not count.
    tracker.record_usage(None, None)
    tracker.record_message(None)
    message = ChatMessage(role=MessageRole.ASSISTANT, content="no usage")
    tracker.record_message(message)
    assert tracker.used_tokens == 0
    assert tracker.exhausted is False
    usage = tracker.build_usage()
    assert usage.input_tokens is None
    assert usage.output_tokens is None

    # Non-integer / boolean / negative payloads are ignored.
    tracker.record_usage("100", 3.5)
    tracker.record_usage(True, -5)
    assert tracker.used_tokens == 0

    # A single reported category stays representable (other stays unknown).
    partial = TokenBudgetTracker(budget=7)
    partial.record_usage(input_tokens=7)
    assert partial.has_input_usage is True
    assert partial.has_output_usage is False
    assert partial.exhausted is True
    assert partial.build_usage() == Usage(input_tokens=7, output_tokens=None)


def test_normalize_token_budget_treats_non_positive_as_disabled() -> None:
    assert normalize_token_budget(None) is None
    assert normalize_token_budget(0) is None
    assert normalize_token_budget(-3) is None
    assert normalize_token_budget(1) == 1
    assert normalize_token_budget(10_000) == 10_000
    with pytest.raises(TypeError):
        normalize_token_budget("100")  # type: ignore[arg-type]


def test_tracker_restore_from_checkpoint_does_not_double_count() -> None:
    # Simulate resume: persisted cumulative totals from turn 1 (100/20) are
    # restored; turn 2 then adds its own usage once.
    restored = TokenBudgetTracker.from_accounting(
        240,
        input_tokens=100,
        output_tokens=20,
        has_input_usage=True,
        has_output_usage=True,
    )
    restored.record_usage(100, 20)
    assert restored.input_tokens == 200
    assert restored.output_tokens == 40
    assert restored.used_tokens == 240
    assert restored.exhausted is True


# ---------------------------------------------------------------------------
# 2. Configuration wiring (settings -> engines -> request mapper)
# ---------------------------------------------------------------------------


def test_chat_settings_normalize_zero_budget_to_none() -> None:
    assert ChatSettings(token_budget=0).token_budget is None
    assert ChatSettings(token_budget=-1).token_budget is None
    assert ChatSettings(token_budget=None).token_budget is None
    assert ChatSettings(token_budget=1234).token_budget == 1234


def test_build_engines_pass_configured_token_budget(
    injector: MockInjector, monkeypatch: pytest.MonkeyPatch
) -> None:
    from private_gpt.server.chat import chat_service as chat_service_module
    from private_gpt.server.chat.chat_service import ChatService

    injector.bind_settings(
        {"chat": {"engine_mode": "async", "max_iterations": 6, "token_budget": 321}}
    )
    service = injector.get(ChatService)
    service.chat_interceptor_service = MagicMock()
    chain = MagicMock()
    chain.request_interceptors = []
    chain.response_interceptors = []
    chain.tool_interceptors = []
    service.chat_interceptor_service.get_chain.return_value = chain

    captured: dict[str, int | None] = {}

    class FakeAsyncEngine:
        def __init__(self, **kwargs: Any) -> None:
            captured["async"] = kwargs["token_budget"]

    class FakeLoopEngine:
        def __init__(self, **kwargs: Any) -> None:
            captured["loop"] = kwargs["token_budget"]

    class FakeLoopAdapter:
        def __init__(self, engine: Any) -> None:
            self._engine = engine

    monkeypatch.setattr(chat_service_module, "AsyncChatEngine", FakeAsyncEngine)
    monkeypatch.setattr(chat_service_module, "ChatLoopEngine", FakeLoopEngine)
    monkeypatch.setattr(chat_service_module, "LoopChatEngineAdapter", FakeLoopAdapter)

    service.build_async_engine()
    service.build_loop_engine()
    assert captured == {"async": 321, "loop": 321}


async def test_mapper_carries_request_token_budget(injector: MockInjector) -> None:
    mapper = injector.get(ChatRequestMapper)

    default_body = ChatBody(
        messages=[{"role": "user", "content": "hi"}],
    )
    default_request = await mapper.create_request_from_body(default_body)
    assert default_request.token_budget is None

    budget_body = ChatBody(
        messages=[{"role": "user", "content": "hi"}],
        token_budget=777,
    )
    budget_request = await mapper.create_request_from_body(budget_body)
    assert budget_request.token_budget == 777


# ---------------------------------------------------------------------------
# 3. Sync/streaming ChatLoopEngine: recorded multi-turn interruption point
# ---------------------------------------------------------------------------


def _tool_turn(name: str, *, in_tokens: int, out_tokens: int) -> RecordedTurn:
    return RecordedTurn(
        deltas=[
            ToolSelection(
                tool_id=f"raw-{name}", tool_name=name, tool_kwargs={"value": "x"}
            )
        ],
        input_tokens=in_tokens,
        output_tokens=out_tokens,
    )


async def test_loop_engine_stops_at_budget_boundary_with_usage() -> None:
    tool = _CountingTool()
    recorder = _RecordedUsageLLM(
        [
            _tool_turn(tool.name, in_tokens=100, out_tokens=20),  # 120
            _tool_turn(tool.name, in_tokens=100, out_tokens=20),  # 240 reached
            _tool_turn(tool.name, in_tokens=100, out_tokens=20),  # must not run
            RecordedTurn(deltas=["final"], stop_reason="end_turn"),  # must not run
        ]
    )
    request = _request(token_budget=240, tools=[tool.spec()])

    events = await _run_loop_engine(request, recorder)

    # Interruption point: exactly the two charged tool iterations ran; the
    # third tool turn and the final text turn were never requested.
    assert recorder.call_count == 2
    assert tool.executions == ["x", "x"]

    use_count, result_count = _tool_block_counts(events)
    assert use_count == 2
    assert result_count == 2

    terminal = _terminal_delta(events)
    assert terminal is not None
    assert terminal.delta is not None
    assert terminal.delta.stop_reason == StopReasonEnum.TOKEN_BUDGET_EXCEEDED.value
    assert terminal.usage is not None
    assert terminal.usage.input_tokens == 200
    assert terminal.usage.output_tokens == 40

    # The existing folding protocol (used by the non-streaming /messages
    # path) surfaces the same reason and cumulative used amount.
    folded = await fold(_event_aiter(events))
    assert folded.stop_reason == TOKEN_BUDGET_EXCEEDED_REASON
    assert folded.usage is not None
    assert folded.usage.input_tokens == 200
    assert folded.usage.output_tokens == 40

    # Protocol order: the budget message_delta is followed by message_stop.
    message_types = [event.type for event in events]
    assert message_types[-1] == "message_stop"
    budget_deltas = [
        event
        for event in events
        if isinstance(event, RawMessageDeltaEvent)
        and event.delta is not None
        and event.delta.stop_reason == TOKEN_BUDGET_EXCEEDED_REASON
    ]
    assert len(budget_deltas) == 1


async def _event_aiter(events: list[Any]) -> Any:
    for event in events:
        yield event


async def test_loop_engine_without_budget_runs_full_recorded_script() -> None:
    tool = _CountingTool()
    recorder = _RecordedUsageLLM(
        [
            _tool_turn(tool.name, in_tokens=100, out_tokens=20),
            _tool_turn(tool.name, in_tokens=100, out_tokens=20),
            RecordedTurn(
                deltas=["all done"],
                input_tokens=50,
                output_tokens=10,
                stop_reason="end_turn",
            ),
        ]
    )
    # Engine default budget is None and the request carries no override.
    request = _request(tools=[tool.spec()])

    events = await _run_loop_engine(request, recorder)

    assert recorder.call_count == 3
    assert tool.executions == ["x", "x"]
    terminal = _terminal_delta(events)
    assert terminal is not None
    assert terminal.delta is not None
    assert terminal.delta.stop_reason == "end_turn"
    assert terminal.usage is not None
    # Uniform cumulative accumulation across all three iterations.
    assert terminal.usage.input_tokens == 250
    assert terminal.usage.output_tokens == 50
    assert not any(
        isinstance(event, RawMessageDeltaEvent)
        and event.delta is not None
        and event.delta.stop_reason == TOKEN_BUDGET_EXCEEDED_REASON
        for event in events
    )


async def test_loop_engine_missing_usage_is_safe_and_never_blocks() -> None:
    tool = _CountingTool()
    # Recorded stream with no usage frames at all; budget is tiny but the
    # model never reports usage, so accounting stays unknown/zero and the
    # turn completes with the legacy behavior.
    recorder = _RecordedUsageLLM(
        [
            RecordedTurn(
                deltas=[
                    ToolSelection(
                        tool_id="r1", tool_name=tool.name, tool_kwargs={"value": "x"}
                    )
                ]
            ),
            RecordedTurn(
                deltas=[
                    ToolSelection(
                        tool_id="r2", tool_name=tool.name, tool_kwargs={"value": "x"}
                    )
                ]
            ),
            RecordedTurn(deltas=["final"], stop_reason="end_turn"),
        ]
    )
    request = _request(token_budget=10, tools=[tool.spec()])

    events = await _run_loop_engine(request, recorder)

    assert recorder.call_count == 3
    assert tool.executions == ["x", "x"]
    terminal = _terminal_delta(events)
    assert terminal is not None
    assert terminal.delta is not None
    assert terminal.delta.stop_reason == "end_turn"
    assert terminal.usage is not None
    assert terminal.usage.input_tokens is None
    assert terminal.usage.output_tokens is None


# ---------------------------------------------------------------------------
# 4. AsyncChatEngine in-process gate (default production engine)
# ---------------------------------------------------------------------------


async def test_async_engine_execute_gate_emits_budget_stop() -> None:
    tool_name = "budget_tool"
    tool_spec = _server_tool_spec(tool_name)
    recorder = _RecordedUsageLLM(
        [
            _tool_turn(tool_name, in_tokens=100, out_tokens=20),
            _tool_turn(tool_name, in_tokens=100, out_tokens=20),
            RecordedTurn(deltas=["must-not-run"], stop_reason="end_turn"),
        ]
    )
    engine = AsyncChatEngine(
        llm_component=_llm_component(recorder),
        chat_scheduler=MagicMock(),
        request_interceptors=[],
        response_interceptors=[],
        max_iterations=6,
        token_budget=240,
        tool_scheduler=LocalToolScheduler(),
    )
    channel = LocalEventChannel()
    state = await engine.execute(_request(tools=[tool_spec]), channel=channel)
    events = await _drain_channel(channel)

    assert recorder.call_count == 2
    assert state.output.status == ChatStatus.COMPLETED
    assert state.output.stop_reason == TOKEN_BUDGET_EXCEEDED_REASON
    assert state.runtime.total_input_tokens == 200
    assert state.runtime.total_output_tokens == 40
    assert state.runtime.token_budget == 240

    terminal = _terminal_delta(events)
    assert terminal is not None
    assert terminal.usage is not None
    assert terminal.usage.input_tokens == 200
    assert terminal.usage.output_tokens == 40


# ---------------------------------------------------------------------------
# 5. Resumable async execution: pause at async tools, resume, no double billing
# ---------------------------------------------------------------------------


async def test_async_resume_across_tool_checkpoints_accumulates_once() -> None:
    tool_name = "budget_async_tool"
    tool_spec = _server_tool_spec(tool_name)
    scheduler = _FakeAsyncToolScheduler()
    recorder = _RecordedUsageLLM(
        [
            _tool_turn(
                tool_name, in_tokens=100, out_tokens=20
            ),  # turn 1 -> WAITING (async tool)
            _tool_turn(
                tool_name, in_tokens=100, out_tokens=20
            ),  # turn 2 -> WAITING after resume
            RecordedTurn(deltas=["must-not-run"], stop_reason="end_turn"),
        ]
    )
    engine = AsyncChatEngine(
        llm_component=_llm_component(recorder),
        chat_scheduler=MagicMock(),
        request_interceptors=[],
        response_interceptors=[],
        max_iterations=6,
        token_budget=240,
        tool_scheduler=scheduler,
    )

    all_events: list[Any] = []

    # --- Start: turn 1 pauses for the async server tool -------------------
    channel1 = LocalEventChannel()
    state1 = await engine.execute(
        _request(token_budget=240, tools=[tool_spec]), channel=channel1
    )
    all_events.extend(await _drain_channel(channel1))
    assert state1.output.status == ChatStatus.WAITING
    assert state1.output.pause_type == "tools"
    assert state1.runtime.total_input_tokens == 100
    assert state1.runtime.total_output_tokens == 20
    assert len(scheduler.pending) == 1

    responses1 = await scheduler.complete_pending()
    assert len(responses1) == 1

    # --- Resume #1: tool result replayed, turn 2 pauses again -------------
    channel2 = LocalEventChannel()
    state2 = await engine.resume(
        _checkpoint_from_state(state1, responses1), channel=channel2
    )
    all_events.extend(await _drain_channel(channel2))
    assert state2.output.status == ChatStatus.WAITING
    assert state2.runtime.total_input_tokens == 200
    assert state2.runtime.total_output_tokens == 40
    assert len(scheduler.pending) == 1

    responses2 = await scheduler.complete_pending()
    assert len(responses2) == 1

    # --- Resume #2: cumulative 240 reaches budget -> close, no turn 3 -----
    channel3 = LocalEventChannel()
    final_state = await engine.resume(
        _checkpoint_from_state(state2, responses2), channel=channel3
    )
    all_events.extend(await _drain_channel(channel3))

    assert recorder.call_count == 2
    assert scheduler.completed == 2
    assert final_state.output.status == ChatStatus.COMPLETED
    assert final_state.output.stop_reason == TOKEN_BUDGET_EXCEEDED_REASON
    # Exactly the two recorded turns billed once each. A double count from
    # re-deriving usage out of materialized history would show 400/80+.
    assert final_state.runtime.total_input_tokens == 200
    assert final_state.runtime.total_output_tokens == 40

    terminal = _terminal_delta(all_events)
    assert terminal is not None
    assert terminal.delta is not None
    assert terminal.delta.stop_reason == TOKEN_BUDGET_EXCEEDED_REASON
    assert terminal.usage is not None
    assert terminal.usage.input_tokens == 200
    assert terminal.usage.output_tokens == 40

    use_count, result_count = _tool_block_counts(all_events)
    assert use_count == 2
    assert result_count == 2


# ---------------------------------------------------------------------------
# 6. Runner-level round-trip through checkpoint store + event broker
# ---------------------------------------------------------------------------


def _build_runner(
    store: InMemoryChatCheckpointStore,
    broker: InMemoryEngineEventBroker,
) -> ResumableChatRunner:
    checkpoint_factory = MagicMock()
    checkpoint_factory.get.return_value = store
    event_factory = MagicMock()
    event_factory.get.return_value = broker
    chat_scheduler = MagicMock()
    chat_scheduler.tool_timeout = AsyncMock()
    chat_scheduler.resume = AsyncMock()
    chat_scheduler.cancel_tool_timeout = AsyncMock()
    chat_scheduler.cancel = AsyncMock(return_value=True)
    scheduler_factory = MagicMock()
    scheduler_factory.get.return_value = chat_scheduler
    tool_scheduler_factory = MagicMock()
    tool_scheduler_factory.get.return_value = MagicMock()
    return ResumableChatRunner(
        settings=unsafe_typed_settings,
        checkpoint_store_factory=checkpoint_factory,
        event_broker_factory=event_factory,
        scheduler_factory=scheduler_factory,
        tool_scheduler_factory=tool_scheduler_factory,
    )


async def test_runner_resume_roundtrip_carries_budget_and_usage() -> None:
    tool_name = "budget_runner_tool"
    tool_spec = _server_tool_spec(tool_name)
    worker = _FakeAsyncToolScheduler()
    recorder = _RecordedUsageLLM(
        [
            _tool_turn(
                tool_name, in_tokens=100, out_tokens=20
            ),  # 120 == budget -> gate after resume
            RecordedTurn(deltas=["must-not-run"], stop_reason="end_turn"),
        ]
    )
    engine = AsyncChatEngine(
        llm_component=_llm_component(recorder),
        chat_scheduler=MagicMock(),
        request_interceptors=[],
        response_interceptors=[],
        max_iterations=6,
        tool_scheduler=worker,
    )
    store = InMemoryChatCheckpointStore()
    broker = InMemoryEngineEventBroker()
    runner = _build_runner(store, broker)

    execution_id = "budget-runner-execution"
    request = _request(token_budget=120, tools=[tool_spec])
    await runner.start(
        engine=engine,
        execution_id=execution_id,
        request_data=request.model_dump(mode="json"),
        stream_type="chat_completion",
        metadata={},
    )

    saved = await store.load(execution_id)
    assert saved is not None
    # Budget and cumulative usage are persisted in runtime state.
    assert saved.runtime_data is not None
    assert saved.runtime_data["token_budget"] == 120
    assert saved.runtime_data["total_input_tokens"] == 100
    assert saved.runtime_data["total_output_tokens"] == 20
    assert saved.checkpoint_payload.total_input_tokens == 100
    pending_tool_id = next(iter(saved.checkpoint_payload.pending_async_tools))

    # Simulate the tool worker callback with a valid result envelope.
    tool_result = ToolExecutionResponse(
        tool_name=tool_name,
        tool_id=pending_tool_id,
        result_content=[],
        tool_message={
            "role": "tool",
            "content": "runner-tool-result",
            "additional_kwargs": {"tool_call_id": pending_tool_id},
        },
    )
    await runner.callback(
        execution_id=execution_id,
        tool_id=pending_tool_id,
        result=tool_result.model_dump(mode="json"),
    )

    # The scheduler's resume job is mocked in this harness; drive the runner
    # resume directly (the ARQ/local scheduler would call the same method).
    await runner.resume(
        engine=engine,
        execution_id=execution_id,
        checkpoint_id=saved.checkpoint_id,
    )

    assert recorder.call_count == 1

    broker_events = [event async for event in broker.listen(execution_id)]
    terminal = _terminal_delta(broker_events)
    assert terminal is not None
    assert terminal.delta is not None
    assert terminal.delta.stop_reason == TOKEN_BUDGET_EXCEEDED_REASON
    assert terminal.usage is not None
    assert terminal.usage.input_tokens == 100
    assert terminal.usage.output_tokens == 20

    # Terminal handling cleaned the checkpoint and finished the broker stream.
    assert await store.load(execution_id) is None


# ---------------------------------------------------------------------------
# 7. Full HTTP stack (/v1/messages, non-streaming JSON) through the real app
# ---------------------------------------------------------------------------


async def test_http_messages_reports_budget_stop_and_usage(
    injector: MockInjector,
    async_test_client: AsyncClient,
) -> None:
    recorder = _RecordedUsageLLM(
        [
            RecordedTurn(
                deltas=["This answer already costs more than the budget."],
                input_tokens=100,
                output_tokens=20,
                stop_reason="end_turn",
            )
        ]
    )
    # Mutate the singleton LLMComponent the app resolves per request (the
    # same pattern as tests/server/chat/test_chat_lifecycle_e2e.py).
    llm_component = injector.get(LLMComponent)
    llm_component.get_llm = MagicMock(return_value=recorder.llm)

    body = ChatBody(
        messages=[{"role": "user", "content": "hello"}],
        token_budget=50,
    )
    response = await async_test_client.post(
        "/v1/messages", json=body.model_dump(mode="json")
    )
    assert response.status_code == 200, response.text
    payload = response.json()
    assert payload["stop_reason"] == TOKEN_BUDGET_EXCEEDED_REASON
    assert payload["usage"]["input_tokens"] == 100
    assert payload["usage"]["output_tokens"] == 20
    assert recorder.call_count == 1


async def test_http_messages_without_budget_keeps_legacy_stop_reason(
    injector: MockInjector,
    async_test_client: AsyncClient,
) -> None:
    recorder = _RecordedUsageLLM(
        [
            RecordedTurn(
                deltas=["ordinary answer"],
                input_tokens=10,
                output_tokens=5,
                stop_reason="end_turn",
            )
        ]
    )
    llm_component = injector.get(LLMComponent)
    llm_component.get_llm = MagicMock(return_value=recorder.llm)

    body = ChatBody(messages=[{"role": "user", "content": "hello"}])
    response = await async_test_client.post(
        "/v1/messages", json=body.model_dump(mode="json")
    )
    assert response.status_code == 200, response.text
    payload = response.json()
    assert payload["stop_reason"] == "end_turn"
    assert payload["usage"]["input_tokens"] == 10
    assert payload["usage"]["output_tokens"] == 5
    assert recorder.call_count == 1


async def test_http_streaming_sse_emits_budget_stop_and_usage(
    injector: MockInjector,
    async_test_client: AsyncClient,
) -> None:
    recorder = _RecordedUsageLLM(
        [
            RecordedTurn(
                deltas=["streamed answer"],
                input_tokens=40,
                output_tokens=10,
                stop_reason="end_turn",
            )
        ]
    )
    llm_component = injector.get(LLMComponent)
    llm_component.get_llm = MagicMock(return_value=recorder.llm)

    body = ChatBody(
        messages=[{"role": "user", "content": "hello"}],
        stream=True,
        token_budget=30,
    )
    response = await async_test_client.post(
        "/v1/messages", json=body.model_dump(mode="json")
    )
    assert response.status_code == 200, response.text
    assert response.headers["content-type"].startswith("text/event-stream")
    # SSE frames carry the new stop reason and the cumulative used amounts.
    assert '"stop_reason":"token_budget_exceeded"' in response.text
    assert '"input_tokens":40' in response.text
    assert '"output_tokens":10' in response.text
    assert "event: message_stop" in response.text
    assert recorder.call_count == 1
