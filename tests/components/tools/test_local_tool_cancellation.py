"""Cooperative cancellation and in-flight tracking for the local tool scheduler.

The local scheduler must behave like the Celery scheduler at the contract
level: async calls return a handle, completion fires the request's result
hooks, and cancellation targets a single call without touching its
neighbours. A *blockable* simulated tool drives every test — it parks on an
:class:`asyncio.Event` until the test releases it, so the call is genuinely
in flight (and genuinely cancellable) rather than mocked away.
"""

from __future__ import annotations

import asyncio
from typing import Any

import pytest

from private_gpt.components.chat.models.chat_config_models import ToolSpec
from private_gpt.components.engines.chat.models.execution_hooks import (
    ExecutionHooks,
    ToolExecutionHook,
)
from private_gpt.components.tools.remote_execution import (
    ToolExecutionRequest,
    ToolExecutionResponse,
)
from private_gpt.components.tools.tool_execution_outcome import (
    ToolExecutionFailure,
    ToolExecutionSuccess,
)
from private_gpt.components.tools.tool_scheduler import (
    LocalToolScheduler,
    ToolCallStatus,
)
from private_gpt.events.models import TextBlock


class BlockableTool:
    """Simulated tool that blocks until released or observes cancellation."""

    def __init__(self) -> None:
        self.started = asyncio.Event()
        self._release = asyncio.Event()

    def release(self) -> None:
        self._release.set()

    async def run(self, command: str) -> str:
        self.started.set()
        # Wake periodically so a cooperative tool can notice cancellation
        # even when no one ever calls ``release``.
        while not self._release.is_set():
            try:
                await asyncio.wait_for(self._release.wait(), timeout=0.01)
            except TimeoutError:
                continue
        if asyncio.current_task().cancelling():
            raise asyncio.CancelledError
        return f"ran {command}"


def _spec(tool: BlockableTool) -> ToolSpec:
    return ToolSpec.from_defaults(
        name="bash",
        type="bash_v1",
        runtime="server",
        input_schema={
            "type": "object",
            "properties": {"command": {"type": "string"}},
            "required": ["command"],
        },
        async_fn=tool.run,
    )


def _request(
    tool: BlockableTool,
    *,
    tool_id: str = "tool-1",
    correlation_id: str = "msg-1",
    hooks: ExecutionHooks | None = None,
) -> ToolExecutionRequest:
    return ToolExecutionRequest(
        tool_id=tool_id,
        tool_name="bash",
        tool_kwargs={"command": "ls"},
        tool_spec=_spec(tool),
        context={"correlation_id": correlation_id},
        hooks=hooks or ExecutionHooks(),
    )


async def _wait_started(tool: BlockableTool) -> None:
    async with asyncio.timeout(2):
        await tool.started.wait()


def _scheduler() -> LocalToolScheduler:
    # Explicit background mode; the constructor default stays inline so the
    # legacy loop engine and standalone engine usage are unchanged.
    return LocalToolScheduler(async_mode=True)


# A module-level hook (referenced by import path in ToolExecutionHook) that
# records every completion it observes.
_RECORDING_HOOKS: list[tuple[ToolExecutionRequest, ToolExecutionResponse]] = []


async def _recording_hook(
    *,
    request: ToolExecutionRequest,
    response: ToolExecutionResponse,
) -> None:
    _RECORDING_HOOKS.append((request, response))


def _recording_hook_spec() -> ToolExecutionHook:
    return ToolExecutionHook(
        callable_path=(
            "tests.components.tools.test_local_tool_cancellation:_recording_hook"
        )
    )


# ---------------------------------------------------------------------------
# Normal completion
# ---------------------------------------------------------------------------


@pytest.mark.anyio
async def test_async_execute_completes_and_fires_result_hook() -> None:
    tool = BlockableTool()
    request = _request(
        tool,
        hooks=ExecutionHooks(tool_result=[_recording_hook_spec()]),
    )
    _RECORDING_HOOKS.clear()
    scheduler = _scheduler()

    task_id = await scheduler.async_execute(request)
    assert task_id == "msg-1:tool-1"
    assert scheduler.get_call_status(task_id) is ToolCallStatus.PENDING
    assert scheduler.in_flight_count() == 1

    await _wait_started(tool)
    tool.release()

    # Let the background task run to completion and invoke the hook.
    async with asyncio.timeout(2):
        while scheduler.get_call_status(task_id) is ToolCallStatus.PENDING:
            await asyncio.sleep(0.01)

    assert scheduler.get_call_status(task_id) is ToolCallStatus.COMPLETED
    response = scheduler._calls[task_id].response
    assert isinstance(response, ToolExecutionResponse)
    assert isinstance(response.outcome, ToolExecutionSuccess)
    assert response.result_content == [TextBlock(text="ran ls")]
    assert len(_RECORDING_HOOKS) == 1
    assert _RECORDING_HOOKS[0][0] is request
    assert _RECORDING_HOOKS[0][1] is response


@pytest.mark.anyio
async def test_async_tool_failure_is_marked_failed_and_still_hooks() -> None:
    async def explode(**kwargs: Any) -> str:
        raise RuntimeError("tool blew up")

    spec = ToolSpec.from_defaults(
        name="bash",
        type="bash_v1",
        runtime="server",
        input_schema={"type": "object", "properties": {}},
        async_fn=explode,
    )
    request = ToolExecutionRequest(
        tool_id="tool-err",
        tool_name="bash",
        tool_kwargs={},
        tool_spec=spec,
        context={"correlation_id": "msg-err"},
        hooks=ExecutionHooks(tool_result=[_recording_hook_spec()]),
    )
    _RECORDING_HOOKS.clear()
    scheduler = _scheduler()
    task_id = await scheduler.async_execute(request)

    async with asyncio.timeout(2):
        while scheduler.get_call_status(task_id) is ToolCallStatus.PENDING:
            await asyncio.sleep(0.01)

    assert scheduler.get_call_status(task_id) is ToolCallStatus.FAILED
    response = scheduler._calls[task_id].response
    assert isinstance(response.outcome, ToolExecutionFailure)
    assert response.outcome.error.message == "tool blew up"
    # Failures still complete the chat exactly once, with an error result.
    assert len(_RECORDING_HOOKS) == 1


# ---------------------------------------------------------------------------
# Cancellation
# ---------------------------------------------------------------------------


@pytest.mark.anyio
async def test_cancel_task_signals_only_the_targeted_call() -> None:
    tool_a = BlockableTool()
    tool_b = BlockableTool()
    scheduler = _scheduler()

    id_a = await scheduler.async_execute(
        _request(tool_a, tool_id="tool-a", correlation_id="msg")
    )
    id_b = await scheduler.async_execute(
        _request(tool_b, tool_id="tool-b", correlation_id="msg")
    )
    await _wait_started(tool_a)
    await _wait_started(tool_b)
    assert scheduler.in_flight_count() == 2

    cancelled = await scheduler.cancel_task(id_a)

    assert cancelled is True
    assert scheduler.get_call_status(id_a) is ToolCallStatus.CANCELLED
    # The neighbour is untouched and still running.
    assert scheduler.get_call_status(id_b) is ToolCallStatus.PENDING
    assert scheduler.in_flight_count() == 1

    # Releasing the neighbour lets it finish normally.
    tool_b.release()
    async with asyncio.timeout(2):
        while scheduler.get_call_status(id_b) is ToolCallStatus.PENDING:
            await asyncio.sleep(0.01)
    assert scheduler.get_call_status(id_b) is ToolCallStatus.COMPLETED


@pytest.mark.anyio
async def test_cancelled_call_never_runs_result_hooks() -> None:
    tool = BlockableTool()
    request = _request(
        tool,
        hooks=ExecutionHooks(tool_result=[_recording_hook_spec()]),
    )
    _RECORDING_HOOKS.clear()
    scheduler = _scheduler()
    task_id = await scheduler.async_execute(request)
    await _wait_started(tool)

    assert await scheduler.cancel_task(task_id) is True
    # The tool finishes its blocking wait afterwards: a classic late result.
    tool.release()

    # Give the cancelled task plenty of scheduling room to prove it stays
    # silent instead of completing the chat.
    await asyncio.sleep(0.1)

    assert scheduler.get_call_status(task_id) is ToolCallStatus.CANCELLED
    assert _RECORDING_HOOKS == []


@pytest.mark.anyio
async def test_late_result_after_cancel_is_discarded_not_recompleted() -> None:
    tool = BlockableTool()
    request = _request(
        tool,
        hooks=ExecutionHooks(tool_result=[_recording_hook_spec()]),
    )
    _RECORDING_HOOKS.clear()
    scheduler = _scheduler()
    task_id = await scheduler.async_execute(request)
    await _wait_started(tool)

    await scheduler.cancel_task(task_id)
    # Releasing before the cancelled task has fully unwound races the cancel
    # against completion; either ordering must leave the call CANCELLED with
    # no hook invocation and no re-completion.
    tool.release()
    await asyncio.sleep(0.1)

    status = scheduler.get_call_status(task_id)
    assert status is ToolCallStatus.CANCELLED
    assert _RECORDING_HOOKS == []
    # Idempotent: cancelling again reports the call as no longer cancellable.
    assert await scheduler.cancel_task(task_id) is False


@pytest.mark.anyio
async def test_cancel_unknown_or_terminal_call_returns_false() -> None:
    scheduler = _scheduler()
    assert await scheduler.cancel_task("never-existed") is False

    tool = BlockableTool()
    task_id = await scheduler.async_execute(_request(tool))
    await _wait_started(tool)
    tool.release()
    async with asyncio.timeout(2):
        while scheduler.get_call_status(task_id) is ToolCallStatus.PENDING:
            await asyncio.sleep(0.01)

    assert await scheduler.cancel_task(task_id) is False


@pytest.mark.anyio
async def test_cancel_via_request_uses_same_task_id() -> None:
    tool = BlockableTool()
    scheduler = _scheduler()
    request = _request(tool, tool_id="tool-x", correlation_id="msg-x")
    task_id = await scheduler.async_execute(request)
    await _wait_started(tool)

    assert await scheduler.cancel(request) is True
    assert scheduler.get_call_status(task_id) is ToolCallStatus.CANCELLED


# ---------------------------------------------------------------------------
# Concurrency isolation
# ---------------------------------------------------------------------------


@pytest.mark.anyio
async def test_concurrent_calls_are_tracked_independently() -> None:
    tools = [BlockableTool() for _ in range(3)]
    scheduler = _scheduler()
    task_ids = []
    for index, tool in enumerate(tools):
        task_ids.append(
            await scheduler.async_execute(
                _request(
                    tool,
                    tool_id=f"tool-{index}",
                    correlation_id="msg-concurrent",
                )
            )
        )
    for tool in tools:
        await _wait_started(tool)
    assert scheduler.in_flight_count() == 3
    assert task_ids == [
        "msg-concurrent:tool-0",
        "msg-concurrent:tool-1",
        "msg-concurrent:tool-2",
    ]

    # Finish them out of order; each lands in its own registry slot.
    tools[2].release()
    tools[0].release()
    async with asyncio.timeout(2):
        while scheduler.in_flight_count() != 1:
            await asyncio.sleep(0.01)
    assert scheduler.get_call_status(task_ids[1]) is ToolCallStatus.PENDING
    assert scheduler.get_call_status(task_ids[0]) is ToolCallStatus.COMPLETED
    assert scheduler.get_call_status(task_ids[2]) is ToolCallStatus.COMPLETED

    tools[1].release()
    async with asyncio.timeout(2):
        while scheduler.in_flight_count():
            await asyncio.sleep(0.01)
    assert all(
        scheduler.get_call_status(task_id) is ToolCallStatus.COMPLETED
        for task_id in task_ids
    )


@pytest.mark.anyio
async def test_duplicate_in_flight_task_id_is_rejected() -> None:
    first = BlockableTool()
    second = BlockableTool()
    scheduler = _scheduler()
    await scheduler.async_execute(_request(first, tool_id="dup", correlation_id="msg"))
    await _wait_started(first)

    with pytest.raises(RuntimeError, match="already in flight"):
        await scheduler.async_execute(
            _request(second, tool_id="dup", correlation_id="msg")
        )
    # The rejected call never started and never registered.
    assert not second.started.is_set()
    assert scheduler.in_flight_count() == 1


# ---------------------------------------------------------------------------
# Blocking execute keeps its inline contract and is cancellable
# ---------------------------------------------------------------------------


@pytest.mark.anyio
async def test_blocking_execute_returns_response_and_clears_registry() -> None:
    tool = BlockableTool()
    scheduler = _scheduler()

    async def _drive() -> ToolExecutionResponse:
        return await scheduler.execute(_request(tool, correlation_id="msg-sync"))

    drive = asyncio.create_task(_drive())
    await _wait_started(tool)
    task_id = "msg-sync:tool-1"
    assert scheduler.get_call_status(task_id) is ToolCallStatus.PENDING

    tool.release()
    response = await asyncio.wait_for(drive, timeout=2)
    assert isinstance(response.outcome, ToolExecutionSuccess)
    # Blocking entries are removed when the call returns.
    assert scheduler.get_call_status(task_id) is None
    assert scheduler.in_flight_count() == 0


@pytest.mark.anyio
async def test_blocking_execute_is_cooperatively_cancellable() -> None:
    tool = BlockableTool()
    scheduler = _scheduler()
    task_id = "msg-sync:tool-1"

    async def _drive() -> ToolExecutionResponse:
        return await scheduler.execute(_request(tool, correlation_id="msg-sync"))

    drive = asyncio.create_task(_drive())
    await _wait_started(tool)

    cancelled = await scheduler.cancel_task(task_id)
    assert cancelled is True
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(drive, timeout=2)
    assert scheduler.get_call_status(task_id) is None


@pytest.mark.anyio
async def test_inline_default_scheduler_runs_tools_synchronously() -> None:
    # The default constructor must preserve the legacy inline behaviour used
    # by the loop engine and standalone engine tests.
    scheduler = LocalToolScheduler()
    assert scheduler.is_async is False
    tool = BlockableTool()

    async def _drive() -> ToolExecutionResponse:
        return await scheduler.execute(_request(tool, correlation_id="msg-inline"))

    drive = asyncio.create_task(_drive())
    await _wait_started(tool)
    tool.release()
    response = await asyncio.wait_for(drive, timeout=2)
    assert isinstance(response.outcome, ToolExecutionSuccess)


# ---------------------------------------------------------------------------
# Registry cleanup
# ---------------------------------------------------------------------------


@pytest.mark.anyio
async def test_discard_call_removes_only_finished_entries() -> None:
    running_tool = BlockableTool()
    done_tool = BlockableTool()
    scheduler = _scheduler()

    running_id = await scheduler.async_execute(
        _request(running_tool, tool_id="running", correlation_id="msg")
    )
    done_id = await scheduler.async_execute(
        _request(done_tool, tool_id="done", correlation_id="msg")
    )
    await _wait_started(running_tool)
    await _wait_started(done_tool)
    done_tool.release()
    async with asyncio.timeout(2):
        while scheduler.get_call_status(done_id) is ToolCallStatus.PENDING:
            await asyncio.sleep(0.01)

    # Pending calls cannot be discarded.
    assert scheduler.discard_call(running_id) is False
    assert scheduler.get_call_status(running_id) is ToolCallStatus.PENDING
    # Terminal entries are released.
    assert scheduler.discard_call(done_id) is True
    assert scheduler.get_call_status(done_id) is None
    assert scheduler.discard_call("unknown") is False

    await scheduler.cancel_task(running_id)


# ---------------------------------------------------------------------------
# State distinction and hook idempotency
# ---------------------------------------------------------------------------


@pytest.mark.anyio
async def test_terminal_states_are_distinct_and_observable() -> None:
    scheduler = _scheduler()

    ok_tool = BlockableTool()

    async def _explode(**kwargs: Any) -> str:
        raise RuntimeError("nope")

    bad_spec = ToolSpec.from_defaults(
        name="bash",
        type="bash_v1",
        runtime="server",
        input_schema={"type": "object", "properties": {}},
        async_fn=_explode,
    )
    bad_request = ToolExecutionRequest(
        tool_id="bad",
        tool_name="bash",
        tool_kwargs={},
        tool_spec=bad_spec,
        context={"correlation_id": "msg-states"},
    )
    cancelled_tool = BlockableTool()

    ok_id = await scheduler.async_execute(
        _request(ok_tool, tool_id="ok", correlation_id="msg-states")
    )
    bad_id = await scheduler.async_execute(bad_request)
    cancelled_id = await scheduler.async_execute(
        _request(cancelled_tool, tool_id="gone", correlation_id="msg-states")
    )
    await _wait_started(ok_tool)
    await _wait_started(cancelled_tool)

    await scheduler.cancel_task(cancelled_id)
    ok_tool.release()
    for task_id in (ok_id, bad_id):
        async with asyncio.timeout(2):
            while scheduler.get_call_status(task_id) is ToolCallStatus.PENDING:
                await asyncio.sleep(0.01)

    assert scheduler.get_call_status(ok_id) is ToolCallStatus.COMPLETED
    assert scheduler.get_call_status(bad_id) is ToolCallStatus.FAILED
    assert scheduler.get_call_status(cancelled_id) is ToolCallStatus.CANCELLED
    assert {status.value for status in ToolCallStatus} == {
        "pending",
        "completed",
        "failed",
        "cancelled",
    }
    assert ToolCallStatus.PENDING.is_terminal is False
    assert all(
        status.is_terminal
        for status in (
            ToolCallStatus.COMPLETED,
            ToolCallStatus.FAILED,
            ToolCallStatus.CANCELLED,
        )
    )


@pytest.mark.anyio
async def test_completion_hook_runs_exactly_once_even_if_tool_lingers() -> None:
    tool = BlockableTool()
    request = _request(
        tool,
        hooks=ExecutionHooks(tool_result=[_recording_hook_spec()]),
    )
    _RECORDING_HOOKS.clear()
    scheduler = _scheduler()
    task_id = await scheduler.async_execute(request)
    await _wait_started(tool)

    tool.release()
    async with asyncio.timeout(2):
        while scheduler.get_call_status(task_id) is ToolCallStatus.PENDING:
            await asyncio.sleep(0.01)

    # The entry remains observable after completion; a second completion path
    # (e.g. a duplicate callback) must find a terminal state and stay silent.
    assert scheduler.get_call_status(task_id) is ToolCallStatus.COMPLETED
    assert await scheduler.cancel_task(task_id) is False
    await asyncio.sleep(0.05)
    assert len(_RECORDING_HOOKS) == 1
