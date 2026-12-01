from __future__ import annotations

import asyncio
import contextlib
import logging
import uuid
from abc import ABC, abstractmethod
from asyncio import CancelledError, to_thread
from collections.abc import Callable
from enum import StrEnum
from typing import TYPE_CHECKING, Any

from celery.exceptions import TimeoutError as CeleryTimeoutError
from injector import Injector, inject, singleton

from private_gpt.celery.dispatch import dispatch_task
from private_gpt.celery.result import wait_for_celery_result
from private_gpt.components.tools.remote_execution import (
    build_error_response,
    execute_tool_request,
    invoke_execution_hook,
    tool_execution_interceptor_paths,
)
from private_gpt.settings.settings import Settings, settings

TOOL_TASK_NAME = "private_gpt.tools.run"

if TYPE_CHECKING:
    from collections.abc import Coroutine

    from private_gpt.components.engines.chat.models.chat_state import ChatState
    from private_gpt.components.tools.remote_execution import (
        ToolExecutionInterceptor,
        ToolExecutionRequest,
        ToolExecutionResponse,
    )

logger = logging.getLogger(__name__)
logger.setLevel(logging.DEBUG if settings().server.debug_mode else logging.INFO)


ToolSchedulerProvider = (
    type["BaseToolScheduler"] | Callable[[Injector], "BaseToolScheduler"]
)
_TOOL_SCHEDULERS: dict[str, ToolSchedulerProvider] = {}


def register_tool_scheduler(mode: str, provider: ToolSchedulerProvider) -> None:
    _TOOL_SCHEDULERS[mode] = provider


class ToolCallStatus(StrEnum):
    """Lifecycle states of a tracked tool call.

    ``PENDING`` covers the whole in-flight window (queued and running); the
    terminal states ``COMPLETED``, ``FAILED`` and ``CANCELLED`` are mutually
    exclusive and never transition back.
    """

    PENDING = "pending"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"

    @property
    def is_terminal(self) -> bool:
        return self is not ToolCallStatus.PENDING


class LocalToolCall:
    """Bookkeeping for one in-process tool call.

    A single :class:`asyncio.Event` carries the cooperative cancellation
    signal. Tools that block on their own primitives can await
    :attr:`cancellation_event` (or poll :meth:`cancelled`) and bail out early;
    the scheduler also cancels the wrapping asyncio task so ordinary awaits
    unwind with :class:`asyncio.CancelledError`.
    """

    def __init__(
        self,
        *,
        task_id: str,
        request: ToolExecutionRequest,
        task: asyncio.Task[ToolExecutionResponse],
    ) -> None:
        self.task_id = task_id
        self.request = request
        self.task = task
        self.status = ToolCallStatus.PENDING
        self.cancellation_event = asyncio.Event()
        self.response: ToolExecutionResponse | None = None

    def cancelled(self) -> bool:
        return self.cancellation_event.is_set()


class BaseToolScheduler(ABC):
    @property
    def is_async(self) -> bool:
        return False

    @abstractmethod
    async def execute(
        self,
        request: ToolExecutionRequest,
        state_ctx: ChatState | None = None,
        interceptors: list[ToolExecutionInterceptor] | None = None,
    ) -> ToolExecutionResponse: ...

    async def async_execute(
        self,
        request: ToolExecutionRequest,
        state_ctx: ChatState | None = None,
        interceptors: list[ToolExecutionInterceptor] | None = None,
    ) -> str:
        del request, state_ctx, interceptors
        raise NotImplementedError

    @abstractmethod
    async def cancel(
        self,
        request: ToolExecutionRequest,
        task_id: str | None = None,
    ) -> bool: ...

    async def cancel_task(self, task_id: str) -> bool:
        del task_id
        return False

    def discard_call(self, task_id: str) -> bool:
        """Release bookkeeping for a finished call (no-op for remote schedulers)."""
        del task_id
        return False

    async def complete(
        self,
        request: ToolExecutionRequest,
        response: ToolExecutionResponse,
    ) -> None:
        for hook in request.hooks.tool_result:
            await invoke_execution_hook(hook, request, response)


@singleton
class LocalToolScheduler(BaseToolScheduler):
    """Execute tools in-process (no worker dispatch).

    Besides blocking :meth:`execute`, the scheduler mirrors the Celery worker
    flow with :meth:`async_execute`: calls run as tracked background tasks and
    their completion fires the request's ``tool_result`` hooks, which resumes
    the waiting chat through the local chat execution scheduler.

    Every call is registered in :attr:`_calls` for its whole lifetime, so
    cancellation can target a single call and a result arriving after
    cancellation (or after completion) can be identified and discarded instead
    of completing the chat or running result hooks a second time.
    """

    def __init__(self, async_mode: bool = False) -> None:
        # Local calls can run either inline (blocking) or as tracked
        # background tasks. The factory enables background execution only
        # when scheduler.tools.local_async_tools is set; the default inline
        # mode preserves the loop engine and standalone engine behaviour.
        self._async_mode = async_mode
        self._calls: dict[str, LocalToolCall] = {}
        self._background_tasks: set[asyncio.Task[Any]] = set()

    @property
    def is_async(self) -> bool:
        return self._async_mode

    # ------------------------------------------------------------------
    # Blocking execution
    # ------------------------------------------------------------------
    async def execute(
        self,
        request: ToolExecutionRequest,
        state_ctx: ChatState | None = None,
        interceptors: list[ToolExecutionInterceptor] | None = None,
    ) -> ToolExecutionResponse:
        # Track blocking calls too, so a chat-level cancel reaching
        # ``cancel_task`` cooperatively signals and unwinds the in-flight call.
        # The entry lives exactly as long as the blocking call; background
        # calls own their entry's lifecycle from the task itself.
        task_id = self._task_id_for(request)
        call = LocalToolCall(
            task_id=task_id,
            request=request,
            task=asyncio.current_task(),  # type: ignore[arg-type]
        )
        self._register(task_id, call)
        try:
            return await self._run_tool(request, call, state_ctx, interceptors)
        finally:
            self._calls.pop(task_id, None)

    # ------------------------------------------------------------------
    # Async (background) execution, Celery-compatible contract
    # ------------------------------------------------------------------
    async def async_execute(
        self,
        request: ToolExecutionRequest,
        state_ctx: ChatState | None = None,
        interceptors: list[ToolExecutionInterceptor] | None = None,
    ) -> str:
        task_id = self._task_id_for(request)
        if task_id in self._calls:
            raise RuntimeError(
                f"Tool call already in flight task_id={task_id} tool_id="
                f"{request.tool_id}"
            )
        task = asyncio.create_task(
            self._run_background(task_id, request, state_ctx, interceptors),
            name=f"local_tool_{task_id}",
        )
        self._background_tasks.add(task)
        task.add_done_callback(self._background_tasks.discard)
        self._register(
            task_id, LocalToolCall(task_id=task_id, request=request, task=task)
        )
        logger.debug(
            "Local async tool dispatched task_id=%s tool_id=%s tool_name=%s",
            task_id,
            request.tool_id,
            request.tool_name,
        )
        return task_id

    # ------------------------------------------------------------------
    # Cancellation
    # ------------------------------------------------------------------
    async def cancel(
        self,
        request: ToolExecutionRequest,
        task_id: str | None = None,
    ) -> bool:
        target = task_id or self._task_id_for(request)
        return await self.cancel_task(target)

    async def cancel_task(self, task_id: str) -> bool:
        """Cooperatively cancel one in-flight call.

        Returns ``True`` when the call existed and was still pending, matching
        the Celery scheduler's "revoke accepted" semantics. Cancelling an
        unknown or already terminal call returns ``False``.
        """
        call = self._calls.get(task_id)
        if call is None or call.status.is_terminal:
            logger.debug(
                "Local tool cancellation ignored task_id=%s known=%s",
                task_id,
                call is not None,
            )
            return False

        call.status = ToolCallStatus.CANCELLED
        call.cancellation_event.set()
        logger.info(
            "Local tool cancellation signalled task_id=%s tool_id=%s",
            task_id,
            call.request.tool_id,
        )
        call.task.cancel()

        current = asyncio.current_task()
        if call.task is not current:
            # Let the cancelled task unwind (its done callback discards late
            # results and never runs hooks), but don't orphan exceptions.
            with contextlib.suppress(CancelledError, Exception):
                await asyncio.shield(call.task)
        return True

    # ------------------------------------------------------------------
    # Introspection (tests and diagnostics)
    # ------------------------------------------------------------------
    def get_call_status(self, task_id: str) -> ToolCallStatus | None:
        call = self._calls.get(task_id)
        return None if call is None else call.status

    def in_flight_count(self) -> int:
        return sum(
            1 for call in self._calls.values() if call.status is ToolCallStatus.PENDING
        )

    def discard_call(self, task_id: str) -> bool:
        """Drop a finished call's bookkeeping entry.

        Called once the owning chat execution is torn down, so the singleton
        scheduler does not accumulate finished calls forever. A still-pending
        call is left untouched — cancel it first.
        """
        call = self._calls.get(task_id)
        if call is None:
            return False
        if call.status is ToolCallStatus.PENDING and not call.task.done():
            return False
        self._calls.pop(task_id, None)
        return True

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------
    async def _run_background(
        self,
        task_id: str,
        request: ToolExecutionRequest,
        state_ctx: ChatState | None,
        interceptors: list[ToolExecutionInterceptor] | None,
    ) -> None:
        try:
            call = self._calls[task_id]
        except KeyError:  # pragma: no cover - entry is registered before spawn
            logger.error("Local tool call missing from registry task_id=%s", task_id)
            return
        try:
            response = await self._run_tool(request, call, state_ctx, interceptors)
        except CancelledError:
            # Cooperative cancel won the race; the terminal state is already
            # CANCELLED and hooks must not run. The registry entry stays in
            # CANCELLED so a late callback is identifiable and idempotent.
            logger.info(
                "Local tool call cancelled task_id=%s tool_id=%s",
                task_id,
                request.tool_id,
            )
            raise
        except Exception as exc:  # pragma: no cover - defensive, _run_tool catches
            logger.exception(
                "Local background tool '%s' escaped execution guard",
                request.tool_name,
            )
            response = build_error_response(request, exc)
            if call.status is ToolCallStatus.CANCELLED:
                call.response = response
                return
            call.status = ToolCallStatus.FAILED
            call.response = response
            await self._safe_complete(request, response)
            return

        if call.status is ToolCallStatus.CANCELLED:
            # The tool finished while (or after) cancellation was requested:
            # the late result is attached for diagnostics but never completes
            # the chat or runs result hooks.
            call.response = response
            logger.info(
                "Local tool result discarded after cancellation task_id=%s tool_id=%s",
                task_id,
                request.tool_id,
            )
            return

        call.status = (
            ToolCallStatus.FAILED if response.is_error else ToolCallStatus.COMPLETED
        )
        call.response = response
        await self._safe_complete(request, response)

    async def _run_tool(
        self,
        request: ToolExecutionRequest,
        call: LocalToolCall,
        state_ctx: ChatState | None,
        interceptors: list[ToolExecutionInterceptor] | None,
    ) -> ToolExecutionResponse:
        try:
            return await execute_tool_request(
                request, state_ctx=state_ctx, interceptors=interceptors
            )
        except CancelledError:
            # Either the surrounding request was aborted or cancel_task
            # targeted this call. Mark the call cancelled and re-raise so
            # blocking callers see the abort rather than a fabricated result.
            call.status = ToolCallStatus.CANCELLED
            call.cancellation_event.set()
            raise
        except Exception as exc:
            logger.exception("Local tool '%s' execution failed", request.tool_name)
            if call.status is not ToolCallStatus.CANCELLED:
                call.status = ToolCallStatus.FAILED
            return build_error_response(request, exc)

    async def _safe_complete(
        self,
        request: ToolExecutionRequest,
        response: ToolExecutionResponse,
    ) -> None:
        try:
            await self.complete(request, response)
        except Exception:
            logger.exception(
                "Local tool result hook failed tool_id=%s tool_name=%s",
                request.tool_id,
                request.tool_name,
            )

    def _register(self, task_id: str, call: LocalToolCall) -> None:
        self._calls[task_id] = call

    @staticmethod
    def _task_id_for(request: ToolExecutionRequest) -> str:
        # Same shape as the Celery scheduler's idempotency key when a
        # correlation id is available, otherwise a unique local id.
        correlation_id = request.context.get("correlation_id")
        if correlation_id:
            return f"{correlation_id}:{request.tool_id}"
        return f"local:{request.tool_id}:{uuid.uuid4().hex}"


register_tool_scheduler("local", LocalToolScheduler)


@singleton
class CeleryToolScheduler(BaseToolScheduler):
    """Dispatch tool calls to a dedicated Celery tools worker."""

    @inject
    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._async_cancel = True
        self._background_tasks: set[asyncio.Task[Any]] = set()

    @property
    def is_async(self) -> bool:
        return True

    async def execute(
        self,
        request: ToolExecutionRequest,
        state_ctx: ChatState | None = None,
        interceptors: list[ToolExecutionInterceptor] | None = None,
    ) -> ToolExecutionResponse:
        del state_ctx
        request = request.model_copy(
            update={"interceptor_paths": tool_execution_interceptor_paths(interceptors)}
        )
        correlation_id = request.context.get("correlation_id")
        message_id = request.context.get("message_id") or correlation_id
        logger.debug(
            "Dispatching blocking tool execution correlation_id=%s "
            "message_id=%s tool_id=%s tool_name=%s queue=%s",
            correlation_id,
            message_id,
            request.tool_id,
            request.tool_name,
            self._settings.scheduler.tools.celery_queue,
        )
        result = dispatch_task(
            task_name=TOOL_TASK_NAME,
            kwargs={"request_data": request.model_dump(mode="json")},
            queue=self._settings.scheduler.tools.celery_queue,
            ignore_result=False,
        )
        logger.debug(
            "Blocking tool execution dispatched correlation_id=%s "
            "message_id=%s task_id=%s tool_id=%s tool_name=%s queue=%s",
            correlation_id,
            message_id,
            result.id,
            request.tool_id,
            request.tool_name,
            self._settings.scheduler.tools.celery_queue,
        )
        try:
            response_data = await to_thread(
                wait_for_celery_result,
                result,
                self._settings.scheduler.tools.callback_timeout_seconds,
            )
        except (CancelledError, CeleryTimeoutError):
            await self.cancel_task(str(result.id))
            raise

        from private_gpt.components.tools.remote_execution import ToolExecutionResponse

        return ToolExecutionResponse.model_validate(response_data)

    async def cancel(
        self,
        request: ToolExecutionRequest,
        task_id: str | None = None,
    ) -> bool:
        del request
        return await self.cancel_task(task_id) if task_id else False

    def _spawn(self, coro: Coroutine[Any, Any, Any], *, name: str) -> None:
        task = asyncio.create_task(coro, name=name)
        self._background_tasks.add(task)
        task.add_done_callback(self._background_tasks.discard)

    async def cancel_task(self, task_id: str) -> bool:
        return await (
            self._cancel_task_async(task_id)
            if self._async_cancel
            else asyncio.to_thread(self._cancel_task_sync, task_id)
        )

    async def _cancel_task_async(self, task_id: str) -> bool:
        coro = asyncio.to_thread(self._cancel_task_sync, task_id)
        self._spawn(coro, name=f"cancel_tool_task_{task_id}")
        return True

    def _cancel_task_sync(self, task_id: str) -> bool:
        from private_gpt.celery.celery import celery_app

        logger.info(
            "Tool cancellation started task_id=%s",
            task_id,
        )
        try:
            celery_app.control.revoke(task_id, terminate=True)
        except Exception:
            logger.exception("Tool cancellation failed task_id=%s", task_id)
            raise
        logger.info(
            "Tool cancellation finished task_id=%s",
            task_id,
        )
        return True

    async def async_execute(
        self,
        request: ToolExecutionRequest,
        state_ctx: ChatState | None = None,
        interceptors: list[ToolExecutionInterceptor] | None = None,
    ) -> str:
        del state_ctx

        request = request.model_copy(
            update={"interceptor_paths": tool_execution_interceptor_paths(interceptors)}
        )

        correlation_id = request.context.get("correlation_id")
        message_id = request.context.get("message_id") or correlation_id
        task_id = f"{correlation_id}:{request.tool_id}" if correlation_id else None
        logger.debug(
            "Dispatching async tool execution correlation_id=%s "
            "message_id=%s task_id=%s tool_id=%s tool_name=%s queue=%s",
            correlation_id,
            message_id,
            task_id,
            request.tool_id,
            request.tool_name,
            self._settings.scheduler.tools.celery_queue,
        )
        result = dispatch_task(
            task_name=TOOL_TASK_NAME,
            kwargs={"request_data": request.model_dump(mode="json")},
            queue=self._settings.scheduler.tools.celery_queue,
            task_id=task_id,
            ignore_result=True,
        )
        logger.debug(
            "Async tool execution dispatched correlation_id=%s "
            "message_id=%s task_id=%s tool_id=%s tool_name=%s queue=%s",
            correlation_id,
            message_id,
            result.id,
            request.tool_id,
            request.tool_name,
            self._settings.scheduler.tools.celery_queue,
        )
        return str(result.id)


register_tool_scheduler("celery", CeleryToolScheduler)


@singleton
class ToolSchedulerFactory:
    @inject
    def __init__(self, settings: Settings, injector: Injector) -> None:
        self._settings = settings
        self._injector = injector
        self._scheduler: BaseToolScheduler | None = None

    def get(self) -> BaseToolScheduler:
        if self._scheduler is None:
            mode = self._settings.scheduler.tools.mode
            provider = _TOOL_SCHEDULERS.get(mode)
            if provider is None:
                raise ValueError(f"Unknown scheduler.tools.mode: {mode}")
            if provider is LocalToolScheduler:
                # Background execution is opt-in: by default local tools run
                # inline, preserving the loop-engine and tracing behaviour.
                self._scheduler = LocalToolScheduler(
                    async_mode=self._settings.scheduler.tools.local_async_tools
                )
            else:
                self._scheduler = (
                    self._injector.get(provider)
                    if isinstance(provider, type)
                    else provider(self._injector)
                )
        return self._scheduler
