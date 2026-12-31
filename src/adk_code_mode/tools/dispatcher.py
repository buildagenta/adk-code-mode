# SPDX-FileCopyrightText: 2025-present Agenta <hello@buildagenta.com>
#
# SPDX-License-Identifier: Apache-2.0
"""Host-side tool dispatcher for code-mode calls.

Replicates the before/after/on-error callback chain from
``google.adk.flows.llm_flows.tools._caller._execute_single_prepared_call``
using only public attributes on ``InvocationContext``, ``LlmAgent`` and
``BaseTool``. This insulates us from private-API drift.

Call sequence matches ADK's own flow:

1. ``plugin_manager.run_before_tool_callback``
2. ``agent.canonical_before_tool_callbacks`` (first non-``None`` wins)
3. ``tool.check_require_confirmation``: a call that needs confirmation is held,
   unless the person already approved it, and the code gets a placeholder (see
   ``adk_code_mode.approvals``). So is every call after it, and with ``hold`` every
   call in the block.
4. ``tool.run_async(args=..., tool_context=...)``
5. On exception in step 3 or 4: ``plugin_manager.run_on_tool_error_callback`` →
   ``agent.canonical_on_tool_error_callbacks``. If no replacement, re-raise.
   On cancellation, every error callback hears it for cleanup, then it re-raises.
6. ``plugin_manager.run_after_tool_callback``
7. ``agent.canonical_after_tool_callbacks`` (first non-``None`` replaces result)

Once a call has its result, an ``on_tool_call`` hook hears how it went. Every
call is also logged, so the block can be replayed with the same answers.
"""

from __future__ import annotations

import asyncio
import copy
import functools
import inspect
import json
import logging
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, replace
from typing import Any

from google.adk.agents.invocation_context import InvocationContext
from google.adk.events.event_actions import EventActions
from google.adk.tools.base_tool import BaseTool
from google.adk.tools.tool_confirmation import ToolConfirmation
from google.adk.tools.tool_context import ToolContext
from google.genai import types as genai_types

from adk_code_mode._json import json_safe
from adk_code_mode.tool_failures import HTTPStatusError, McpToolError, raise_for_failed_result
from adk_code_mode.tool_result_artifacts import ToolResultArtifactTool
from adk_code_mode.tools.namespacing import Registry

logger = logging.getLogger("adk_code_mode.dispatcher")


def _deep_merge_dicts(d1: dict[str, Any], d2: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge ``d2`` into ``d1``. Mirrors ADK's ``deep_merge_dicts``."""
    for key, value in d2.items():
        if key in d1 and isinstance(d1[key], dict) and isinstance(value, dict):
            d1[key] = _deep_merge_dicts(d1[key], value)
        else:
            d1[key] = value
    return d1


@dataclass(frozen=True)
class DispatchResult:
    """Result of a single tool call."""

    ok: bool
    response: Any = None
    """What the tool sent back: a success's result, an HTTP error's body or an MCP
    tool's failed ``CallToolResult``. ``None`` when nothing came back."""
    error_type: str | None = None
    error_message: str | None = None
    status_code: int | None = None
    pending: bool = False
    """Held until the person answers: the code gets a placeholder for its result."""
    needs_approval: bool = False
    """The person must approve this pending call, rather than another in its block."""


@dataclass(frozen=True)
class LoggedCall:
    """One call a block made and how it was answered, kept so the block can be replayed."""

    name: str
    args: dict[str, Any]
    result: DispatchResult


# The answer for a call after one that stopped its approved block
_NOT_RUN = DispatchResult(
    ok=False,
    error_type="NotRun",
    error_message="This call didn't run because an earlier one in the block failed.",
)

# What happened to an approved call that never finished
_STOPPED = DispatchResult(
    ok=False,
    error_type="Stopped",
    error_message="This call was stopped partway, so check whether it took effect.",
)


class Answers:
    """Answers a replayed block's calls from the log of its first run.

    With ``approved``, the calls that waited for the person run when the code makes them,
    until one fails or isn't in the log.
    """

    def __init__(self, calls: list[LoggedCall], *, approved: bool = False) -> None:
        self.calls = list(calls)
        self.approved = approved
        self.stopped = False
        self._unused = list(range(len(calls)))

    def take(self, name: str, args: dict[str, Any]) -> int | None:
        """Return the index of the next logged call like this one, or ``None``."""
        key = _call_key(name, args)
        for index in self._unused:
            if _call_key(self.calls[index].name, self.calls[index].args) == key:
                self._unused.remove(index)
                return index
        return None


def _call_key(name: str, args: dict[str, Any]) -> str:
    return json.dumps([name, json_safe(args)], sort_keys=True, default=str)


@dataclass(frozen=True)
class ToolCall:
    """How one tool call from an ``execute_code`` block went: what it was called with,
    and what it returned or how it failed."""

    execution_id: str
    """The ``execute_code`` call's function call id, or the session id without one."""
    path: str
    """The tool's dotted path in the sandbox, e.g. ``"slack.send_message"``, or the
    name an unknown tool was called by."""
    ok: bool
    duration_seconds: float
    args: dict[str, Any]
    """The arguments the code passed, before any callback changed them."""
    response: Any = None
    """What the tool sent back: a success's result, after the after-tool callbacks,
    an HTTP error's body or an MCP tool's failed ``CallToolResult``. ``None`` when
    nothing came back, like a timeout."""
    error_type: str | None = None
    error_message: str | None = None
    status_code: int | None = None


ToolCallCallback = Callable[[InvocationContext, ToolCall], Awaitable[None]]


class UnsupportedToolActionError(RuntimeError):
    """Raised when a tool requests ADK actions code mode cannot surface."""


class _CallHeld(Exception):
    """Raised when a call, or another in its block, needs the person's confirmation first."""

    def __init__(self, *, needs_approval: bool) -> None:
        super().__init__()
        self.needs_approval = needs_approval


class Dispatcher:
    """Dispatches host-side tool calls on behalf of the sandbox."""

    def __init__(
        self,
        *,
        invocation_context: InvocationContext,
        registry: Registry,
        execution_id: str,
        per_tool_timeout_seconds: float | None = None,
        on_tool_call: ToolCallCallback | None = None,
        hold: bool = False,
        answers: Answers | None = None,
    ) -> None:
        self._ctx = invocation_context
        self._registry = registry
        self._execution_id = execution_id
        self._counter = 0
        self._per_tool_timeout = per_tool_timeout_seconds
        self._on_tool_call = on_tool_call
        self._hold = hold
        self._merge_lock = asyncio.Lock()
        self._artifact_delta: dict[str, int] = {}
        self._answers = answers
        self.calls: list[LoggedCall] = []

    @property
    def artifact_delta(self) -> dict[str, int]:
        return dict(self._artifact_delta)

    def _next_call_id(self) -> str:
        self._counter += 1
        return f"code_mode-{self._execution_id}-{self._counter}"

    def _agent(self, invocation_context: InvocationContext | Any) -> Any:
        """Return the invocation's agent if it carries ADK callback attributes.

        Duck-typed so custom agent subclasses and test doubles work without
        needing to inherit from ``LlmAgent``.
        """
        agent = invocation_context.agent
        if agent is None:
            return None
        if (
            hasattr(agent, "canonical_before_tool_callbacks")
            or hasattr(agent, "canonical_after_tool_callbacks")
            or hasattr(agent, "canonical_on_tool_error_callbacks")
        ):
            return agent
        return None

    def _new_tool_context(
        self, invocation_context: InvocationContext | Any, call_id: str
    ) -> ToolContext:
        synthetic_call = genai_types.FunctionCall(id=call_id, name="code_mode")
        return ToolContext(
            invocation_context=invocation_context,
            function_call_id=synthetic_call.id,
        )

    async def dispatch(
        self,
        name: str,
        args: dict[str, Any],
        timeout: float | None = None,
        *,
        confirmed: bool = False,
    ) -> DispatchResult:
        """Resolve and run one tool call, then report it to ``on_tool_call``. Never raises.

        With ``answers``, the call is answered from the log, or runs if the person approved
        it. One that needs approval is held unless ``confirmed``. An answered or held call
        isn't reported, nor is one cancelled along with its block.
        """
        if self._answers is not None:
            result = await self._answer(self._answers, name, args, timeout)
        else:
            result = await self._call(name, args, timeout, confirmed)
        logged = replace(result, response=json_safe(result.response))
        self.calls.append(LoggedCall(name=name, args=args, result=logged))
        return result

    async def _answer(
        self, answers: Answers, name: str, args: dict[str, Any], timeout: float | None
    ) -> DispatchResult:
        index = answers.take(name, args)
        if index is None:
            answers.stopped = True
            return DispatchResult(
                ok=False,
                error_type="ReplayMismatch",
                error_message=(
                    f"`{name}` wasn't called with these arguments when this code first ran, "
                    "so it didn't run."
                ),
            )
        logged = answers.calls[index]
        if not (answers.approved and logged.result.pending):
            return logged.result
        if answers.stopped:
            return _NOT_RUN
        answers.calls[index] = replace(logged, result=_STOPPED)
        result = await self._call(name, args, timeout, confirmed=True)
        answers.calls[index] = replace(logged, result=result)
        answers.stopped = answers.stopped or not result.ok
        return result

    async def _call(
        self, name: str, args: dict[str, Any], timeout: float | None, confirmed: bool
    ) -> DispatchResult:
        started = time.monotonic()
        try:
            nt = self._registry.resolve_call(name)
        except KeyError as exc:
            result = DispatchResult(ok=False, error_type="ToolNotFound", error_message=str(exc))
            path = name
        else:
            result = await self._run(nt.resolved.tool, args, timeout, confirmed)
            path = nt.dotted_path
        if not result.pending:
            await self._report(path, args, result, time.monotonic() - started)
        return result

    async def _report(
        self, path: str, args: dict[str, Any], result: DispatchResult, duration_seconds: float
    ) -> None:
        if self._on_tool_call is None:
            return
        call = ToolCall(
            execution_id=self._execution_id,
            path=path,
            ok=result.ok,
            duration_seconds=duration_seconds,
            args=args,
            response=result.response,
            error_type=result.error_type,
            error_message=result.error_message,
            status_code=result.status_code,
        )
        try:
            await self._on_tool_call(self._ctx, call)
        except Exception:
            logger.exception("on_tool_call hook raised; ignoring")

    async def _run(
        self, tool: BaseTool, args: dict[str, Any], timeout: float | None, confirmed: bool
    ) -> DispatchResult:
        call_args = copy.deepcopy(args)
        # Clamp, don't override: the per-call wire timeout is attacker-controllable
        # (sandbox code can call _rpc_client.call directly with any value), so the
        # host's per_tool_timeout_seconds must remain a true ceiling.
        if timeout is None:
            effective_timeout = self._per_tool_timeout
        elif self._per_tool_timeout is None:
            effective_timeout = timeout
        else:
            effective_timeout = min(timeout, self._per_tool_timeout)
        try:
            call = self._run_and_merge(tool, call_args, confirmed)
            if effective_timeout is not None:
                result = await asyncio.wait_for(call, timeout=effective_timeout)
            else:
                result = await call
            return DispatchResult(ok=True, response=result)
        except asyncio.TimeoutError:
            return DispatchResult(
                ok=False,
                error_type="TimeoutError",
                error_message=f"Tool `{tool.name}` exceeded its {effective_timeout:g}s timeout",
            )
        except asyncio.CancelledError:
            raise
        except _CallHeld as held:
            return DispatchResult(ok=True, pending=True, needs_approval=held.needs_approval)
        except HTTPStatusError as exc:
            return DispatchResult(
                ok=False,
                error_type="HTTPStatusError",
                error_message=str(exc),
                status_code=exc.status_code,
                response=exc.body,
            )
        except McpToolError as exc:
            return DispatchResult(
                ok=False,
                error_type="McpToolError",
                error_message=str(exc),
                response=exc.result,
            )
        except Exception as exc:
            return DispatchResult(
                ok=False,
                error_type=type(exc).__name__,
                error_message=str(exc),
            )

    async def _run_and_merge(self, tool: BaseTool, args: dict[str, Any], confirmed: bool) -> Any:
        # Mirrors ADK's handle_function_calls_async: tools share live session.state
        # for reads, write to per-call state_delta, then deltas deep-merge back in.
        response, tool_context = await self._run_with_callbacks(
            invocation_context=self._ctx,
            tool=tool,
            args=args,
            confirmed=confirmed,
        )
        async with self._merge_lock:
            _deep_merge_dicts(self._ctx.session.state, tool_context.actions.state_delta)
            self._artifact_delta.update(tool_context.actions.artifact_delta)
        return response

    async def _run_with_callbacks(
        self,
        *,
        invocation_context: InvocationContext | Any,
        tool: BaseTool,
        args: dict[str, Any],
        confirmed: bool,
    ) -> tuple[Any, ToolContext]:
        call_id = self._next_call_id()
        tool_context = self._new_tool_context(invocation_context, call_id)
        if confirmed:
            # Tools that check for themselves, like `FunctionTool`, run once they see it.
            tool_context.tool_confirmation = ToolConfirmation(confirmed=True)
        plugin_manager = invocation_context.plugin_manager
        agent = self._agent(invocation_context)

        response: Any = await plugin_manager.run_before_tool_callback(
            tool=tool, tool_args=args, tool_context=tool_context
        )

        if response is None and agent is not None:
            for callback in getattr(agent, "canonical_before_tool_callbacks", []):
                response = callback(tool=tool, args=args, tool_context=tool_context)
                if inspect.isawaitable(response):
                    response = await response
                if response is not None:
                    break

        if response is None:
            inner = tool._wrapped if isinstance(tool, ToolResultArtifactTool) else tool
            try:
                # ADK 2 asks the tool itself, so a tool that only overrides
                # `check_require_confirmation` is held back too. A check that fails
                # is handled like a tool that fails, as in ADK 2.
                if not confirmed:
                    needs_approval = (
                        await inner.check_require_confirmation(args, tool_context) is True
                    )
                    if needs_approval or self._holding():
                        raise _CallHeld(needs_approval=needs_approval)
                response = await tool.run_async(args=args, tool_context=tool_context)
                raise_for_failed_result(inner, response)
            except (UnsupportedToolActionError, _CallHeld):
                # Neither is the tool failing, so an error callback can't answer it.
                raise
            except asyncio.CancelledError as cancelled:
                await self._notify_cancelled(
                    invocation_context, tool, args, tool_context, cancelled
                )
                raise
            except Exception as tool_error:
                override = await self._run_on_error(
                    invocation_context, tool, args, tool_context, tool_error
                )
                if override is None:
                    raise
                response = override

        altered = await plugin_manager.run_after_tool_callback(
            tool=tool, tool_args=args, tool_context=tool_context, result=response
        )
        if altered is None and agent is not None:
            for callback in getattr(agent, "canonical_after_tool_callbacks", []):
                altered = callback(
                    tool=tool, args=args, tool_context=tool_context, tool_response=response
                )
                if inspect.isawaitable(altered):
                    altered = await altered
                if altered is not None:
                    break
        if altered is not None:
            response = altered

        self._ensure_supported_actions(tool.name, tool_context.actions)

        if tool.is_long_running and not response:
            # ADK's normal flow keeps a pending function call open and resumes when the
            # async result arrives. Code mode has no such resume path — the sandbox is
            # blocked waiting for a synchronous tool result.
            raise UnsupportedToolActionError(
                f"tool {tool.name!r} is long-running and returned no immediate response; "
                "long-running tools that yield asynchronously are not supported in code mode"
            )
        return response, tool_context

    def _holding(self) -> bool:
        return self._hold or any(call.result.pending for call in self.calls)

    async def _run_on_error(
        self,
        invocation_context: InvocationContext | Any,
        tool: BaseTool,
        args: dict[str, Any],
        tool_context: ToolContext,
        error: Exception,
    ) -> Any:
        plugin_manager = invocation_context.plugin_manager
        error_response = await plugin_manager.run_on_tool_error_callback(
            tool=tool, tool_args=args, tool_context=tool_context, error=error
        )
        if error_response is not None:
            return error_response
        agent = self._agent(invocation_context)
        if agent is None:
            return None
        for callback in getattr(agent, "canonical_on_tool_error_callbacks", []):
            error_response = callback(tool=tool, args=args, tool_context=tool_context, error=error)
            if inspect.isawaitable(error_response):
                error_response = await error_response
            if error_response is not None:
                return error_response
        return None

    async def _notify_cancelled(
        self,
        invocation_context: InvocationContext | Any,
        tool: BaseTool,
        args: dict[str, Any],
        tool_context: ToolContext,
        cancelled: asyncio.CancelledError,
    ) -> None:
        # Like ADK 2, every error callback hears a cancelled call so it can release what
        # a before-tool callback set up. Results are ignored and failures only logged.
        callbacks: list[Callable[..., Any]] = [
            functools.partial(plugin.on_tool_error_callback, tool_args=args)
            for plugin in invocation_context.plugin_manager.plugins
        ]
        agent = self._agent(invocation_context)
        if agent is not None:
            callbacks += [
                functools.partial(callback, args=args)
                for callback in getattr(agent, "canonical_on_tool_error_callbacks", [])
            ]
        for callback in callbacks:
            try:
                result = callback(tool=tool, tool_context=tool_context, error=cancelled)
                if inspect.isawaitable(result):
                    await result
            except BaseException:
                logger.exception("on_tool_error callback raised while %r was cancelled", tool.name)

    def _ensure_supported_actions(self, tool_name: str, actions: EventActions) -> None:
        unsupported: list[str] = []
        if actions.requested_tool_confirmations:
            unsupported.append("tool confirmations")
        if actions.requested_auth_configs:
            unsupported.append("credential requests")
        if actions.render_ui_widgets:
            unsupported.append("UI widgets")
        if actions.transfer_to_agent:
            unsupported.append("agent transfer")
        if actions.escalate:
            unsupported.append("escalation")
        if actions.compaction is not None:
            unsupported.append("event compaction")
        if actions.end_of_agent:
            unsupported.append("end_of_agent")
        if actions.agent_state is not None:
            unsupported.append("agent state")
        if actions.rewind_before_invocation_id is not None:
            unsupported.append("rewind")
        if actions.route is not None:
            unsupported.append("workflow routes")
        if actions.set_model_response is not None:
            unsupported.append("model responses")
        if unsupported:
            joined = ", ".join(unsupported)
            raise UnsupportedToolActionError(
                f"tool {tool_name!r} requested unsupported ADK actions in code mode: {joined}"
            )


__all__ = ["Answers", "Dispatcher", "DispatchResult", "LoggedCall", "UnsupportedToolActionError"]
