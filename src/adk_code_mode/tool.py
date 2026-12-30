# SPDX-FileCopyrightText: 2025-present Agenta <hello@buildagenta.com>
#
# SPDX-License-Identifier: Apache-2.0
"""``ExecuteCodeTool`` — the user-facing ``BaseTool`` implementation.

Wires together the normaliser, namespacer, stub renderer, dispatcher,
workspace bridge, runtime, and output truncator behind a single structured
tool call: the model calls ``execute_code(code=...)`` like any other tool,
instead of writing a fenced code block in plain text that ADK regex-extracts.

A sandbox container is held open for the duration of a **turn** (one ADK
invocation): the first call connects and uploads the tools, later calls reuse
the live session with persistent globals + the working directory, and the
container is released when the turn ends (``release_invocation``, or ``close``
once the tool is done, with an idle reaper as a safety net).

A block with calls that need the person's approval asks for it before any of them run; see
``adk_code_mode.approvals``.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import dataclasses
import enum
import logging
import mimetypes
import os
import shutil
import tempfile
import threading
import time
import weakref
from collections.abc import Awaitable, Sequence
from typing import TYPE_CHECKING, Any, Callable, Generic, TypeVar

from google.adk.agents.invocation_context import InvocationContext
from google.adk.code_executors.code_execution_utils import File
from google.adk.tools.base_tool import BaseTool
from google.adk.tools.base_toolset import BaseToolset
from google.adk.tools.tool_context import ToolContext
from google.genai import types as genai_types

from adk_code_mode import approvals, metadata
from adk_code_mode._artifact_tools import ARTIFACT_TOOLS
from adk_code_mode._json import json_safe
from adk_code_mode.output import truncate
from adk_code_mode.runtime.base import (
    SandboxBackend,
    SandboxConnectionError,
    SandboxResult,
    SandboxSession,
)
from adk_code_mode.runtime.protocol import (
    PROTOCOL_VERSION,
    DoneFrame,
    Frame,
    InterruptFrame,
    LogFrame,
    ReadyFrame,
    RunFrame,
    ToolCallFrame,
    ToolErrorPayload,
    ToolResultFrame,
)
from adk_code_mode.tool_result_artifacts import ToolResultArtifactTool
from adk_code_mode.tools import namespacing, normaliser, stubs, usage
from adk_code_mode.tools.dispatcher import (
    Answers,
    DispatchResult,
    Dispatcher,
    LoggedCall,
    ToolCallCallback,
)
from adk_code_mode.workspace.files import hash_file, walk_workspace

if TYPE_CHECKING:
    from google.adk.models.llm_request import LlmRequest


class ProtocolVersionMismatchError(RuntimeError):
    """Sandbox image's wire protocol does not match the host's."""


class _BlockRunState(enum.Enum):
    """Whether a block's code could have run when the connection dropped mid-block.

    Only ``NOT_RUN`` is safe to re-execute; ``UNKNOWN`` / ``RAN`` are reported back
    to the model instead so a reconnect can't duplicate the block's side effects.
    """

    NOT_RUN = "not_run"  # RunFrame never delivered — code definitely did not run
    UNKNOWN = "unknown"  # RunFrame sent but no DoneFrame — code may have run
    RAN = "ran"  # DoneFrame received — code ran; only its output was lost


class _BlockConnectionLost(Exception):
    """Raised by ``_run_block`` when the connection drops, carrying ``_BlockRunState``."""

    def __init__(self, state: _BlockRunState) -> None:
        super().__init__(f"sandbox connection lost (code {state.value})")
        self.state = state


logger = logging.getLogger("adk_code_mode.tool")

# A block is a model-authored program, so it is bounded by default: an unbounded one
# strands its container (the idle reaper skips turns still in use) and holds up
# whatever is waiting on the turn. Hosts that genuinely need longer pass their own.
DEFAULT_TIMEOUT_SECONDS = 60
# How long a block past its timeout gets to stop before its sandbox is restarted.
_STOP_GRACE_SECONDS = 5.0

_REAPER_MAX_POLL_SECONDS = 30.0

# One block runs at most twice: the original attempt plus a single reconnect, and
# only when the code never reached the sandbox (``_BlockRunState.NOT_RUN``).
_MAX_BLOCK_ATTEMPTS = 2

# Built-in artifact tools are never wrapped for tool-result saving — saving the
# result of ``save_artifact``/``load_artifact``/``list_artifacts`` is pointless.
_ARTIFACT_TOOL_NAMES = frozenset(tool.name for tool in ARTIFACT_TOOLS)

# Every open turn session is registered here (removed on ``aclose``) so the test
# harness (and any host that wants a shutdown hook) can release sandbox
# containers even if the owning ``ExecuteCodeTool`` is no longer referenced.
_LIVE_TURN_SESSIONS: "set[_TurnSession]" = set()
_LIVE_TURN_SESSIONS_LOCK = threading.Lock()

_DESCRIPTION_PREFIX = (
    "Execute Python code in a sandboxed container. Custom tools are Python "
    "functions to import from the `tools` package (e.g. `from tools.slack "
    "import send_message`). "
)

# Swapped at construction: pointing the model at a `<code-mode>` section that
# was never appended would send it looking for something that isn't there.
_DESCRIPTION_WITH_METADATA = (
    "See the `<code-mode>` section of the system instruction for the Python "
    "version, preinstalled packages, and available functions."
)

_DESCRIPTION_OUTPUT = (
    " Print function calls, variables, etc. to see output, only stdout/stderr are "
    "returned. Variables and files persist across calls within the same turn and "
    "reset on the next turn."
)

_DESCRIPTION_ERRORS = (
    " Tool calls that call APIs raise HTTP errors as `HTTPStatusError` (with "
    "`status_code` and `body`); other failures raise `ToolError`. Import both from "
    "`tools`."
)

_DESCRIPTION_APPROVALS = (
    " Some tools need the person's approval: usually ones that change something, but "
    "sometimes reads too. When a block uses one, none of its calls run until the person "
    "answers, so code can print a call's result, but passing it to another call or using "
    "it in a condition or loop fails the block. Get what you need in one block, then make "
    "the calls that need approval in the next. The person approves or rejects the whole "
    "block: either all its calls run in order, or none do. In any other block, calls run "
    "straight away and can use each other's results."
)


def _build_description(
    *,
    append_metadata: bool,
    artifact_tools: bool,
    tool_results: bool,
    timeout_seconds: int | None,
) -> str:
    """Build the tool description for this tool's configured surface."""
    pointer = _DESCRIPTION_WITH_METADATA if append_metadata else metadata.DISCOVER_TOOLS
    saved = "Every file the code writes in the working directory"
    if tool_results:
        saved += ", and every tool's result,"
    saved = f" {saved} is saved as an artifact"
    if artifact_tools:
        saved += "; use `load_artifact` (imported the same way) to read one in a later turn"
    limit = f" Each call can run for up to {timeout_seconds}s." if timeout_seconds else ""
    return (
        f"{_DESCRIPTION_PREFIX}{pointer}{_DESCRIPTION_OUTPUT}{saved}.{_DESCRIPTION_ERRORS}"
        f"{_DESCRIPTION_APPROVALS}{limit}"
    )


ArtifactsSavedCallback = Callable[[InvocationContext, dict[str, int]], Awaitable[None]]

_T = TypeVar("_T")


@dataclasses.dataclass(frozen=True)
class _WeakContextEntry(Generic[_T]):
    ref: weakref.ReferenceType[InvocationContext]
    value: _T


class _WeakContextCache(Generic[_T]):
    """Weak identity map for unhashable ``InvocationContext`` objects."""

    def __init__(self) -> None:
        self._items: dict[int, _WeakContextEntry[_T]] = {}
        self._lock = threading.Lock()

    def get(self, context: InvocationContext) -> _T | None:
        key = id(context)
        with self._lock:
            entry = self._items.get(key)
            if entry is None:
                return None
            if entry.ref() is context:
                return entry.value
            del self._items[key]
        return None

    def set(self, context: InvocationContext, value: _T) -> None:
        key = id(context)

        def remove(ref: weakref.ReferenceType[InvocationContext], key: int = key) -> None:
            with self._lock:
                entry = self._items.get(key)
                if entry is not None and entry.ref is ref:
                    del self._items[key]

        ref = weakref.ref(context, remove)
        with self._lock:
            self._items[key] = _WeakContextEntry(ref=ref, value=value)

    def __len__(self) -> int:
        with self._lock:
            return len(self._items)


class ExecuteCodeTool(BaseTool):
    """Execute model-written Python in a sandbox with access to ADK tools."""

    def __init__(
        self,
        *,
        tools: Sequence[BaseTool | BaseToolset | Callable[..., Any]] = (),
        backend: SandboxBackend,
        include_artifact_tools: bool = True,
        save_tool_results_as_artifacts: bool = True,
        append_code_mode_metadata_to_system_instruction: bool = True,
        max_code_mode_metadata_chars: int = 50_000,
        max_output_chars: int = 50_000,
        max_code_chars: int = 1_000_000,
        timeout_seconds: int | None = DEFAULT_TIMEOUT_SECONDS,
        per_tool_timeout_seconds: float | None = None,
        session_idle_timeout_seconds: float = 600,
        on_artifacts_saved: ArtifactsSavedCallback | None = None,
        on_tool_call: ToolCallCallback | None = None,
        build_approval_request: approvals.ApprovalRequestCallback = approvals.default_request,
    ) -> None:
        """Initializes the ExecuteCodeTool.

        Args:
          tools: Tools, toolsets, and/or plain callables made available inside
            the sandbox. Callables are wrapped as ``FunctionTool``.
          backend: The sandbox runtime (``RemoteBackend`` for production,
            ``UnsafeLocalDockerBackend`` for local development).
          include_artifact_tools: If true (default), ``save_artifact`` /
            ``load_artifact`` / ``list_artifacts`` are injected as top-level
            tools, and the tool description points the model at
            ``load_artifact``. Set ``False`` for a strict tool surface.
          save_tool_results_as_artifacts: If true (default), every non-artifact
            tool is wrapped so its result is also saved as a session artifact,
            reloadable in later turns via ``load_artifact``. The code always
            gets the full result. Set ``False`` to skip saving.
          append_code_mode_metadata_to_system_instruction: If true (default),
            every model turn's system instruction gets a ``<code-mode>`` block
            describing the sandbox: its Python version, its preinstalled
            packages, and every available function's signature, return type and
            docstring.
            Set ``False`` for a bare system instruction — the tool description
            then tells the model to discover functions by listing ``/tools/``
            from within the code it runs, and the Python version and package
            list are not surfaced at all.
          max_code_mode_metadata_chars: Budget for the whole rendered
            ``<code-mode>`` block, tags included. An oversized block first
            drops types, signatures and docstrings (keeping the import lines
            and telling the model to read a function's stub before calling it),
            then replaces the catalog with a pointer to ``/tools/``. The Python
            version and package list are always kept. Only consulted when
            ``append_code_mode_metadata_to_system_instruction`` is true.
          max_output_chars: Caps stdout/stderr handed back to the model.
            Overflow is saved as a session artifact and the model sees a
            head-and-tail view pointing to it.
          max_code_chars: Rejects oversized code payloads before starting a
            container.
          timeout_seconds: Caps overall execution time of one ``execute_code``
            call, and with it every tool the block calls. A block past the cap
            is stopped with its output so far, keeping the turn's variables and
            working directory; one that won't stop within a few seconds or
            leaves worker threads or child processes running has its sandbox
            restarted. ``None`` lifts the cap, which leaves a runaway block
            stranding its container until the idle reaper takes it.
          per_tool_timeout_seconds: Caps each individual tool call made from
            within the sandbox.
          session_idle_timeout_seconds: Idle reaper: closes a turn's container
            once it goes untouched this long. Backstop for turns that never
            call ``release_invocation`` or ``close``. It stops once the tool is
            garbage-collected.
          on_artifacts_saved: Optional async callback fired after each
            ``execute_code`` whose sandbox-side ``save_artifact`` calls
            produced new artifact versions. Receives the live
            ``InvocationContext`` and a ``{filename: version}`` dict. Hook
            errors are logged and swallowed — they must not break execution.
          on_tool_call: Optional async callback fired once each tool call made
            from the sandbox has its result. Receives the live
            ``InvocationContext`` and a ``ToolCall``: the ``execute_code`` call's
            id, the tool's dotted path, whether it succeeded, how long it took,
            and for a failure its error type, message, and any HTTP status and
            body. Not the result itself. A call cancelled along with its block
            isn't reported. Hook errors are logged and swallowed.
          build_approval_request: Builds the ``hint`` and ``payload`` a block asks for
            approval with. Receives the ``ToolContext`` and each call that needs
            approval. Defaults to listing the calls.
        """
        super().__init__(
            name="execute_code",
            description=_build_description(
                append_metadata=append_code_mode_metadata_to_system_instruction,
                artifact_tools=include_artifact_tools,
                tool_results=save_tool_results_as_artifacts,
                timeout_seconds=timeout_seconds,
            ),
        )

        adapted: list[BaseTool | BaseToolset] = []
        if include_artifact_tools:
            adapted.extend(ARTIFACT_TOOLS)
        for item in tools:
            if isinstance(item, (BaseTool, BaseToolset)):
                adapted.append(item)
            elif callable(item):
                from google.adk.tools.function_tool import FunctionTool

                adapted.append(FunctionTool(item))
            else:
                raise TypeError(
                    f"Unsupported tool input {item!r}: expected BaseTool, BaseToolset, or callable"
                )
        self._tools = adapted
        self._backend = backend
        self._save_tool_results_as_artifacts = save_tool_results_as_artifacts
        self._append_code_mode_metadata_to_system_instruction = (
            append_code_mode_metadata_to_system_instruction
        )
        self._max_code_mode_metadata_chars = max_code_mode_metadata_chars
        self._backend_identity = metadata.backend_identity(backend)
        self._max_output_chars = max_output_chars
        self._max_code_chars = max_code_chars
        self.timeout_seconds = timeout_seconds
        self._per_tool_timeout_seconds = per_tool_timeout_seconds
        self._session_idle_timeout_seconds = session_idle_timeout_seconds
        self._on_artifacts_saved = on_artifacts_saved
        self._on_tool_call = on_tool_call
        self._build_approval_request = build_approval_request

        self._resolved_tools: _WeakContextCache[tuple[str, list[namespacing.NamespacedTool]]] = (
            _WeakContextCache()
        )
        self._execution_locks: _WeakContextCache[asyncio.Lock] = _WeakContextCache()
        self._turns: dict[str, _TurnSession] = {}
        self._turns_lock = threading.Lock()
        self._reaper_task: asyncio.Task[None] | None = None

        # Validate the eagerly-known tool surface (bare BaseTools). Toolset-
        # derived tools are async to resolve, so any collisions involving them
        # surface on first ``execute_code`` instead.
        eager_resolved = [
            normaliser.ResolvedTool(tool=t, toolset=None)
            for t in adapted
            if isinstance(t, BaseTool)
        ]
        if eager_resolved:
            namespacing.build(eager_resolved)

    @property
    def tools(self) -> Sequence[BaseTool | BaseToolset]:
        """Tools and toolsets available inside the sandbox, including built-in artifact tools.

        Host apps that own a toolset's lifecycle (e.g. an ``McpToolset`` needing
        ``close()`` on shutdown) need this to find it again after construction.
        """
        return self._tools

    @property
    def backend(self) -> SandboxBackend:
        """The configured sandbox runtime backend."""
        return self._backend

    def _get_declaration(self) -> genai_types.FunctionDeclaration | None:
        return genai_types.FunctionDeclaration(
            name=self.name,
            description=self.description,
            parameters_json_schema={
                "type": "object",
                "properties": {
                    "code": {
                        "type": "string",
                        "description": "The Python code to execute.",
                    },
                },
                "required": ["code"],
            },
        )

    async def process_llm_request(
        self, *, tool_context: ToolContext, llm_request: "LlmRequest"
    ) -> None:
        await super().process_llm_request(tool_context=tool_context, llm_request=llm_request)
        if not self._append_code_mode_metadata_to_system_instruction:
            return
        ns_tools = await self._get_or_resolve_tools(tool_context)
        llm_request.append_instructions(
            [
                metadata.render(
                    identity=self._backend_identity,
                    namespaced=ns_tools,
                    max_chars=self._max_code_mode_metadata_chars,
                )
            ]
        )

    async def run_async(self, *, args: dict[str, Any], tool_context: ToolContext) -> Any:
        self._ensure_reaper_started()

        invocation_context = tool_context._invocation_context
        lock = self._get_execution_lock(invocation_context)
        async with lock:
            return await self._run_async_locked(args=args, tool_context=tool_context)

    async def _run_async_locked(self, *, args: dict[str, Any], tool_context: ToolContext) -> Any:
        code = args["code"]
        if self._max_code_chars and len(code) > self._max_code_chars:
            return _result(
                f"Code exceeds maximum allowed length "
                f"({len(code):,} > {self._max_code_chars:,} chars)."
            )
        if tool_context.tool_confirmation is not None:
            return await self._resume(tool_context)

        invocation_id = tool_context.invocation_id
        turn = self._turns.get(invocation_id)
        if turn is None:
            ns_tools = await self._get_or_resolve_tools(tool_context)
            turn = await self._create_turn(invocation_id, self._prepare_tool_surface(ns_tools))
        elif turn.awaiting_approval:
            return _result(approvals.STILL_WAITING)
        return await self._run_and_report(
            turn, code, tool_context, asking=await _asking_tools(turn, code, tool_context)
        )

    async def _run_and_report(
        self,
        turn: "_TurnSession",
        code: str,
        tool_context: ToolContext,
        *,
        asking: Sequence[str] = (),
        answers: Answers | None = None,
        answered: Sequence[LoggedCall] = (),
    ) -> dict[str, Any]:
        """Run one block on ``turn`` and build the model's result from its output.

        A block that uses ``asking``, the tools that need approval, has all its calls
        held. If it finishes, it asks for approval instead of returning. Once the person
        has approved, ``answers`` replays it and ``answered`` says what happened to each
        call.
        """
        invocation_context = tool_context._invocation_context
        execution_id = _execution_id(tool_context)
        turn.mark_in_use()
        try:
            try:
                turn, result, dispatcher, stopped = await self._run_block_reconnecting(
                    tool_context.invocation_id,
                    turn,
                    invocation_context,
                    code,
                    execution_id,
                    hold=bool(asking),
                    answers=answers,
                )
            except (asyncio.TimeoutError, _BlockConnectionLost) as exc:
                if answered:
                    return _result(approvals.describe_calls(approvals.OUTPUT_LOST, answered))
                if isinstance(exc, _BlockConnectionLost):
                    return _connection_lost_result(exc.state)
                return _not_stopped_result(self.timeout_seconds)

            block = approvals.LoggedBlock(code=code, calls=dispatcher.calls)
            turn.blocks.append(block)
            if block.waiting and result.exit_code == 0 and not stopped:
                if not block.needing_approval:
                    return await self._run_held(turn.blocks, tool_context)
                turn.awaiting_approval = True
                request = await self._build_approval_request(
                    tool_context, _pending_writes(block, turn.prepared.registry)
                )
                tool_context.request_confirmation(hint=request.hint, payload=request.payload)
                tool_context.state[approvals.STATE_KEY] = approvals.save(execution_id, turn.blocks)
                # Ends the run here. Otherwise ADK calls the model again before the answer.
                tool_context.actions.skip_summarization = True
                return _result(approvals.WAITING)

            output_files = turn.workspace.collect_outputs()
            await self._fire_artifacts_saved(invocation_context, dispatcher.artifact_delta)

            stderr = _stderr_with_exit_code(result.stderr, result.exit_code)
            if stopped:
                stderr = f"{stderr}\n{_stopped_message(self.timeout_seconds)}"
            if block.waiting:
                tools = asking or dict.fromkeys(call.name for call in block.needing_approval)
                heading = approvals.NOT_ASKED.format(tools=", ".join(tools))
                stderr = f"{stderr}\n{approvals.describe_calls(heading, block.calls)}"
            elif answered and (stderr or not all(call.result.ok for call in answered)):
                outcomes = approvals.describe_calls(approvals.ANSWERED, answered)
                stderr = f"{stderr}\n{outcomes}".lstrip("\n")
            stdout_res, stderr_res = await asyncio.gather(
                truncate(
                    result.stdout,
                    limit=self._max_output_chars,
                    stream_name="stdout",
                    execution_id=execution_id,
                    invocation_context=invocation_context,
                ),
                truncate(
                    stderr,
                    limit=self._max_output_chars,
                    stream_name="stderr",
                    execution_id=execution_id,
                    invocation_context=invocation_context,
                ),
            )
            saved_output_files = await self._save_output_files_as_artifacts(
                output_files, tool_context
            )
            return {
                "stdout": stdout_res.text,
                "stderr": stderr_res.text,
                "output_files": saved_output_files,
            }
        finally:
            turn.mark_idle()

    async def _resume(self, tool_context: ToolContext) -> dict[str, Any]:
        """Finish a block the person answered: run its held calls, or none if they rejected it."""
        saved = tool_context.state.get(approvals.STATE_KEY)
        blocks = approvals.load(saved, _execution_id(tool_context))
        if not blocks:
            return _result(approvals.NOTHING_WAITING)
        tool_context.state[approvals.STATE_KEY] = None

        confirmation = tool_context.tool_confirmation
        if confirmation is not None and confirmation.confirmed:
            return await self._run_held(blocks, tool_context)
        *earlier, block = blocks
        rejected = approvals.describe_calls(approvals.REJECTED, block.calls, rejected=True)
        if earlier and await self._rebuild_turn(earlier, tool_context) is None:
            rejected = f"{rejected}\n{approvals.VARIABLES_LOST}"
        return _result(rejected)

    async def _run_held(
        self, blocks: list[approvals.LoggedBlock], tool_context: ToolContext
    ) -> dict[str, Any]:
        """Run the last block's held calls, then replay it with their results.

        The earlier blocks are replayed first, so a sandbox that fails can't lose what the
        calls did.
        """
        *earlier, block = blocks
        turn = await self._rebuild_turn(earlier, tool_context)
        if turn is None:
            return _result(approvals.NOT_REBUILT)
        calls = await self._run_calls(turn.prepared, tool_context, block.calls)
        return await self._run_and_report(
            turn, block.code, tool_context, answers=Answers(calls), answered=calls
        )

    async def _rebuild_turn(
        self, blocks: list[approvals.LoggedBlock], tool_context: ToolContext
    ) -> "_TurnSession | None":
        """Replay blocks in a fresh sandbox, or return ``None`` if it fails.

        Every call is answered from the log. The block's own sandbox can't be used: it is
        gone if the run paused, and its variables hold placeholders if not.
        """
        invocation_id = tool_context.invocation_id
        with self._turns_lock:
            stale = self._turns.pop(invocation_id, None)
        if stale is not None:
            await stale.aclose()
        ns_tools = await self._get_or_resolve_tools(tool_context)
        turn = await self._create_turn(invocation_id, self._prepare_tool_surface(ns_tools))
        for block in blocks:
            turn.mark_in_use()
            try:
                turn, _, dispatcher, _ = await self._run_block_reconnecting(
                    invocation_id,
                    turn,
                    tool_context._invocation_context,
                    block.code,
                    _execution_id(tool_context),
                    hold=False,
                    answers=Answers(block.calls),
                )
            except (asyncio.TimeoutError, _BlockConnectionLost):
                return None
            finally:
                turn.mark_idle()
            turn.blocks.append(approvals.LoggedBlock(code=block.code, calls=dispatcher.calls))
        # Files the blocks wrote were already saved when they first ran.
        turn.workspace.collect_outputs()
        return turn

    async def _run_calls(
        self,
        prepared: "_PreparedToolSurface",
        tool_context: ToolContext,
        calls: list[LoggedCall],
    ) -> list[LoggedCall]:
        """Run a block's held calls in order, stopping at the first one that fails."""
        invocation_context = tool_context._invocation_context
        dispatcher = Dispatcher(
            invocation_context=invocation_context,
            registry=prepared.registry,
            execution_id=_execution_id(tool_context),
            per_tool_timeout_seconds=self._per_tool_timeout_seconds,
            on_tool_call=self._on_tool_call,
        )
        answered: list[LoggedCall] = []
        failed = False
        for call in calls:
            if not call.result.pending:
                answered.append(call)
            elif failed:
                answered.append(dataclasses.replace(call, result=approvals.NOT_RUN))
            else:
                result = await dispatcher.dispatch(call.name, call.args, confirmed=True)
                failed = not result.ok
                answered.append(dispatcher.calls[-1])
        await self._fire_artifacts_saved(invocation_context, dispatcher.artifact_delta)
        return answered

    async def release_invocation(self, invocation_id: str) -> None:
        """Release the turn's sandbox container as soon as the turn ends.

        Wire this to the agent's ``after_agent_callback`` (with the callback's
        ``invocation_id``). An idle reaper (``session_idle_timeout_seconds``)
        is a backstop for turns that never reach this call. No-op when the
        invocation never called ``execute_code``.
        """
        with self._turns_lock:
            turn = self._turns.pop(invocation_id, None)
        if turn is not None:
            await turn.aclose()

    async def close(self) -> None:
        """Release every sandbox container this tool still holds, in use or not.

        ADK skips ``after_agent_callback`` when an invocation stops early (it raises,
        is cancelled, or its event stream is closed before it finishes), so
        ``release_invocation`` never runs for that turn. Call this once nothing is
        using the tool, e.g. when tearing down a request-scoped agent.
        """
        # Don't cancel the reaper: it may be mid-way through closing turns it has
        # already taken from ``_turns``. It stops once the tool is garbage-collected.
        with self._turns_lock:
            turns = list(self._turns.values())
            self._turns.clear()
        for turn in turns:
            await turn.aclose()

    def _ensure_reaper_started(self) -> None:
        if self._reaper_task is not None and not self._reaper_task.done():
            return
        self._reaper_task = asyncio.create_task(_reap_idle_turns(weakref.ref(self)))

    def _get_execution_lock(self, invocation_context: InvocationContext) -> asyncio.Lock:
        lock = self._execution_locks.get(invocation_context)
        if lock is None:
            lock = asyncio.Lock()
            self._execution_locks.set(invocation_context, lock)
        return lock

    async def _get_or_resolve_tools(
        self, tool_context: ToolContext
    ) -> list[namespacing.NamespacedTool]:
        """Resolve + namespace this tool's configured surface, cached per invocation.

        Shared by ``process_llm_request`` (catalog rendering) and ``run_async``
        (stub tree for a new turn) so a toolset is only resolved once per
        invocation regardless of which runs first.
        """
        invocation_context = tool_context._invocation_context
        cached_entry = self._resolved_tools.get(invocation_context)
        if cached_entry is not None:
            cached_invocation_id, cached = cached_entry
            if cached_invocation_id == tool_context.invocation_id:
                return cached
        resolved = await normaliser.resolve(list(self._tools), tool_context)
        ns_tools = namespacing.build(self._apply_tool_result_wrapping(resolved))
        cached_entry = self._resolved_tools.get(invocation_context)
        if cached_entry is not None:
            cached_invocation_id, cached = cached_entry
            if cached_invocation_id == tool_context.invocation_id:
                return cached
        self._resolved_tools.set(invocation_context, (tool_context.invocation_id, ns_tools))
        return ns_tools

    def _prepare_tool_surface(
        self, ns_tools: list[namespacing.NamespacedTool]
    ) -> "_PreparedToolSurface":
        registry = namespacing.Registry(ns_tools)
        tree_files = stubs.render_tree(ns_tools)
        tools_map = {f.path: f.source for f in tree_files}
        return _PreparedToolSurface(registry=registry, tools_map=tools_map)

    def _apply_tool_result_wrapping(
        self, resolved: list[normaliser.ResolvedTool]
    ) -> list[normaliser.ResolvedTool]:
        """Wrap each non-artifact tool so its result is saved as an artifact.

        No-op unless ``save_tool_results_as_artifacts`` is set. Applied right
        before namespacing so both the catalog and the executed stubs expose
        the same signatures. Safe to call on an already-wrapped list.
        """
        if not self._save_tool_results_as_artifacts:
            return resolved
        wrapped: list[normaliser.ResolvedTool] = []
        for rt in resolved:
            if isinstance(rt.tool, ToolResultArtifactTool) or rt.tool.name in _ARTIFACT_TOOL_NAMES:
                wrapped.append(rt)
            else:
                wrapped.append(dataclasses.replace(rt, tool=ToolResultArtifactTool(rt.tool)))
        return wrapped

    async def _run_attempt(
        self,
        turn: "_TurnSession",
        invocation_context: InvocationContext,
        code: str,
        execution_id: str,
        *,
        hold: bool,
        answers: Answers | None,
    ) -> tuple[SandboxResult, Dispatcher, bool]:
        """Run one code block on ``turn``'s session, bounded by ``timeout_seconds``.

        Drives the per-block contract. A block past the timeout is sent an
        ``InterruptFrame`` and comes back with ``stopped`` set, its turn intact.
        Raises ``asyncio.TimeoutError`` if it doesn't stop within
        ``_STOP_GRACE_SECONDS`` and ``_BlockConnectionLost`` if the connection
        dropped mid-block.
        """
        dispatcher = Dispatcher(
            invocation_context=invocation_context,
            registry=turn.prepared.registry,
            execution_id=execution_id,
            per_tool_timeout_seconds=self._per_tool_timeout_seconds,
            on_tool_call=self._on_tool_call,
            hold=hold,
            answers=answers,
        )
        stop = asyncio.Event()
        block = asyncio.create_task(
            _run_block(
                session=turn.session,
                dispatcher=dispatcher,
                code=code,
                backend_identity=self._backend_identity,
                stop=stop,
                timeout_seconds=self.timeout_seconds,
            )
        )
        try:
            result = await asyncio.wait_for(
                asyncio.shield(block),
                timeout=self.timeout_seconds if self.timeout_seconds else None,
            )
        except asyncio.TimeoutError:
            pass
        except asyncio.CancelledError:
            block.cancel()
            raise
        else:
            return result, dispatcher, False

        # Interrupt first: frames arrive in order, so code waiting on a tool call
        # wakes to the stop rather than to the call's cancellation. A dropped
        # connection surfaces from the block itself.
        with contextlib.suppress(SandboxConnectionError):
            await turn.session.send(
                InterruptFrame(message=f"Your code {_ran_too_long(self.timeout_seconds)}")
            )
        stop.set()
        result = await asyncio.wait_for(block, timeout=_STOP_GRACE_SECONDS)
        if result.background_work:
            raise asyncio.TimeoutError
        return result, dispatcher, True

    async def _run_block_reconnecting(
        self,
        invocation_id: str,
        turn: "_TurnSession",
        invocation_context: InvocationContext,
        code: str,
        execution_id: str,
        *,
        hold: bool,
        answers: Answers | None,
    ) -> tuple["_TurnSession", SandboxResult, Dispatcher, bool]:
        """Run the block, reconnecting once only if the code never reached the sandbox.

        Returns the (possibly reconnected) turn plus its result. On a terminal
        failure the offending turn is already discarded and the cause is re-raised
        for the caller to turn into a user-facing result: ``asyncio.TimeoutError``
        for a timeout, ``_BlockConnectionLost`` for a connection drop (whose
        ``state`` records whether the code ran, so a block that ran — or might
        have — is never silently re-executed), or a protocol/frame ``RuntimeError``.
        """
        for attempt in range(_MAX_BLOCK_ATTEMPTS):
            try:
                result, dispatcher, stopped = await self._run_attempt(
                    turn, invocation_context, code, execution_id, hold=hold, answers=answers
                )
                return turn, result, dispatcher, stopped
            except asyncio.TimeoutError:
                await self._discard_turn(invocation_id, turn)
                raise
            except _BlockConnectionLost as exc:
                await self._discard_turn(invocation_id, turn)
                if exc.state is not _BlockRunState.NOT_RUN or attempt + 1 >= _MAX_BLOCK_ATTEMPTS:
                    raise
                # Code never ran: reconnect on a fresh (cold) container and retry.
                # A failed reconnect leaves the code un-run, so report it as such.
                try:
                    turn = await self._create_turn(invocation_id, turn.prepared)
                except Exception as reconnect_exc:
                    logger.debug("failed to reconnect turn session", exc_info=True)
                    raise _BlockConnectionLost(_BlockRunState.NOT_RUN) from reconnect_exc
                turn.mark_in_use()
            except RuntimeError:
                await self._discard_turn(invocation_id, turn)
                raise
        raise _BlockConnectionLost(_BlockRunState.NOT_RUN)  # unreachable: loop returns or raises

    async def _create_turn(
        self, invocation_id: str, prepared: "_PreparedToolSurface"
    ) -> "_TurnSession":
        workspace = _TurnWorkspace.create()
        try:
            session = await self._backend.start(
                tools_files=prepared.tools_map,
                workdir_path=workspace.root,
                timeout_seconds=self.timeout_seconds,
            )
        except BaseException:
            workspace.cleanup()
            raise
        turn = _TurnSession(
            session=session,
            workspace=workspace,
            prepared=prepared,
            last_used=time.monotonic(),
        )
        with _LIVE_TURN_SESSIONS_LOCK:
            _LIVE_TURN_SESSIONS.add(turn)
        with self._turns_lock:
            self._turns[invocation_id] = turn
        return turn

    async def _discard_turn(self, invocation_id: str, turn: "_TurnSession") -> None:
        with self._turns_lock:
            if self._turns.get(invocation_id) is turn:
                del self._turns[invocation_id]
        await turn.aclose()

    async def _reap_once(self) -> None:
        """Close and drop turns idle longer than ``session_idle_timeout_seconds``."""
        now = time.monotonic()
        stale: list[_TurnSession] = []
        with self._turns_lock:
            for invocation_id, turn in list(self._turns.items()):
                if not turn.in_use and (now - turn.last_used) > self._session_idle_timeout_seconds:
                    stale.append(turn)
                    del self._turns[invocation_id]
        for turn in stale:
            await turn.aclose()

    async def _fire_artifacts_saved(
        self, invocation_context: InvocationContext, delta: dict[str, int]
    ) -> None:
        if self._on_artifacts_saved is None or not delta:
            return
        try:
            await self._on_artifacts_saved(invocation_context, delta)
        except Exception:
            logger.exception("on_artifacts_saved hook raised; ignoring")

    async def _save_output_files_as_artifacts(
        self, files: list[File], tool_context: ToolContext
    ) -> list[str]:
        """Save changed workspace files as session artifacts; return their filenames.

        A no-op when there's nothing to save or no ``ArtifactService`` is
        configured (mirrors ``ToolResultArtifactTool``'s transparent-pass-
        through guard) — the files still existed in the sandbox during the
        block, they just aren't persisted past the turn in that case.
        """
        if not files or tool_context._invocation_context.artifact_service is None:
            return []
        saved: list[str] = []
        for file in files:
            data = (
                file.content if isinstance(file.content, bytes) else base64.b64decode(file.content)
            )
            await tool_context.save_artifact(
                filename=file.name,
                artifact=genai_types.Part(
                    inline_data=genai_types.Blob(data=data, mime_type=file.mime_type)
                ),
            )
            saved.append(file.name)
        return saved


@dataclasses.dataclass(frozen=True)
class _PreparedToolSurface:
    registry: namespacing.Registry
    tools_map: dict[str, str]


@dataclasses.dataclass
class _TurnWorkspace:
    """One host workspace directory held for the whole turn.

    ``baseline_hashes`` is the rolling per-path content snapshot, advanced to
    the post-block state after each ``collect_outputs`` so the next block only
    reports what *it* changed.
    """

    root: str
    baseline_hashes: dict[str, str]

    @classmethod
    def create(cls) -> "_TurnWorkspace":
        return cls(root=tempfile.mkdtemp(prefix="adk-code-mode-turn-"), baseline_hashes={})

    def cleanup(self) -> None:
        shutil.rmtree(self.root, ignore_errors=True)

    def collect_outputs(self) -> list[File]:
        """Files whose content differs from the rolling baseline; then advance it."""
        files: list[File] = []
        current: dict[str, str] = {}
        for rel_path in walk_workspace(self.root):
            abs_path = os.path.join(self.root, rel_path)
            try:
                digest, _size = hash_file(abs_path)
            except OSError:
                continue
            current[rel_path] = digest
            if self.baseline_hashes.get(rel_path) == digest:
                continue
            with open(abs_path, "rb") as fh:
                data = fh.read()
            mime_type, _ = mimetypes.guess_type(rel_path)
            files.append(
                File(
                    name=rel_path,
                    content=data,
                    mime_type=mime_type or "application/octet-stream",
                )
            )
        self.baseline_hashes = current
        return files


@dataclasses.dataclass(eq=False)
class _TurnSession:
    """A live sandbox session bound to one invocation (turn).

    ``eq=False`` keeps identity-based equality/hashing so instances can live in
    the ``_LIVE_TURN_SESSIONS`` set and be matched with ``is``.
    """

    session: SandboxSession
    workspace: _TurnWorkspace
    prepared: _PreparedToolSurface
    last_used: float
    in_use: bool = False
    blocks: list[approvals.LoggedBlock] = dataclasses.field(default_factory=list)
    awaiting_approval: bool = False

    def mark_in_use(self) -> None:
        self.in_use = True
        self.last_used = time.monotonic()

    def mark_idle(self) -> None:
        self.in_use = False
        self.last_used = time.monotonic()

    async def aclose(self) -> None:
        with _LIVE_TURN_SESSIONS_LOCK:
            _LIVE_TURN_SESSIONS.discard(self)
        try:
            await self.session.close()
        except Exception:
            logger.debug("error closing turn session", exc_info=True)
        self.workspace.cleanup()


def _execution_id(tool_context: ToolContext) -> str:
    return tool_context.function_call_id or tool_context._invocation_context.session.id


async def _asking_tools(turn: _TurnSession, code: str, tool_context: ToolContext) -> list[str]:
    """Return the tools ``code`` uses that need the person's approval now."""
    earlier = [block.code for block in turn.blocks]
    return [
        tool.dotted_path
        for tool in usage.used_tools(code, earlier, turn.prepared.registry)
        if await _may_need_approval(_unwrapped(tool), tool_context)
    ]


async def _may_need_approval(tool: BaseTool, tool_context: ToolContext) -> bool:
    try:
        return await tool.check_require_confirmation({}, tool_context)
    except Exception:
        # It depends on the arguments, which the first pass finds out.
        return True


def _pending_writes(
    block: approvals.LoggedBlock, registry: namespacing.Registry
) -> list[approvals.PendingWrite]:
    return [
        approvals.PendingWrite(
            tool=_unwrapped(registry.resolve_call(call.name)), path=call.name, args=call.args
        )
        for call in block.needing_approval
    ]


def _unwrapped(tool: namespacing.NamespacedTool) -> BaseTool:
    inner = tool.resolved.tool
    return inner.wrapped if isinstance(inner, ToolResultArtifactTool) else inner


def _result(stderr: str) -> dict[str, Any]:
    return {"stdout": "", "stderr": stderr, "output_files": []}


def _ran_too_long(timeout_seconds: int | None) -> str:
    return f"ran for longer than {timeout_seconds}s"


def _stopped_message(timeout_seconds: int | None) -> str:
    return (
        f"Your code {_ran_too_long(timeout_seconds)}, so it was stopped. The output above is what "
        "it printed before it stopped. Variables and the working directory persist as "
        "usual. Do not blindly re-run it — check whether its effects took place first."
    )


def _not_stopped_result(timeout_seconds: int | None) -> dict[str, Any]:
    return {
        "stdout": "",
        "stderr": (
            f"Your code {_ran_too_long(timeout_seconds)} and could not be stopped, so the "
            "sandbox was "
            "restarted. Any output is lost, and variables and the working directory have "
            "been reset. Do not blindly re-run it — check whether its effects took place "
            "first."
        ),
        "output_files": [],
    }


def _connection_lost_result(state: _BlockRunState) -> dict[str, Any]:
    """Message the model when a connection drop stops us from returning output."""
    if state is _BlockRunState.RAN:
        stderr = (
            "Your code ran, but the sandbox connection dropped before its output could be "
            "returned, so the output is lost. Do not run it again — it already executed."
        )
    elif state is _BlockRunState.UNKNOWN:
        stderr = (
            "The sandbox connection dropped while your code was running, so it is unknown "
            "whether it executed and any output is lost. Do not blindly re-run it — check "
            "whether its effects took place first."
        )
    else:  # NOT_RUN
        stderr = (
            "The sandbox connection was lost before your code ran, so it did not execute. "
            "You can run it again."
        )
    return {"stdout": "", "stderr": stderr, "output_files": []}


def _stderr_with_exit_code(stderr: str, exit_code: int) -> str:
    if exit_code == 0:
        return stderr
    marker = f"Process exited with code {exit_code}."
    if not stderr:
        return marker
    return f"{stderr.rstrip()}\n{marker}"


async def _run_block(
    *,
    session: SandboxSession,
    dispatcher: Dispatcher,
    code: str,
    backend_identity: str,
    stop: asyncio.Event,
    timeout_seconds: int | None,
) -> SandboxResult:
    """Run one code block on an already-open session (no connect, no shutdown).

    Per-block contract: begin block → send ``RunFrame`` → drain frames until
    ``DoneFrame`` → read the block's ``OutputFrame``. ``ShutdownFrame`` is *not*
    sent here — it belongs to ``session.close()`` at turn end.

    A mid-block connection drop is re-raised as ``_BlockConnectionLost`` tagged
    with whether the code could have run: the ``RunFrame`` never left the host
    (``NOT_RUN``, safe to retry), a ``DoneFrame`` came back so it did run
    (``RAN``), or the ``RunFrame`` was sent but no ``DoneFrame`` arrived
    (``UNKNOWN``).
    """
    code_sent = False
    done: DoneFrame | None = None
    try:
        await session.begin_block([])
        host_loop = asyncio.create_task(
            _host_loop(
                session=session,
                dispatcher=dispatcher,
                backend_identity=backend_identity,
                stop=stop,
                timeout_seconds=timeout_seconds,
            )
        )
        try:
            await session.send(RunFrame(code=code))
            code_sent = True
            done = await host_loop
        finally:
            if not host_loop.done():
                host_loop.cancel()
                await asyncio.gather(host_loop, return_exceptions=True)
        result = await session.wait()
    except SandboxConnectionError as exc:
        if done is not None:
            state = _BlockRunState.RAN
        elif code_sent:
            state = _BlockRunState.UNKNOWN
        else:
            state = _BlockRunState.NOT_RUN
        raise _BlockConnectionLost(state) from exc
    if done is None:
        return result
    return SandboxResult(
        stdout=result.stdout,
        stderr=result.stderr,
        exit_code=done.exit_code,
        background_work=done.background_work,
    )


async def _host_loop(
    *,
    session: SandboxSession,
    dispatcher: Dispatcher,
    backend_identity: str,
    stop: asyncio.Event,
    timeout_seconds: int | None,
) -> DoneFrame | None:
    """Consume frames from the sandbox until a ``DoneFrame`` arrives.

    ``tool_call`` frames are dispatched concurrently as background tasks so a
    slow tool doesn't block other calls, and each is cancelled once ``stop`` is
    set. The opening ``ReadyFrame`` is also where the sandbox reports what it
    has installed, cached for the next system instruction.
    """
    pending: list[asyncio.Task[Any]] = []
    frames = session.frames()
    try:
        async for frame in frames:
            if isinstance(frame, ReadyFrame):
                if frame.protocol_version != PROTOCOL_VERSION:
                    raise ProtocolVersionMismatchError(
                        f"sandbox uses protocol v{frame.protocol_version}, "
                        f"host uses v{PROTOCOL_VERSION}; rebuild the sandbox image"
                    )
                metadata.record(backend_identity, frame)
                continue
            if isinstance(frame, DoneFrame):
                return frame
            if isinstance(frame, ToolCallFrame):
                pending.append(
                    asyncio.create_task(
                        _handle_tool_call(session, dispatcher, frame, stop, timeout_seconds)
                    )
                )
                continue
            if isinstance(frame, LogFrame):
                logger.log(
                    _level_name_to_int(frame.level),
                    "[code-mode sandbox] %s",
                    frame.msg,
                )
                continue
    finally:
        if pending:
            for task in pending:
                if not task.done():
                    task.cancel()
            await asyncio.gather(*pending, return_exceptions=True)
    return None


async def _handle_tool_call(
    session: SandboxSession,
    dispatcher: Dispatcher,
    frame: ToolCallFrame,
    stop: asyncio.Event,
    timeout_seconds: int | None,
) -> None:
    dispatch = asyncio.ensure_future(
        dispatcher.dispatch(frame.name, frame.args, timeout=frame.timeout)
    )
    stopping = asyncio.ensure_future(stop.wait())
    try:
        await asyncio.wait({dispatch, stopping}, return_when=asyncio.FIRST_COMPLETED)
    finally:
        stopping.cancel()
        if not dispatch.done():
            dispatch.cancel()
            await asyncio.gather(dispatch, return_exceptions=True)
    # A call still running when its block is stopped is answered so the code
    # waiting on it wakes up and sees the stop.
    if dispatch.cancelled():
        tool_name = frame.name.rsplit(".", 1)[-1]
        result = DispatchResult(
            ok=False,
            error_type="TimeoutError",
            error_message=(
                f"Tool `{tool_name}` was cancelled because your code "
                f"{_ran_too_long(timeout_seconds)}"
            ),
        )
    else:
        result = dispatch.result()
    try:
        if result.pending:
            reply: Frame = ToolResultFrame(id=frame.id, pending=True)
        elif result.ok:
            reply = ToolResultFrame(id=frame.id, ok=True, value=json_safe(result.response))
        else:
            reply = ToolResultFrame(
                id=frame.id,
                ok=False,
                error=ToolErrorPayload(
                    type=result.error_type or "Error",
                    message=result.error_message or "",
                    status_code=result.status_code,
                    body=json_safe(result.response),
                ),
            )
        await session.send(reply)
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        logger.exception("failed to send tool_result frame for id=%s", frame.id)
        fallback = ToolResultFrame(
            id=frame.id,
            ok=False,
            error=ToolErrorPayload(
                type=type(exc).__name__,
                message=f"failed to serialise or send tool result: {exc}",
            ),
        )
        try:
            await session.send(fallback)
        except Exception:
            logger.exception("failed to send fallback tool_result frame for id=%s", frame.id)


def _level_name_to_int(name: str) -> int:
    levels = {
        "debug": logging.DEBUG,
        "info": logging.INFO,
        "warning": logging.WARNING,
        "error": logging.ERROR,
        "critical": logging.CRITICAL,
    }
    return levels.get((name or "info").lower(), logging.INFO)


async def _reap_idle_turns(tool_ref: "weakref.ref[ExecuteCodeTool]") -> None:
    """Poll the tool's turns and close idle ones.

    Holds only a weak reference so a dropped ``ExecuteCodeTool`` can be
    garbage-collected; the task then exits on its next tick instead of pinning
    it alive forever.
    """
    while True:
        tool = tool_ref()
        if tool is None:
            return
        interval = max(
            0.05, min(tool._session_idle_timeout_seconds / 2.0, _REAPER_MAX_POLL_SECONDS)
        )
        del tool  # don't keep the tool alive across the sleep
        await asyncio.sleep(interval)
        tool = tool_ref()
        if tool is None:
            return
        await tool._reap_once()


__all__ = ["ArtifactsSavedCallback", "ExecuteCodeTool", "ProtocolVersionMismatchError"]
