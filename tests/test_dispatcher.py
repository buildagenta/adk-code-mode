# SPDX-FileCopyrightText: 2025-present Agenta <hello@buildagenta.com>
#
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass, field
from typing import Any
from unittest.mock import MagicMock

import pytest
from google.adk.artifacts.in_memory_artifact_service import InMemoryArtifactService
from google.adk.plugins.base_plugin import BasePlugin
from google.adk.plugins.plugin_manager import PluginManager
from google.adk.sessions.session import Session
from google.adk.tools.base_tool import BaseTool
from google.adk.tools.base_toolset import BaseToolset
from google.adk.tools.mcp_tool.mcp_tool import McpTool
from google.genai import types as genai_types
from mcp.types import Tool as McpToolSpec

from adk_code_mode.tool_failures import HTTPStatusError
from adk_code_mode.tool_result_artifacts import ToolResultArtifactTool
from adk_code_mode.tools import namespacing
from adk_code_mode.tools.dispatcher import Answers, Dispatcher, DispatchResult, LoggedCall, ToolCall
from adk_code_mode.tools.normaliser import ResolvedTool
from tests._rest_tool import VALIDATION_ERROR, rest_tool


@dataclass
class _FakeAgent:
    canonical_before_tool_callbacks: list[Any] = field(default_factory=list)
    canonical_after_tool_callbacks: list[Any] = field(default_factory=list)
    canonical_on_tool_error_callbacks: list[Any] = field(default_factory=list)


@dataclass
class _FakeInvCtx:
    agent: Any
    plugin_manager: PluginManager
    artifact_service: InMemoryArtifactService
    session: Session
    app_name: str = "a"
    user_id: str = "u"


def _make_ctx(agent: Any = None) -> _FakeInvCtx:
    return _FakeInvCtx(
        agent=agent or _FakeAgent(),
        plugin_manager=PluginManager(),
        artifact_service=InMemoryArtifactService(),
        session=Session(
            id="s", app_name="a", user_id="u", state={}, events=[], last_update_time=0.0
        ),
    )


class _EchoTool(BaseTool):
    def __init__(self) -> None:
        super().__init__(name="echo", description="Echo the args back.")
        self.seen_args: dict[str, Any] | None = None

    async def run_async(self, *, args: dict[str, Any], tool_context: Any) -> Any:
        self.seen_args = args
        return {"echoed": args}


class _RaisesTool(BaseTool):
    def __init__(self) -> None:
        super().__init__(name="boom", description="Always raises.")

    async def run_async(self, *, args: dict[str, Any], tool_context: Any) -> Any:
        raise RuntimeError("kaboom")


class _ConfirmationTool(BaseTool):
    def __init__(self) -> None:
        super().__init__(name="confirm", description="Requests confirmation.")

    async def run_async(self, *, args: dict[str, Any], tool_context: Any) -> Any:
        tool_context.request_confirmation(hint="approve me")
        return {"needs_confirmation": True}


class _StateAndArtifactTool(BaseTool):
    def __init__(self) -> None:
        super().__init__(name="stateful", description="Writes state and artifact.")

    async def run_async(self, *, args: dict[str, Any], tool_context: Any) -> Any:
        tool_context.state["counter"] = 1
        await tool_context.save_artifact(
            "note.txt",
            genai_types.Part(inline_data=genai_types.Blob(data=b"hello", mime_type="text/plain")),
        )
        return {"ok": True}


class _SleepTool(BaseTool):
    def __init__(self) -> None:
        super().__init__(name="sleepy", description="Sleeps for a bit.")

    async def run_async(self, *, args: dict[str, Any], tool_context: Any) -> Any:
        await asyncio.sleep(float(args["delay"]))
        return {"slept": args["delay"]}


class _LongRunningPendingTool(BaseTool):
    def __init__(self) -> None:
        super().__init__(name="pending", description="Long-running, returns no immediate response.")
        self.is_long_running = True

    async def run_async(self, *, args: dict[str, Any], tool_context: Any) -> Any:
        return None


class _LongRunningEagerTool(BaseTool):
    def __init__(self) -> None:
        super().__init__(
            name="eager_lr", description="Long-running, returns an immediate response."
        )
        self.is_long_running = True

    async def run_async(self, *, args: dict[str, Any], tool_context: Any) -> Any:
        return {"ok": True}


class _NestedWriteTool(BaseTool):
    def __init__(self, name: str, key: str) -> None:
        super().__init__(name=name, description=f"Writes scratch.{key}.")
        self._key = key

    async def run_async(self, *, args: dict[str, Any], tool_context: Any) -> Any:
        scratch = dict(tool_context.state.get("scratch", {}))
        scratch[self._key] = args["value"]
        tool_context.state["scratch"] = scratch
        return {"set": self._key}


def _registry(tool: BaseTool) -> namespacing.Registry:
    ns = namespacing.build([ResolvedTool(tool=tool, toolset=None)])
    return namespacing.Registry(ns)


async def test_dispatch_success_propagates_value() -> None:
    tool = _EchoTool()
    reg = _registry(tool)
    ctx = _make_ctx()
    d = Dispatcher(invocation_context=ctx, registry=reg, execution_id="e1")  # type: ignore[arg-type]
    result = await d.dispatch("echo", {"x": 1})
    assert result.ok is True
    assert result.response == {"echoed": {"x": 1}}


async def test_dispatch_unknown_tool_returns_error() -> None:
    reg = _registry(_EchoTool())
    ctx = _make_ctx()
    d = Dispatcher(invocation_context=ctx, registry=reg, execution_id="e1")  # type: ignore[arg-type]
    result = await d.dispatch("does_not_exist", {})
    assert result.ok is False
    assert result.error_type == "ToolNotFound"


async def test_dispatch_tool_error_bubbles() -> None:
    reg = _registry(_RaisesTool())
    ctx = _make_ctx()
    d = Dispatcher(invocation_context=ctx, registry=reg, execution_id="e1")  # type: ignore[arg-type]
    result = await d.dispatch("boom", {})
    assert result.ok is False
    assert result.error_type == "RuntimeError"
    assert result.error_message == "kaboom"


async def test_before_callback_short_circuits_tool() -> None:
    tool = _EchoTool()
    seen: dict[str, Any] = {}

    def before(tool: BaseTool, args: dict[str, Any], tool_context: Any) -> dict[str, Any]:
        seen["called"] = True
        return {"replaced": True}

    agent = _FakeAgent(canonical_before_tool_callbacks=[before])
    reg = _registry(tool)
    ctx = _make_ctx(agent)
    d = Dispatcher(invocation_context=ctx, registry=reg, execution_id="e1")  # type: ignore[arg-type]
    result = await d.dispatch("echo", {"x": 1})
    assert result.ok is True
    assert result.response == {"replaced": True}
    assert tool.seen_args is None
    assert seen == {"called": True}


async def test_after_callback_rewrites_response() -> None:
    def after(tool: BaseTool, args: dict[str, Any], tool_context: Any, tool_response: Any) -> Any:
        return {"wrapped": tool_response}

    agent = _FakeAgent(canonical_after_tool_callbacks=[after])
    reg = _registry(_EchoTool())
    ctx = _make_ctx(agent)
    d = Dispatcher(invocation_context=ctx, registry=reg, execution_id="e1")  # type: ignore[arg-type]
    result = await d.dispatch("echo", {"x": 1})
    assert result.ok is True
    assert result.response == {"wrapped": {"echoed": {"x": 1}}}


async def test_on_error_callback_can_recover() -> None:
    def on_error(tool: BaseTool, args: dict[str, Any], tool_context: Any, error: Exception) -> Any:
        return {"recovered": str(error)}

    agent = _FakeAgent(canonical_on_tool_error_callbacks=[on_error])
    reg = _registry(_RaisesTool())
    ctx = _make_ctx(agent)
    d = Dispatcher(invocation_context=ctx, registry=reg, execution_id="e1")  # type: ignore[arg-type]
    result = await d.dispatch("boom", {})
    assert result.ok is True
    assert result.response == {"recovered": "kaboom"}


async def test_dispatch_rejects_unsupported_tool_actions() -> None:
    reg = _registry(_ConfirmationTool())
    ctx = _make_ctx()
    d = Dispatcher(invocation_context=ctx, registry=reg, execution_id="e1")  # type: ignore[arg-type]
    result = await d.dispatch("confirm", {})
    assert result.ok is False
    assert result.error_type == "UnsupportedToolActionError"
    assert "tool confirmations" in (result.error_message or "")


async def test_before_callback_returning_an_empty_dict_answers_the_call() -> None:
    tool = _EchoTool()
    later: list[bool] = []

    def empty(tool: BaseTool, args: dict[str, Any], tool_context: Any) -> dict[str, Any]:
        return {}

    def never(tool: BaseTool, args: dict[str, Any], tool_context: Any) -> None:
        later.append(True)

    agent = _FakeAgent(canonical_before_tool_callbacks=[empty, never])
    d = Dispatcher(invocation_context=_make_ctx(agent), registry=_registry(tool), execution_id="e1")  # type: ignore[arg-type]
    result = await d.dispatch("echo", {"x": 1})
    assert result.response == {}
    assert tool.seen_args is None
    assert later == []


async def test_after_callback_returning_an_empty_dict_replaces_the_result() -> None:
    def empty(tool: BaseTool, args: dict[str, Any], tool_context: Any, tool_response: Any) -> Any:
        return {}

    def never(tool: BaseTool, args: dict[str, Any], tool_context: Any, tool_response: Any) -> Any:
        return {"later": True}

    ctx = _make_ctx(_FakeAgent(canonical_after_tool_callbacks=[empty, never]))
    d = Dispatcher(invocation_context=ctx, registry=_registry(_EchoTool()), execution_id="e1")  # type: ignore[arg-type]
    result = await d.dispatch("echo", {"x": 1})
    assert result.response == {}


class _RequiresConfirmationTool(_EchoTool):
    async def check_require_confirmation(self, args: dict[str, Any], tool_context: Any) -> bool:
        return True


async def test_a_write_is_held_without_running_or_being_reported() -> None:
    heard: list[ToolCall] = []

    async def on_tool_call(_ctx: Any, call: ToolCall) -> None:
        heard.append(call)

    tool = _RequiresConfirmationTool()
    d = Dispatcher(
        invocation_context=_make_ctx(),  # type: ignore[arg-type]
        registry=_registry(tool),
        execution_id="e1",
        on_tool_call=on_tool_call,
    )
    result = await d.dispatch("echo", {"x": 1})
    assert result.pending
    assert tool.seen_args is None
    assert heard == []
    assert [(call.name, call.args, call.result.pending) for call in d.calls] == [
        ("echo", {"x": 1}, True)
    ]


async def test_an_approved_write_runs_with_its_confirmation() -> None:
    seen: list[Any] = []

    class _Tool(_RequiresConfirmationTool):
        async def run_async(self, *, args: dict[str, Any], tool_context: Any) -> Any:
            seen.append(tool_context.tool_confirmation.confirmed)
            return {"done": True}

    d = Dispatcher(invocation_context=_make_ctx(), registry=_registry(_Tool()), execution_id="e1")  # type: ignore[arg-type]
    result = await d.dispatch("echo", {"x": 1}, confirmed=True)
    assert result.ok and result.response == {"done": True}
    assert seen == [True]


async def test_a_before_tool_callback_answers_a_write_before_it_is_held() -> None:
    def before(tool: BaseTool, args: dict[str, Any], tool_context: Any) -> Any:
        return {"error": "read-only run"}

    ctx = _make_ctx(_FakeAgent(canonical_before_tool_callbacks=[before]))
    reg = _registry(_RequiresConfirmationTool())
    d = Dispatcher(invocation_context=ctx, registry=reg, execution_id="e1")  # type: ignore[arg-type]
    result = await d.dispatch("echo", {"x": 1})
    assert not result.pending
    assert result.response == {"error": "read-only run"}


async def test_answers_replay_logged_calls_in_order_without_running_them() -> None:
    first = DispatchResult(ok=True, response=1)
    second = DispatchResult(ok=True, response=2)
    answers = Answers(
        [
            LoggedCall(name="echo", args={"x": 1}, result=first),
            LoggedCall(name="echo", args={"x": 1}, result=second),
        ]
    )
    tool = _EchoTool()
    d = Dispatcher(
        invocation_context=_make_ctx(),  # type: ignore[arg-type]
        registry=_registry(tool),
        execution_id="e1",
        answers=answers,
    )
    assert await d.dispatch("echo", {"x": 1}) == first
    assert await d.dispatch("echo", {"x": 1}) == second
    missing = await d.dispatch("echo", {"x": 1})
    assert missing.error_type == "ReplayMismatch"
    assert tool.seen_args is None


class _FailingConfirmationTool(_EchoTool):
    async def check_require_confirmation(self, args: dict[str, Any], tool_context: Any) -> bool:
        raise ValueError("no confirmation policy")


async def test_a_failing_confirmation_check_reaches_the_error_callbacks() -> None:
    def on_error(tool: BaseTool, args: dict[str, Any], tool_context: Any, error: Any) -> Any:
        return {"recovered": str(error)}

    tool = _FailingConfirmationTool()
    ctx = _make_ctx(_FakeAgent(canonical_on_tool_error_callbacks=[on_error]))
    d = Dispatcher(invocation_context=ctx, registry=_registry(tool), execution_id="e1")  # type: ignore[arg-type]
    result = await d.dispatch("echo", {"x": 1})
    assert result.response == {"recovered": "no confirmation policy"}
    assert tool.seen_args is None


class _SlowConfirmationTool(_EchoTool):
    async def check_require_confirmation(self, args: dict[str, Any], tool_context: Any) -> bool:
        await asyncio.sleep(10)
        return False


async def test_a_call_cancelled_during_its_confirmation_check_is_reported() -> None:
    heard: list[str] = []

    def on_error(tool: BaseTool, args: dict[str, Any], tool_context: Any, error: Any) -> None:
        heard.append(type(error).__name__)

    ctx = _make_ctx(_FakeAgent(canonical_on_tool_error_callbacks=[on_error]))
    reg = _registry(_SlowConfirmationTool())
    d = Dispatcher(invocation_context=ctx, registry=reg, execution_id="e1")  # type: ignore[arg-type]
    call = asyncio.ensure_future(d.dispatch("echo", {"x": 1}))
    await asyncio.sleep(0.01)
    call.cancel()
    with pytest.raises(asyncio.CancelledError):
        await call
    assert heard == ["CancelledError"]


class _ActionTool(BaseTool):
    def __init__(self, **actions: Any) -> None:
        super().__init__(name="act", description="Sets event actions.")
        self._actions = actions

    async def run_async(self, *, args: dict[str, Any], tool_context: Any) -> Any:
        for key, value in self._actions.items():
            setattr(tool_context.actions, key, value)
        return {"ok": True}


@pytest.mark.parametrize(
    ("actions", "label"),
    [({"route": "next"}, "workflow routes"), ({"set_model_response": {"a": 1}}, "model responses")],
)
async def test_dispatch_rejects_workflow_actions(actions: dict[str, Any], label: str) -> None:
    reg = _registry(_ActionTool(**actions))
    d = Dispatcher(invocation_context=_make_ctx(), registry=reg, execution_id="e1")  # type: ignore[arg-type]
    result = await d.dispatch("act", {})
    assert result.error_type == "UnsupportedToolActionError"
    assert label in (result.error_message or "")


async def test_cancelled_call_is_reported_to_every_error_callback() -> None:
    heard: list[str] = []

    class _Plugin(BasePlugin):
        async def on_tool_error_callback(self, **kwargs: Any) -> dict[str, Any]:
            heard.append(f"plugin:{type(kwargs['error']).__name__}")
            return {"ignored": True}

    def on_error(tool: BaseTool, args: dict[str, Any], tool_context: Any, error: Any) -> None:
        heard.append(f"agent:{type(error).__name__}")
        raise RuntimeError("cleanup failed")

    ctx = _make_ctx(_FakeAgent(canonical_on_tool_error_callbacks=[on_error]))
    ctx.plugin_manager = PluginManager(plugins=[_Plugin(name="p")])
    d = Dispatcher(invocation_context=ctx, registry=_registry(_SleepTool()), execution_id="e1")  # type: ignore[arg-type]
    call = asyncio.ensure_future(d.dispatch("sleepy", {"delay": 10}))
    await asyncio.sleep(0.01)
    call.cancel()
    with pytest.raises(asyncio.CancelledError):
        await call
    assert heard == ["plugin:CancelledError", "agent:CancelledError"]


async def test_dispatch_preserves_state_and_artifact_side_effects() -> None:
    reg = _registry(_StateAndArtifactTool())
    ctx = _make_ctx()
    d = Dispatcher(invocation_context=ctx, registry=reg, execution_id="e1")  # type: ignore[arg-type]
    result = await d.dispatch("stateful", {})
    assert result.ok is True
    assert result.response == {"ok": True}
    assert ctx.session.state["counter"] == 1
    keys = await ctx.artifact_service.list_artifact_keys(app_name="a", user_id="u", session_id="s")
    assert "note.txt" in keys


async def test_dispatch_runs_tool_calls_concurrently() -> None:
    reg = _registry(_SleepTool())
    ctx = _make_ctx()
    d = Dispatcher(invocation_context=ctx, registry=reg, execution_id="e1")  # type: ignore[arg-type]

    start = asyncio.get_running_loop().time()
    first, second = await asyncio.gather(
        d.dispatch("sleepy", {"delay": 0.3}),
        d.dispatch("sleepy", {"delay": 0.3}),
    )
    elapsed = asyncio.get_running_loop().time() - start

    assert first.ok is True
    assert second.ok is True
    assert elapsed < 0.55


async def test_dispatch_rejects_long_running_tools_with_no_response() -> None:
    reg = _registry(_LongRunningPendingTool())
    ctx = _make_ctx()
    d = Dispatcher(invocation_context=ctx, registry=reg, execution_id="e1")  # type: ignore[arg-type]
    result = await d.dispatch("pending", {})
    assert result.ok is False
    assert result.error_type == "UnsupportedToolActionError"
    assert "long-running" in (result.error_message or "")


async def test_dispatch_allows_long_running_tools_with_immediate_response() -> None:
    reg = _registry(_LongRunningEagerTool())
    ctx = _make_ctx()
    d = Dispatcher(invocation_context=ctx, registry=reg, execution_id="e1")  # type: ignore[arg-type]
    result = await d.dispatch("eager_lr", {})
    assert result.ok is True
    assert result.response == {"ok": True}


async def test_dispatch_clamps_per_call_timeout_to_host_cap() -> None:
    # Sandbox code can call _rpc_client.call with any timeout, but the host
    # configured cap (per_tool_timeout_seconds) must remain a true ceiling.
    reg = _registry(_SleepTool())
    ctx = _make_ctx()
    d = Dispatcher(
        invocation_context=ctx,  # type: ignore[arg-type]
        registry=reg,
        execution_id="e1",
        per_tool_timeout_seconds=0.05,
    )
    result = await d.dispatch("sleepy", {"delay": 0.5}, timeout=999.0)
    assert result.ok is False
    assert result.error_type == "TimeoutError"
    assert "0.05" in (result.error_message or "")


async def test_dispatch_uses_per_call_timeout_when_below_host_cap() -> None:
    reg = _registry(_SleepTool())
    ctx = _make_ctx()
    d = Dispatcher(
        invocation_context=ctx,  # type: ignore[arg-type]
        registry=reg,
        execution_id="e1",
        per_tool_timeout_seconds=10.0,
    )
    result = await d.dispatch("sleepy", {"delay": 0.5}, timeout=0.05)
    assert result.ok is False
    assert result.error_type == "TimeoutError"
    assert "0.05" in (result.error_message or "")


async def test_concurrent_nested_state_writes_are_deep_merged() -> None:
    a = _NestedWriteTool(name="set_a", key="a")
    b = _NestedWriteTool(name="set_b", key="b")
    ns = namespacing.build([ResolvedTool(tool=a, toolset=None), ResolvedTool(tool=b, toolset=None)])
    reg = namespacing.Registry(ns)
    ctx = _make_ctx()
    d = Dispatcher(invocation_context=ctx, registry=reg, execution_id="e1")  # type: ignore[arg-type]

    await asyncio.gather(
        d.dispatch("set_a", {"value": 1}),
        d.dispatch("set_b", {"value": 2}),
    )

    assert ctx.session.state["scratch"] == {"a": 1, "b": 2}


async def test_rest_http_error_raises_http_status_error(monkeypatch: pytest.MonkeyPatch) -> None:
    tool = await rest_tool(monkeypatch, 400, VALIDATION_ERROR)
    d = Dispatcher(invocation_context=_make_ctx(), registry=_registry(tool), execution_id="e1")  # type: ignore[arg-type]
    result = await d.dispatch(tool.name, {"name": "Weekend dinner"})
    assert result.ok is False
    assert result.error_type == "HTTPStatusError"
    assert result.status_code == 400
    assert result.response == VALIDATION_ERROR
    assert result.error_message is not None
    assert result.error_message.startswith(f"Tool `{tool.name}` returned HTTP 400: ")


async def test_rest_http_error_raises_through_the_artifact_wrapper(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tool = ToolResultArtifactTool(await rest_tool(monkeypatch, 404, {"detail": "Not found"}))
    d = Dispatcher(invocation_context=_make_ctx(), registry=_registry(tool), execution_id="e1")  # type: ignore[arg-type]
    result = await d.dispatch(tool.name, {"name": "Weekend dinner"})
    assert result.ok is False
    assert result.error_type == "HTTPStatusError"
    assert result.status_code == 404


async def test_rest_success_is_returned(monkeypatch: pytest.MonkeyPatch) -> None:
    tool = await rest_tool(monkeypatch, 201, {"id": "rule-1"})
    d = Dispatcher(invocation_context=_make_ctx(), registry=_registry(tool), execution_id="e1")  # type: ignore[arg-type]
    result = await d.dispatch(tool.name, {"name": "Weekend dinner"})
    assert result.ok is True
    assert result.response == {"id": "rule-1"}


async def test_on_error_callback_sees_the_http_status_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: list[Exception] = []

    def on_error(tool: BaseTool, args: dict[str, Any], tool_context: Any, error: Exception) -> Any:
        seen.append(error)
        return {"recovered": True}

    tool = await rest_tool(monkeypatch, 400, VALIDATION_ERROR)
    agent = _FakeAgent(canonical_on_tool_error_callbacks=[on_error])
    d = Dispatcher(invocation_context=_make_ctx(agent), registry=_registry(tool), execution_id="e1")  # type: ignore[arg-type]
    result = await d.dispatch(tool.name, {"name": "Weekend dinner"})
    assert result.ok is True
    assert result.response == {"recovered": True}
    assert isinstance(seen[0], HTTPStatusError)
    assert seen[0].status_code == 400


class _ResultTool(BaseTool):
    def __init__(self, result: Any) -> None:
        super().__init__(name="lookup", description="Returns a fixed result.")
        self._result = result

    async def run_async(self, *, args: dict[str, Any], tool_context: Any) -> Any:
        return self._result


class _FakeMcpTool(McpTool):
    def __init__(self, result: Any, *, output_schema: dict[str, Any] | None) -> None:
        spec = McpToolSpec(
            name="lookup", input_schema={"type": "object"}, output_schema=output_schema
        )
        super().__init__(mcp_tool=spec, mcp_session_manager=MagicMock())
        self._result = result

    async def run_async(self, *, args: dict[str, Any], tool_context: Any) -> Any:
        return self._result


_MCP_ERROR = {"content": [{"type": "text", "text": "Venue not found"}], "isError": True}


async def test_mcp_error_result_raises() -> None:
    tool = _FakeMcpTool(_MCP_ERROR, output_schema=None)
    d = Dispatcher(invocation_context=_make_ctx(), registry=_registry(tool), execution_id="e1")  # type: ignore[arg-type]
    result = await d.dispatch("lookup", {})
    assert result.ok is False
    assert result.error_type == "McpToolError"
    assert result.error_message == "Tool `lookup` failed: Venue not found"
    assert result.response == _MCP_ERROR


async def test_mcp_error_raises_through_the_artifact_wrapper() -> None:
    tool = ToolResultArtifactTool(_FakeMcpTool(_MCP_ERROR, output_schema=None))
    d = Dispatcher(invocation_context=_make_ctx(), registry=_registry(tool), execution_id="e1")  # type: ignore[arg-type]
    result = await d.dispatch("lookup", {})
    assert result.ok is False
    assert result.error_type == "McpToolError"
    assert result.error_message == "Tool `lookup` failed: Venue not found"


@pytest.mark.parametrize("value", [{"error": "Nothing matched"}, _MCP_ERROR])
async def test_other_tools_returning_an_error_shape_are_left_alone(value: Any) -> None:
    tool = _ResultTool(value)
    d = Dispatcher(invocation_context=_make_ctx(), registry=_registry(tool), execution_id="e1")  # type: ignore[arg-type]
    result = await d.dispatch("lookup", {})
    assert result.ok is True
    assert result.response == value


_MCP_RESULT = {
    "content": [{"type": "text", "text": '{"id": "b1"}'}],
    "structuredContent": {"id": "b1"},
    "isError": False,
}


async def test_mcp_tool_with_output_schema_keeps_the_result_envelope() -> None:
    seen: list[Any] = []

    def after(tool: BaseTool, args: dict[str, Any], tool_context: Any, tool_response: Any) -> Any:
        seen.append(tool_response)
        return None

    tool = ToolResultArtifactTool(_FakeMcpTool(_MCP_RESULT, output_schema={"type": "object"}))
    ctx = _make_ctx(_FakeAgent(canonical_after_tool_callbacks=[after]))
    d = Dispatcher(invocation_context=ctx, registry=_registry(tool), execution_id="e1")  # type: ignore[arg-type]
    result = await d.dispatch("lookup", {})
    assert result.ok is True
    assert result.response == _MCP_RESULT
    assert seen == [_MCP_RESULT]  # Callbacks still see ADK's result.
    # The artifact holds what code got, so reloading it gives the same value.
    [key] = await ctx.artifact_service.list_artifact_keys(app_name="a", user_id="u", session_id="s")
    saved = await ctx.artifact_service.load_artifact(
        app_name="a", user_id="u", session_id="s", filename=key
    )
    assert saved is not None and saved.inline_data is not None
    assert json.loads(saved.inline_data.data or b"") == _MCP_RESULT


async def test_mcp_tool_without_output_schema_returns_the_whole_result() -> None:
    tool = _FakeMcpTool(_MCP_RESULT, output_schema=None)
    d = Dispatcher(invocation_context=_make_ctx(), registry=_registry(tool), execution_id="e1")  # type: ignore[arg-type]
    result = await d.dispatch("lookup", {})
    assert result.response == _MCP_RESULT


class _SlackToolset(BaseToolset):
    name = "slack"

    async def get_tools(self, readonly_context: Any = None) -> list[BaseTool]:
        return []


def _recorder() -> tuple[list[ToolCall], Any]:
    calls: list[ToolCall] = []

    async def on_tool_call(invocation_context: Any, call: ToolCall) -> None:
        calls.append(call)

    return calls, on_tool_call


async def test_on_tool_call_hears_a_call_by_its_dotted_path() -> None:
    ns = namespacing.build([ResolvedTool(tool=_EchoTool(), toolset=_SlackToolset())])
    calls, on_tool_call = _recorder()
    d = Dispatcher(
        invocation_context=_make_ctx(),  # type: ignore[arg-type]
        registry=namespacing.Registry(ns),
        execution_id="e1",
        on_tool_call=on_tool_call,
    )
    await d.dispatch("slack.echo", {"x": 1})
    assert len(calls) == 1
    call = calls[0]
    assert (call.execution_id, call.path, call.ok, call.error_type) == (
        "e1",
        "slack.echo",
        True,
        None,
    )
    assert (call.args, call.response) == ({"x": 1}, {"echoed": {"x": 1}})
    assert call.duration_seconds >= 0


async def test_on_tool_call_hears_an_unknown_tool_by_its_name() -> None:
    calls, on_tool_call = _recorder()
    d = Dispatcher(
        invocation_context=_make_ctx(),  # type: ignore[arg-type]
        registry=_registry(_EchoTool()),
        execution_id="e1",
        on_tool_call=on_tool_call,
    )
    await d.dispatch("slack.missing", {"channel": "general"})
    assert [(c.path, c.ok, c.error_type, c.args) for c in calls] == [
        ("slack.missing", False, "ToolNotFound", {"channel": "general"})
    ]


async def test_on_tool_call_hears_an_http_error_with_its_status_and_body(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tool = await rest_tool(monkeypatch, 400, VALIDATION_ERROR)
    calls, on_tool_call = _recorder()
    d = Dispatcher(
        invocation_context=_make_ctx(),  # type: ignore[arg-type]
        registry=_registry(tool),
        execution_id="e1",
        on_tool_call=on_tool_call,
    )
    await d.dispatch(tool.name, {"name": "Weekend dinner"})
    assert [(c.ok, c.error_type, c.status_code, c.response, c.args) for c in calls] == [
        (False, "HTTPStatusError", 400, VALIDATION_ERROR, {"name": "Weekend dinner"})
    ]


async def test_on_tool_call_hears_an_mcp_error_with_its_result() -> None:
    calls, on_tool_call = _recorder()
    d = Dispatcher(
        invocation_context=_make_ctx(),  # type: ignore[arg-type]
        registry=_registry(_FakeMcpTool(_MCP_ERROR, output_schema=None)),
        execution_id="e1",
        on_tool_call=on_tool_call,
    )
    await d.dispatch("lookup", {"venue": "Hall"})
    assert [(c.ok, c.error_type, c.status_code, c.response) for c in calls] == [
        (False, "McpToolError", None, _MCP_ERROR)
    ]


async def test_on_tool_call_hears_a_timeout() -> None:
    calls, on_tool_call = _recorder()
    d = Dispatcher(
        invocation_context=_make_ctx(),  # type: ignore[arg-type]
        registry=_registry(_SleepTool()),
        execution_id="e1",
        on_tool_call=on_tool_call,
    )
    await d.dispatch("sleepy", {"delay": 0.5}, timeout=0.05)
    assert [(c.ok, c.error_type, c.response) for c in calls] == [(False, "TimeoutError", None)]
    assert calls[0].duration_seconds >= 0.05


async def test_on_tool_call_errors_dont_break_the_call() -> None:
    async def on_tool_call(invocation_context: Any, call: ToolCall) -> None:
        raise RuntimeError("hook failed")

    d = Dispatcher(
        invocation_context=_make_ctx(),  # type: ignore[arg-type]
        registry=_registry(_EchoTool()),
        execution_id="e1",
        on_tool_call=on_tool_call,
    )
    result = await d.dispatch("echo", {"x": 1})
    assert result.ok is True
    assert result.response == {"echoed": {"x": 1}}
