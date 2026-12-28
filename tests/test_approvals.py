# SPDX-FileCopyrightText: 2025-present Agenta <hello@buildagenta.com>
#
# SPDX-License-Identifier: Apache-2.0
"""End-to-end tests for blocks whose writes need the person's approval.

Drives a real ``Runner`` with a canned LLM through ADK's own confirmation flow: the
block's dry run asks once, the run pauses, and the answer resumes it.
"""

from __future__ import annotations

from typing import Any

import pytest
from google.adk.agents import LlmAgent
from google.adk.artifacts.in_memory_artifact_service import InMemoryArtifactService
from google.adk.runners import Runner
from google.adk.sessions.in_memory_session_service import InMemorySessionService
from google.adk.tools.function_tool import FunctionTool
from google.adk.tools.tool_context import ToolContext
from google.genai import types as genai_types

from adk_code_mode import ApprovalRequest, ExecuteCodeTool, PendingWrite

from ._fake_runtime import FakeRuntime
from .test_agent_with_fake_llm import _execute_code_response, _FakeLlm, _text_response

_CONFIRMATION = "adk_request_confirmation"


class _Issues:
    """A fake issue tracker: one read, one write that needs confirmation."""

    def __init__(self, *, failing_title: str | None = None) -> None:
        self.created: list[str] = []
        self.reads = 0
        self._failing_title = failing_title

    def tools(self) -> list[FunctionTool]:
        def list_issues() -> list[str]:
            """List the issues."""
            self.reads += 1
            return list(self.created)

        def create_issue(title: str) -> dict[str, Any]:
            """Create an issue."""
            if title == self._failing_title:
                raise RuntimeError(f"can't create {title}")
            self.created.append(title)
            return {"id": len(self.created)}

        def add_label(title: str) -> None:
            """Add a label, which doesn't need confirmation."""
            self.created.append(f"label {title}")

        return [
            FunctionTool(list_issues),
            FunctionTool(create_issue, require_confirmation=True),
            FunctionTool(add_label),
        ]


class _Chat:
    def __init__(self, issues: _Issues, *blocks: str, **options: Any) -> None:
        llm = _FakeLlm(
            responses=[
                *(
                    _execute_code_response(code, call_id=f"call-{n}")
                    for n, code in enumerate(blocks)
                ),
                _text_response("Done."),
            ]
        )
        agent = LlmAgent(
            name="agent",
            model=llm,
            tools=[ExecuteCodeTool(tools=issues.tools(), backend=FakeRuntime(), **options)],
        )
        self.runner = Runner(
            app_name="app",
            agent=agent,
            session_service=InMemorySessionService(),
            artifact_service=InMemoryArtifactService(),
        )

    async def send(self, *parts: genai_types.Part) -> list[Any]:
        session = await self.runner.session_service.get_session(
            app_name="app", user_id="u", session_id="s"
        )
        if session is None:
            await self.runner.session_service.create_session(
                app_name="app", user_id="u", session_id="s"
            )
        message = genai_types.Content(role="user", parts=list(parts))
        return [
            event
            async for event in self.runner.run_async(
                user_id="u", session_id="s", new_message=message
            )
        ]

    async def start(self) -> list[Any]:
        return await self.send(genai_types.Part(text="go"))

    async def answer(self, events: list[Any], *, confirmed: bool) -> list[Any]:
        (request,) = _confirmation_requests(events)
        return await self.send(
            genai_types.Part(
                function_response=genai_types.FunctionResponse(
                    id=request.id, name=_CONFIRMATION, response={"confirmed": confirmed}
                )
            )
        )


def _confirmation_requests(events: list[Any]) -> list[genai_types.FunctionCall]:
    return [
        call
        for event in events
        for call in event.get_function_calls()
        if call.name == _CONFIRMATION
    ]


def _last_result(events: list[Any]) -> Any:
    results = [
        response.response
        for event in events
        for response in event.get_function_responses()
        if response.name == "execute_code"
    ]
    return results[-1]


@pytest.mark.asyncio
async def test_a_block_with_several_writes_asks_once_and_runs_them_as_shown() -> None:
    issues = _Issues()
    chat = _Chat(
        issues,
        "from tools import create_issue, list_issues\n"
        "print(len(list_issues()))\n"
        "a = create_issue(title='A')\n"
        "b = create_issue(title='B')\n"
        "print(a, b['id'])\n",
    )

    events = await chat.start()
    (request,) = _confirmation_requests(events)
    assert request.args is not None
    confirmation = request.args["toolConfirmation"]
    assert confirmation["payload"] == {
        "writes": [
            {"tool": "create_issue", "args": {"title": "A"}},
            {"tool": "create_issue", "args": {"title": "B"}},
        ]
    }
    assert confirmation["hint"].startswith('Approve these changes?\n1. create_issue(title="A")')
    assert issues.created == []
    # The run pauses: the model isn't called again until the person answers.
    assert not any(part.text for event in events for part in event.content.parts)

    events = await chat.answer(events, confirmed=True)
    assert issues.created == ["A", "B"]
    assert issues.reads == 1
    assert _last_result(events)["stdout"] == "0\n{'id': 1} 2\n"
    assert _confirmation_requests(events) == []


@pytest.mark.asyncio
async def test_a_write_that_depends_on_another_write_fails_the_dry_run() -> None:
    issues = _Issues()
    chat = _Chat(
        issues,
        "import json\n"
        "from tools import create_issue\n"
        "a = create_issue(title='A')\n"
        "print(a['id'], json.dumps(a))\n"
        "create_issue(title=f\"Child of {a['id']}\")\n",
    )

    events = await chat.start()
    assert _confirmation_requests(events) == []
    assert issues.created == []
    result = _last_result(events)
    assert result["stdout"] == (
        "<result of create_issue #1>['id'] \"<result of create_issue #1>\"\n"
    )
    assert "isn't available yet" in result["stderr"]
    assert "Move the calls that use it to the next execute_code block" in result["stderr"]
    assert "None of this block's writes ran" in result["stderr"]


@pytest.mark.asyncio
async def test_a_write_result_used_in_a_condition_fails_the_dry_run() -> None:
    issues = _Issues()
    chat = _Chat(
        issues,
        "from tools import create_issue\n"
        "a = create_issue(title='A')\n"
        "try:\n"
        "    if a:\n"
        "        print('created')\n"
        "except Exception:\n"
        "    pass\n",
    )

    events = await chat.start()
    assert _confirmation_requests(events) == []
    assert "isn't available yet" in _last_result(events)["stderr"]


@pytest.mark.asyncio
async def test_rejected_writes_raise_when_the_block_runs_again() -> None:
    issues = _Issues()
    chat = _Chat(issues, "from tools import create_issue\ncreate_issue(title='A')\n")

    events = await chat.answer(await chat.start(), confirmed=False)
    assert issues.created == []
    assert "Rejected: The person rejected this write" in _last_result(events)["stderr"]


@pytest.mark.asyncio
async def test_writes_stop_at_the_first_failure() -> None:
    issues = _Issues(failing_title="A")
    chat = _Chat(
        issues,
        "from tools import create_issue\n"
        "for title in ['A', 'B']:\n"
        "    try:\n"
        "        create_issue(title=title)\n"
        "    except Exception as error:\n"
        "        print(error)\n",
    )

    events = await chat.answer(await chat.start(), confirmed=True)
    assert issues.created == []
    stdout = _last_result(events)["stdout"]
    assert "can't create A" in stdout
    assert "NotRun: This write didn't run because an earlier write in the block failed" in stdout


_WRITES_THAT_DO_AND_DONT_ASK = (
    "from tools import add_label, create_issue, list_issues\n"
    "add_label(title='first')\n"
    "create_issue(title='A')\n"
    "print(len(list_issues()))\n"
    "try:\n"
    "    print(add_label(title='second'))\n"
    "except Exception as error:\n"
    "    print(error)\n"
)


@pytest.mark.asyncio
async def test_writes_after_one_that_waits_are_held_and_run_in_order() -> None:
    issues = _Issues()
    chat = _Chat(
        issues, _WRITES_THAT_DO_AND_DONT_ASK, is_write=lambda tool: tool.name != "list_issues"
    )

    events = await chat.start()
    (request,) = _confirmation_requests(events)
    assert request.args is not None
    # Only what needs approval is listed, and only what came before it has run.
    assert request.args["toolConfirmation"]["payload"] == {
        "writes": [{"tool": "create_issue", "args": {"title": "A"}}]
    }
    assert issues.created == ["label first"]
    assert issues.reads == 1

    await chat.answer(events, confirmed=True)
    assert issues.created == ["label first", "A", "label second"]


@pytest.mark.asyncio
async def test_a_held_write_doesnt_run_when_the_one_before_it_is_rejected() -> None:
    issues = _Issues()
    code = _WRITES_THAT_DO_AND_DONT_ASK.replace(
        "create_issue(title='A')\n",
        "try:\n    create_issue(title='A')\nexcept Exception:\n    pass\n",
    )
    chat = _Chat(issues, code, is_write=lambda tool: tool.name != "list_issues")

    events = await chat.answer(await chat.start(), confirmed=False)
    assert issues.created == ["label first"]
    assert "NotRun: This write didn't run" in _last_result(events)["stdout"]


@pytest.mark.asyncio
async def test_the_host_can_build_the_approval_request() -> None:
    async def build(tool_context: ToolContext, writes: list[PendingWrite]) -> ApprovalRequest:
        return ApprovalRequest(
            hint="Create it?",
            payload={
                "writes": [[write.tool.description, write.path, write.args] for write in writes]
            },
        )

    chat = _Chat(
        _Issues(),
        "from tools import create_issue\ncreate_issue(title='A')\n",
        build_approval_request=build,
    )

    (request,) = _confirmation_requests(await chat.start())
    assert request.args is not None
    confirmation = request.args["toolConfirmation"]
    assert confirmation["hint"] == "Create it?"
    assert confirmation["payload"] == {
        "writes": [["Create an issue.", "create_issue", {"title": "A"}]]
    }


@pytest.mark.asyncio
async def test_earlier_blocks_are_replayed_to_rebuild_their_variables() -> None:
    issues = _Issues()
    chat = _Chat(
        issues,
        "from tools import create_issue, list_issues\nexisting = list_issues()\nprint('read')\n",
        "created = create_issue(title=f'After {len(existing)}')\nprint(existing, created)\n",
    )

    events = await chat.answer(await chat.start(), confirmed=True)
    assert issues.created == ["After 0"]
    assert issues.reads == 1
    assert _last_result(events)["stdout"] == "[] {'id': 1}\n"
