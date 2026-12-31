# SPDX-FileCopyrightText: 2025-present Agenta <hello@buildagenta.com>
#
# SPDX-License-Identifier: Apache-2.0
"""End-to-end tests for blocks with calls that need the person's approval.

Drives a real ``Runner`` with a canned LLM through ADK's own confirmation flow: the
block's first pass asks once, the run pauses, and the answer resumes it.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Callable
from pathlib import Path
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
    """A fake issue tracker: a read, and two changes, one of which needs confirmation."""

    def __init__(
        self,
        *,
        failing_title: str | None = None,
        confirm_reads: bool = False,
        confirm_creates: bool | Callable[..., bool] = True,
    ) -> None:
        self.created: list[str] = []
        self.reads = 0
        self._failing_title = failing_title
        self._confirm_reads = confirm_reads
        self._confirm_creates = confirm_creates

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
            FunctionTool(list_issues, require_confirmation=self._confirm_reads),
            FunctionTool(create_issue, require_confirmation=self._confirm_creates),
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


def _listed(events: list[Any]) -> list[dict[str, Any]]:
    """The calls the one approval in ``events`` asks for."""
    (request,) = _confirmation_requests(events)
    assert request.args is not None
    writes = request.args["toolConfirmation"]["payload"]["writes"]
    assert isinstance(writes, list)
    return writes


@pytest.mark.asyncio
async def test_a_block_asks_once_and_runs_every_call_in_order_once_approved() -> None:
    issues = _Issues()
    chat = _Chat(
        issues,
        "from tools import add_label, create_issue, list_issues\n"
        "print(list_issues())\n"
        "add_label(title='first')\n"
        "a = create_issue(title='A')\n"
        "print(list_issues())\n"
        "b = create_issue(title='B')\n"
        "print(a, b['id'])\n",
    )

    events = await chat.start()
    # Only what needs approval is listed, but nothing has run.
    assert _listed(events) == [
        {"tool": "create_issue", "args": {"title": "A"}},
        {"tool": "create_issue", "args": {"title": "B"}},
    ]
    (request,) = _confirmation_requests(events)
    assert request.args is not None
    hint = request.args["toolConfirmation"]["hint"]
    assert hint.startswith('Approve these changes?\n1. create_issue(title="A")')
    assert issues.created == []
    assert issues.reads == 0
    # The run pauses: the model isn't called again until the person answers.
    assert not any(part.text for event in events for part in event.content.parts)

    events = await chat.answer(events, confirmed=True)
    assert issues.created == ["label first", "A", "B"]
    result = _last_result(events)
    assert result["stdout"] == "[]\n['label first', 'A']\n{'id': 2} 3\n"
    assert result["stderr"] == ""
    assert _confirmation_requests(events) == []


@pytest.mark.asyncio
async def test_a_block_without_a_tool_that_needs_approval_runs_normally() -> None:
    issues = _Issues()
    chat = _Chat(
        issues,
        "from tools import add_label, create_issue, list_issues\n"
        "add_label(title='first')\n"
        "for title in list_issues():\n"
        "    add_label(title=title)\n"
        "print(len(list_issues()))\n",
    )

    events = await chat.start()
    assert _confirmation_requests(events) == []
    assert issues.created == ["label first", "label label first"]
    assert _last_result(events)["stdout"] == "2\n"


@pytest.mark.asyncio
async def test_a_call_that_uses_another_calls_result_stops_the_block_before_anything_runs() -> None:
    issues = _Issues()
    chat = _Chat(
        issues,
        "import json\n"
        "from tools import add_label, create_issue\n"
        "add_label(title='first')\n"
        "a = create_issue(title='A')\n"
        "print(a['id'], json.dumps(a))\n"
        "add_label(title=f\"Child of {a['id']}\")\n",
    )

    events = await chat.start()
    assert _confirmation_requests(events) == []
    assert issues.created == []
    result = _last_result(events)
    assert result["stdout"] == (
        "<result of create_issue #2>['id'] \"<result of create_issue #2>\"\n"
    )
    assert "<result of create_issue #2> isn't available" in result["stderr"]
    assert "then use its result in the next" in result["stderr"]
    assert "tools that need the person's approval (create_issue)" in result["stderr"]
    assert result["stderr"].endswith(
        "What happened to its calls:\n"
        '- add_label(title="first"): didn\'t run\n'
        '- create_issue(title="A"): didn\'t run'
    )


@pytest.mark.asyncio
async def test_a_change_that_uses_a_read_after_another_change_gets_the_new_value() -> None:
    issues = _Issues()
    chat = _Chat(
        issues,
        "from tools import create_issue, list_issues\n"
        "create_issue(title='A')\n"
        "count = len(list_issues())\n"
        "create_issue(title=f'After {count}')\n",
        "create_issue(title='A')\n",
        "count = len(list_issues())\n",
        "create_issue(title=f'After {count}')\n",
    )

    # In one block, nothing runs and the person isn't asked. Split up, they are.
    events = await chat.start()
    assert _listed(events) == [{"tool": "create_issue", "args": {"title": "A"}}]
    assert issues.created == []
    assert issues.reads == 0

    events = await chat.answer(events, confirmed=True)
    assert _listed(events) == [{"tool": "create_issue", "args": {"title": "After 1"}}]
    await chat.answer(events, confirmed=True)
    assert issues.created == ["A", "After 1"]


@pytest.mark.asyncio
async def test_a_result_used_in_a_condition_stops_the_block() -> None:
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
    assert "<result of create_issue #1> isn't available" in _last_result(events)["stderr"]


@pytest.mark.parametrize(
    "check",
    [
        "found is None",
        "isinstance(found, list)",
        "type(found) is list",
        "callable(found)",
        "hasattr(found, 'append')",
        "str(found) == '[]'",
        "'A' in f'{found}'",
        "is_list(found)",
    ],
)
@pytest.mark.asyncio
async def test_a_check_on_a_result_stops_the_block_before_asking(check: str) -> None:
    issues = _Issues()
    chat = _Chat(
        issues,
        "def is_list(value):\n    return isinstance(value, list)\n",
        "from tools import create_issue, list_issues\n"
        "found = list_issues()\n"
        f"create_issue(title='yes' if {check} else 'no')\n",
    )

    events = await chat.start()
    assert _confirmation_requests(events) == []
    assert "isn't available" in _last_result(events)["stderr"]
    assert issues.created == []


@pytest.mark.asyncio
async def test_matching_on_a_result_stops_the_block_before_asking() -> None:
    issues = _Issues()
    chat = _Chat(
        issues,
        "from tools import create_issue, list_issues\n"
        "match list_issues():\n"
        "    case []:\n"
        "        create_issue(title='yes')\n"
        "    case _:\n"
        "        create_issue(title='no')\n",
    )

    events = await chat.start()
    assert _confirmation_requests(events) == []
    assert issues.created == []


@pytest.mark.asyncio
async def test_a_call_the_person_didnt_see_never_runs() -> None:
    issues = _Issues()
    chat = _Chat(
        issues,
        "from tools import create_issue, list_issues\n"
        "create_issue(title='A')\n"
        "text = f'{list_issues()}'\n"
        "create_issue(title='has issues' if text.startswith('[') else 'none')\n"
        "create_issue(title='B')\n",
    )

    waiting = await chat.start()
    assert [write["args"]["title"] for write in _listed(waiting)] == ["A", "none", "B"]
    events = await chat.answer(waiting, confirmed=True)
    assert issues.created == ["A"]
    stderr = _last_result(events)["stderr"]
    assert "ReplayMismatch" in stderr
    assert 'create_issue(title="A"): ran' in stderr
    assert 'create_issue(title="none"): didn\'t run' in stderr
    assert 'create_issue(title="B"): didn\'t run' in stderr


@pytest.mark.asyncio
async def test_approved_calls_stop_at_the_blocks_time_limit() -> None:
    created: list[str] = []

    async def create_issue(title: str) -> None:
        """Create an issue."""
        created.append(title)
        await asyncio.sleep(0.6)

    class _SlowIssues(_Issues):
        def tools(self) -> list[FunctionTool]:
            return [FunctionTool(create_issue, require_confirmation=True)]

    chat = _Chat(
        _SlowIssues(),
        "from tools import create_issue\nfor title in 'ABCD':\n    create_issue(title=title)\n",
        timeout_seconds=1,
    )

    waiting = await chat.start()
    started = time.monotonic()
    events = await chat.answer(waiting, confirmed=True)
    assert time.monotonic() - started < 2
    assert created == ["A", "B"]
    stderr = _last_result(events)["stderr"]
    assert "ran for longer than 1s" in stderr
    assert 'create_issue(title="A"): ran' in stderr
    assert 'create_issue(title="B"): Stopped' in stderr
    assert 'create_issue(title="C"): didn\'t run' in stderr


@pytest.mark.parametrize(
    "value",
    [
        "uuid.uuid4()",
        "uuid.uuid1()",
        "random.random()",
        "random.SystemRandom().random()",
        "secrets.token_hex()",
        "os.urandom(8).hex()",
        "time.time()",
        "time.time_ns()",
        "time.strftime('%X')",
        "datetime.now()",
        "datetime.now(timezone.utc)",
        "date.today()",
    ],
)
@pytest.mark.asyncio
async def test_random_values_and_times_are_the_same_once_approved(value: str) -> None:
    issues = _Issues()
    chat = _Chat(
        issues,
        "import os, random, secrets, time, uuid\n"
        "from datetime import date, datetime, timezone\n"
        f"earlier = str({value})\n",
        "from tools import create_issue\n"
        "create_issue(title=earlier)\n"
        f"create_issue(title=str({value}))\n"
        "print('finished')\n",
    )

    waiting = await chat.start()
    titles = [write["args"]["title"] for write in _listed(waiting)]
    await asyncio.sleep(0.01)
    events = await chat.answer(waiting, confirmed=True)
    assert issues.created == titles
    assert _last_result(events) == {"stdout": "finished\n", "stderr": "", "output_files": []}


@pytest.mark.asyncio
async def test_code_can_time_itself_and_reads_the_same_times_once_approved() -> None:
    issues = _Issues()
    chat = _Chat(
        issues,
        "import time\n"
        "start = time.time()\n"
        "time.sleep(0.2)\n"
        "print(0.2 <= time.time() - start < 1)\n",
        "from tools import create_issue\n"
        "before = time.time()\n"
        "loops = 0\n"
        "while time.time() - before < 0.2:\n"
        "    time.sleep(0.01)\n"
        "    loops += 1\n"
        "create_issue(title=f'{loops} loops in {time.time() - before}, {before - start} later')\n"
        "print('finished')\n",
    )

    waiting = await chat.start()
    earlier = [
        response.response["stdout"]
        for event in waiting
        for response in event.get_function_responses()
    ]
    assert earlier[0] == "True\n"
    titles = [write["args"]["title"] for write in _listed(waiting)]
    events = await chat.answer(waiting, confirmed=True)
    assert issues.created == titles
    assert _last_result(events)["stdout"] == "finished\n"


@pytest.mark.asyncio
async def test_code_can_wait_for_a_time_and_gets_new_values_in_each_block() -> None:
    issues = _Issues()
    values = "print(random.random(), uuid.uuid4(), time.time())\n"
    chat = _Chat(
        issues,
        "import random, time, uuid\n"
        "until = time.time() + 0.2\n"
        "while time.time() < until:\n"
        "    time.sleep(0.05)\n" + values,
        values,
    )

    events = await chat.start()
    first, second = [
        response.response["stdout"].split()
        for event in events
        for response in event.get_function_responses()
    ]
    assert all(a != b for a, b in zip(first, second, strict=True))


@pytest.mark.asyncio
async def test_calls_stop_at_the_first_failure() -> None:
    issues = _Issues(failing_title="A")
    chat = _Chat(
        issues,
        "from tools import add_label, create_issue\n"
        "add_label(title='first')\n"
        "for title in ['A', 'B']:\n"
        "    try:\n"
        "        create_issue(title=title)\n"
        "    except Exception as error:\n"
        "        print(error)\n",
    )

    events = await chat.answer(await chat.start(), confirmed=True)
    assert issues.created == ["label first"]
    stdout = _last_result(events)["stdout"]
    assert "can't create A" in stdout
    assert "NotRun: This call didn't run because an earlier one in the block failed" in stdout


@pytest.mark.asyncio
async def test_a_read_that_needs_approval_waits_and_the_next_block_can_use_it() -> None:
    issues = _Issues(confirm_reads=True)
    chat = _Chat(
        issues,
        "from tools import add_label, list_issues\n"
        "add_label(title='first')\n"
        "found = list_issues()\n"
        "print(found)\n",
        "for title in found:\n    add_label(title=title)\n",
    )

    events = await chat.start()
    assert _listed(events) == [{"tool": "list_issues", "args": {}}]
    assert issues.created == []
    assert issues.reads == 0

    await chat.answer(events, confirmed=True)
    assert issues.reads == 1
    assert issues.created == ["label first", "label label first"]


@pytest.mark.asyncio
async def test_rejecting_runs_nothing_in_the_block() -> None:
    issues = _Issues()
    chat = _Chat(
        issues,
        "from tools import add_label, create_issue, list_issues\nexisting = list_issues()\n",
        "add_label(title='first')\ncreate_issue(title='A')\nadd_label(title='second')\n",
        "print('still here', existing)\n",
    )

    events = await chat.answer(await chat.start(), confirmed=False)
    assert issues.created == []
    assert issues.reads == 1
    rejected, after = [
        response.response for event in events for response in event.get_function_responses()
    ]
    assert rejected["stdout"] == ""
    assert rejected["stderr"] == (
        "The person rejected this block, so the calls that waited for their answer didn't run. "
        "What happened to its calls:\n"
        '- add_label(title="first"): didn\'t run\n'
        '- create_issue(title="A"): rejected\n'
        '- add_label(title="second"): didn\'t run'
    )
    # The variables from the blocks before it stay.
    assert after["stdout"] == "still here []\n"


@pytest.mark.asyncio
async def test_rejecting_says_when_the_earlier_variables_are_lost(tmp_path: Path) -> None:
    issues = _Issues()
    chat = _Chat(
        issues,
        _dies_the_second_time(tmp_path / "ran"),
        "from tools import create_issue\ncreate_issue(title='A')\n",
    )

    events = await chat.answer(await chat.start(), confirmed=False)
    assert issues.created == []
    assert _last_result(events)["stderr"].endswith("variables from earlier blocks are lost.")


@pytest.mark.asyncio
async def test_calls_that_turn_out_not_to_need_approval_run_without_asking() -> None:
    issues = _Issues(confirm_creates=lambda title: title == "big")
    chat = _Chat(
        issues,
        "from tools import create_issue\nsmall = create_issue(title='small')\nprint(small)\n",
        "print(small['id'])\ncreate_issue(title='small')\ncreate_issue(title='big')\n",
    )

    events = await chat.start()
    assert issues.created == ["small"]
    assert _last_result(events[:-1])["stdout"] == "{'id': 1}\n"
    assert _listed(events) == [{"tool": "create_issue", "args": {"title": "big"}}]

    events = await chat.answer(events, confirmed=True)
    assert issues.created == ["small", "small", "big"]
    assert _last_result(events)["stdout"] == "1\n"


@pytest.mark.asyncio
async def test_a_function_from_an_earlier_block_can_ask() -> None:
    issues = _Issues()
    chat = _Chat(
        issues,
        "from tools import add_label, create_issue\n"
        "def create(title):\n"
        "    create_issue(title=title)\n",
        "add_label(title='first')\ncreate('A')\n",
    )

    events = await chat.start()
    assert _listed(events) == [{"tool": "create_issue", "args": {"title": "A"}}]
    assert issues.created == []
    await chat.answer(events, confirmed=True)
    assert issues.created == ["label first", "A"]


_HIDDEN = (
    "import tools\n"
    "tools.add_label(title='first')\n"
    "print(getattr(tools, 'create_' + 'issue')(title='A'))\n"
    "print(tools.list_issues())\n"
)


@pytest.mark.asyncio
async def test_a_hidden_call_is_held_with_everything_after_it() -> None:
    issues = _Issues()
    chat = _Chat(issues, _HIDDEN)

    events = await chat.start()
    assert _listed(events) == [{"tool": "create_issue", "args": {"title": "A"}}]
    assert issues.created == ["label first"]
    assert issues.reads == 0

    events = await chat.answer(events, confirmed=True)
    assert issues.created == ["label first", "A"]
    assert _last_result(events)["stdout"] == "{'id': 2}\n['label first', 'A']\n"


@pytest.mark.asyncio
async def test_a_hidden_calls_block_says_what_ran() -> None:
    issues = _Issues()
    chat = _Chat(issues, _HIDDEN)
    outcomes = '- add_label(title="first"): ran\n- create_issue(title="A"): {}\n- list_issues(): didn\'t run'

    events = await chat.answer(await chat.start(), confirmed=False)
    assert issues.created == ["label first"]
    assert _last_result(events)["stderr"].endswith(outcomes.format("rejected"))

    chat = _Chat(issues, f"{_HIDDEN}raise ValueError('oops')\n")
    stderr = _last_result(await chat.start())["stderr"]
    assert "tools that need the person's approval (create_issue)" in stderr
    assert stderr.endswith(outcomes.format("didn't run"))


@pytest.mark.asyncio
async def test_code_that_fails_after_its_calls_ran_says_they_did() -> None:
    issues = _Issues()
    chat = _Chat(
        issues,
        "from tools import create_issue\nprint(create_issue(title='A')['missing'])\n",
    )

    events = await chat.answer(await chat.start(), confirmed=True)
    assert issues.created == ["A"]
    stderr = _last_result(events)["stderr"]
    assert "KeyError: 'missing'" in stderr
    assert stderr.endswith('calls:\n- create_issue(title="A"): ran')


def _dies_the_second_time(flag: Path) -> str:
    """Code that ends its sandbox when a replay runs it again."""
    return (
        "import os, pathlib\n"
        f"flag = pathlib.Path({str(flag)!r})\n"
        "if flag.exists():\n"
        "    os._exit(1)\n"
        "flag.touch()\n"
    )


@pytest.mark.asyncio
async def test_calls_dont_run_when_the_sandbox_fails_before_them(tmp_path: Path) -> None:
    issues = _Issues()
    chat = _Chat(
        issues,
        _dies_the_second_time(tmp_path / "ran"),
        "from tools import create_issue\ncreate_issue(title='A')\n",
    )

    events = await chat.answer(await chat.start(), confirmed=True)
    assert issues.created == []
    assert "before this block's waiting calls ran" in _last_result(events)["stderr"]


@pytest.mark.asyncio
async def test_a_sandbox_that_fails_after_the_calls_says_they_ran(tmp_path: Path) -> None:
    issues = _Issues()
    chat = _Chat(
        issues,
        "from tools import create_issue\ncreate_issue(title='A')\n"
        + _dies_the_second_time(tmp_path / "ran"),
    )

    events = await chat.answer(await chat.start(), confirmed=True)
    assert issues.created == ["A"]
    stderr = _last_result(events)["stderr"]
    assert "Don't repeat the calls that ran" in stderr
    assert stderr.endswith('- create_issue(title="A"): ran')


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
