# SPDX-FileCopyrightText: 2025-present Agenta <hello@buildagenta.com>
#
# SPDX-License-Identifier: Apache-2.0
"""Approvals for code blocks with calls that need the person's confirmation.

A block runs as the person approved it, or none of its calls run. Before it runs,
``used_tools`` finds the tools its code uses. If none needs confirmation now
(``check_require_confirmation``), the block runs normally.

Otherwise the block runs once with every call held, even reads: each is logged and
answers with a placeholder, which code can print but not use. A read that ran before
a held change would return old values, and a change that ran before the person rejected
the block couldn't be undone. If the block finishes, it asks the person once, through
ADK's ``request_confirmation``, listing the calls that need approval. The run pauses
there, so everything the run's blocks did is saved in session state.

Once the person answers, ADK runs ``execute_code`` again. A fresh sandbox replays the
run's earlier blocks with every call answered from the log, to rebuild their variables.
If the person approved, this block then runs for real. A held call runs when the code
makes it again, so code that takes another path than it did with placeholders stops
before a call the person didn't see. It also stops at the first failure. If they rejected
it, none of its calls run.

Random values and times would change a call's arguments between runs, so when any of the
turn's tools can need approval, each block keeps the ones from its first run.

Code can hide a tool from ``used_tools``. The first call that turns out to need approval
is held then, and so is every call after it, but the ones before it have run.
"""

from __future__ import annotations

import json
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import asdict, dataclass
from typing import Any

from google.adk.tools.base_tool import BaseTool
from google.adk.tools.tool_context import ToolContext

from adk_code_mode.runtime.protocol import RunFrame
from adk_code_mode.tools.dispatcher import DispatchResult, LoggedCall

# Session state: the run's blocks while a block waits for approval
STATE_KEY = "adk_code_mode:approval"

# Messages for the model
WAITING = "This block is waiting for the person's approval."
STILL_WAITING = (
    "An earlier block is waiting for the person's approval. Wait for their answer before "
    "running more code."
)
NOTHING_WAITING = "This code isn't waiting for approval, so nothing ran."
NOT_REBUILT = (
    "The sandbox failed before this block's waiting calls ran, so none of them did, and "
    "the variables from earlier blocks are lost. You can run the code again."
)
VARIABLES_LOST = "The sandbox then failed, so the variables from earlier blocks are lost."

# Headings for the model, each above a list of a block's calls
NOT_ASKED = (
    "This block uses tools that need the person's approval ({tools}), so its calls wait for "
    "their answer. They weren't asked, because the block has to finish without an error "
    "first. What happened to its calls:"
)
REJECTED = (
    "The person rejected this block, so the calls that waited for their answer didn't run. "
    "What happened to its calls:"
)
ANSWERED = "What happened to this block's calls:"
OUTPUT_LOST = (
    "The sandbox failed while running this block, so its output and variables are lost. Don't "
    "repeat the calls that ran. What happened to its calls:"
)


@dataclass(frozen=True)
class PendingWrite:
    """One call waiting for the person's approval."""

    tool: BaseTool
    path: str
    """The tool's dotted path in the sandbox, e.g. ``"issues.create"``."""
    args: dict[str, Any]


@dataclass(frozen=True)
class ApprovalRequest:
    """What a block asks the person with, through ADK's ``request_confirmation``."""

    hint: str
    payload: dict[str, Any]


ApprovalRequestCallback = Callable[[ToolContext, list[PendingWrite]], Awaitable[ApprovalRequest]]


@dataclass(frozen=True)
class LoggedBlock:
    """One block the run executed and every call it made."""

    run: RunFrame
    calls: list[LoggedCall]

    @property
    def waiting(self) -> bool:
        """Whether any of the block's calls was held."""
        return any(call.result.pending for call in self.calls)

    @property
    def needing_approval(self) -> list[LoggedCall]:
        """The calls the person must approve, in the order the block made them."""
        return [call for call in self.calls if call.result.needs_approval]


def save(call_id: str, blocks: list[LoggedBlock]) -> dict[str, Any]:
    """Serialize the run's blocks for session state while ``call_id`` waits for approval."""
    return {"call_id": call_id, "blocks": [asdict(block) for block in blocks]}


def load(saved: Any, call_id: str) -> list[LoggedBlock] | None:
    """Read back the blocks ``save`` stored for ``call_id``, or ``None`` if there are none."""
    if not isinstance(saved, dict) or saved.get("call_id") != call_id:
        return None
    return [
        LoggedBlock(
            run=RunFrame(**block["run"]),
            calls=[
                LoggedCall(
                    name=call["name"], args=call["args"], result=DispatchResult(**call["result"])
                )
                for call in block["calls"]
            ],
        )
        for block in saved["blocks"]
    ]


async def default_request(tool_context: ToolContext, writes: list[PendingWrite]) -> ApprovalRequest:
    """List each call with its arguments, for clients that render their own approval."""
    lines = [
        f"{index}. {format_write(write.path, write.args)}" for index, write in enumerate(writes, 1)
    ]
    return ApprovalRequest(
        hint="\n".join(["Approve these changes?", *lines]),
        payload={"writes": [{"tool": write.path, "args": write.args} for write in writes]},
    )


def describe_calls(heading: str, calls: Sequence[LoggedCall], *, rejected: bool = False) -> str:
    """List a block's calls for the model, with what happened to each one."""
    lines = [
        f"- {format_write(call.name, call.args)}: {_outcome(call, rejected)}" for call in calls
    ]
    return "\n".join([heading, *lines])


def _outcome(call: LoggedCall, rejected: bool) -> str:
    if rejected and call.result.needs_approval:
        return "rejected"
    if call.result.pending:
        return "didn't run"
    if call.result.ok:
        return "ran"
    return f"{call.result.error_type}: {call.result.error_message}"


def format_write(path: str, args: dict[str, Any]) -> str:
    """Render a call, e.g. ``issues.create(title="Bug")``."""
    rendered = ", ".join(
        f"{key}={json.dumps(value, ensure_ascii=False)}" for key, value in args.items()
    )
    return f"{path}({rendered})"


__all__ = [
    "ANSWERED",
    "NOTHING_WAITING",
    "NOT_ASKED",
    "NOT_REBUILT",
    "OUTPUT_LOST",
    "REJECTED",
    "STATE_KEY",
    "STILL_WAITING",
    "VARIABLES_LOST",
    "WAITING",
    "ApprovalRequest",
    "ApprovalRequestCallback",
    "LoggedBlock",
    "PendingWrite",
    "default_request",
    "describe_calls",
    "format_write",
    "load",
    "save",
]
