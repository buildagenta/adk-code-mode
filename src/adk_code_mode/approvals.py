# SPDX-FileCopyrightText: 2025-present Agenta <hello@buildagenta.com>
#
# SPDX-License-Identifier: Apache-2.0
"""Approvals for code blocks that make writes.

A write is a call whose tool needs confirmation (``check_require_confirmation``), even
one that only reads, so the model is told about calls that need approval, not writes.
Every block runs as a dry run first: other calls run, and each write is held and answers
with a placeholder. A block with writes then asks the person once, through ADK's
``request_confirmation``, listing each write and its arguments. The run pauses
there, so everything the run's blocks did is saved in session state.

A change that doesn't need confirmation (``is_write``) is held too when it comes after a
write that does, so they run in order. It isn't listed, and runs whatever the person answers.

Once the person answers, ADK runs ``execute_code`` again with the same code. A fresh
sandbox replays the run's earlier blocks with every call answered from the log, to
rebuild their variables. The held writes then run in order, stopping at the first
failure, without the listed ones if the person rejected them. Last, this block is
replayed the same way, so the model gets the real output. A rejected write answers
with a placeholder again, not an error: the dry run showed that nothing else in the
block depends on its result, so the rest of the code runs.
"""

from __future__ import annotations

import json
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import asdict, dataclass
from typing import Any

from google.adk.tools.base_tool import BaseTool
from google.adk.tools.tool_context import ToolContext

from adk_code_mode.tools.dispatcher import DispatchResult, LoggedCall

# Session state: the run's blocks while a block waits for approval
STATE_KEY = "adk_code_mode:approval"

# Answers for writes that didn't run
REJECTED = DispatchResult(
    ok=False,
    error_type="Rejected",
    error_message="The person rejected this call, so it didn't run.",
    rejected=True,
)
NOT_RUN = DispatchResult(
    ok=False,
    error_type="NotRun",
    error_message="This call didn't run because an earlier one in the block failed.",
)

# Messages for the model
WAITING = "This block has calls waiting for the person's approval."
STILL_WAITING = (
    "An earlier block has calls waiting for the person's approval. Wait for their answer "
    "before running more code."
)
NOTHING_WAITING = "This code has no calls waiting for approval, so nothing ran."
NOT_REBUILT = (
    "The sandbox failed before this block's waiting calls ran, so none of them did, and "
    "the variables from earlier blocks are lost. You can run the code again."
)

# Headings for the model, each above a list of a block's held writes
NOT_ASKED = (
    "The person is only asked to approve a block's calls once it finishes without an "
    "error, so these didn't run:"
)
ANSWERED = "What happened to the calls that waited for the person's approval:"
OUTPUT_LOST = (
    "The person answered, but the sandbox failed while running the code again, so its "
    "output and variables are lost. Don't run the code again. What happened to its calls:"
)


@dataclass(frozen=True)
class PendingWrite:
    """One write waiting for the person's approval."""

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

    code: str
    calls: list[LoggedCall]

    @property
    def writes(self) -> list[LoggedCall]:
        """The block's writes that were held for approval, in the order it made them."""
        return [call for call in self.calls if call.result.pending]


def save(call_id: str, blocks: list[LoggedBlock]) -> dict[str, Any]:
    """Serialize the run's blocks for session state while ``call_id`` waits for approval."""
    return {"call_id": call_id, "blocks": [asdict(block) for block in blocks]}


def load(saved: Any, call_id: str) -> list[LoggedBlock] | None:
    """Read back the blocks ``save`` stored for ``call_id``, or ``None`` if there are none."""
    if not isinstance(saved, dict) or saved.get("call_id") != call_id:
        return None
    return [
        LoggedBlock(
            code=block["code"],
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
    """List each write as a call, with its arguments for clients that render their own approval."""
    lines = [
        f"{index}. {format_write(write.path, write.args)}" for index, write in enumerate(writes, 1)
    ]
    return ApprovalRequest(
        hint="\n".join(["Approve these changes?", *lines]),
        payload={"writes": [{"tool": write.path, "args": write.args} for write in writes]},
    )


def describe_writes(heading: str, writes: Sequence[LoggedCall]) -> str:
    """List a block's held writes for the model, with what happened to each one answered."""
    lines = [f"- {format_write(write.name, write.args)}{_outcome(write)}" for write in writes]
    return "\n".join([heading, *lines])


def _outcome(write: LoggedCall) -> str:
    if write.result.pending:
        return ""
    if write.result.ok:
        return ": ran"
    return f": {write.result.error_type}: {write.result.error_message}"


def format_write(path: str, args: dict[str, Any]) -> str:
    """Render a write as a call, e.g. ``issues.create(title="Bug")``."""
    rendered = ", ".join(
        f"{key}={json.dumps(value, ensure_ascii=False)}" for key, value in args.items()
    )
    return f"{path}({rendered})"


__all__ = [
    "ANSWERED",
    "NOTHING_WAITING",
    "NOT_ASKED",
    "NOT_REBUILT",
    "NOT_RUN",
    "OUTPUT_LOST",
    "REJECTED",
    "STATE_KEY",
    "STILL_WAITING",
    "WAITING",
    "ApprovalRequest",
    "ApprovalRequestCallback",
    "LoggedBlock",
    "PendingWrite",
    "default_request",
    "describe_writes",
    "format_write",
    "load",
    "save",
]
