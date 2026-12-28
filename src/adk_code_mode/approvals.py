# SPDX-FileCopyrightText: 2025-present Agenta <hello@buildagenta.com>
#
# SPDX-License-Identifier: Apache-2.0
"""Approvals for code blocks that make writes.

A write is a call whose tool needs confirmation (``check_require_confirmation``).
Every block runs as a dry run first: reads run, and each write is held and answers
with a placeholder. A block with writes then asks the person once, through ADK's
``request_confirmation``, listing each write and its arguments. The run pauses
there, so everything the run's blocks did is saved in session state.

A write that doesn't need confirmation is held too when it comes after one that does,
so they run in order. It isn't listed, and doesn't run if the person rejects the block.

Once the person answers, ADK runs ``execute_code`` again with the same code. If they
approved, the writes run in order from the list, stopping at the first failure. A
fresh sandbox then replays the run's earlier blocks and this one with every call
answered from the log, so the code's variables are rebuilt and the model gets the
real output. If they rejected, the replay answers each write with an error instead.
"""

from __future__ import annotations

import json
from collections.abc import Awaitable, Callable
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
    error_message="The person rejected this write, so it didn't run.",
)
NOT_RUN = DispatchResult(
    ok=False,
    error_type="NotRun",
    error_message=(
        "This write didn't run because an earlier write in the block failed or was rejected."
    ),
)

# Messages for the model
WAITING = "This block's writes are waiting for the person's approval."
STILL_WAITING = (
    "An earlier block's writes are waiting for the person's approval. Wait for their "
    "answer before running more code."
)
NOT_ASKED = (
    "None of this block's writes ran: a block only asks the person to approve its "
    "writes once it finishes without an error."
)
NOTHING_WAITING = "This code has no writes waiting for approval, so nothing ran."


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


def format_write(path: str, args: dict[str, Any]) -> str:
    """Render a write as a call, e.g. ``issues.create(title="Bug")``."""
    rendered = ", ".join(
        f"{key}={json.dumps(value, ensure_ascii=False)}" for key, value in args.items()
    )
    return f"{path}({rendered})"


__all__ = [
    "NOT_ASKED",
    "NOTHING_WAITING",
    "NOT_RUN",
    "REJECTED",
    "STATE_KEY",
    "STILL_WAITING",
    "WAITING",
    "ApprovalRequest",
    "ApprovalRequestCallback",
    "LoggedBlock",
    "PendingWrite",
    "default_request",
    "format_write",
    "load",
    "save",
]
