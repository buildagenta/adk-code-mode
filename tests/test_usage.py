# SPDX-FileCopyrightText: 2025-present Agenta <hello@buildagenta.com>
#
# SPDX-License-Identifier: Apache-2.0
"""Tests for finding the tools a block uses before it runs."""

from __future__ import annotations

import pytest
from google.adk.tools.base_tool import BaseTool
from google.adk.tools.base_toolset import BaseToolset

from adk_code_mode.tools import namespacing
from adk_code_mode.tools.normaliser import ResolvedTool
from adk_code_mode.tools.usage import used_tools


class _Slack(BaseToolset):
    name = "slack"

    async def get_tools(self, readonly_context: object = None) -> list[BaseTool]:
        return []


def _registry() -> namespacing.Registry:
    slack = _Slack()
    return namespacing.Registry(
        namespacing.build(
            [
                ResolvedTool(tool=BaseTool(name=name, description=name), toolset=toolset)
                for name, toolset in (("search", None), ("send", slack), ("read", slack))
            ]
        )
    )


@pytest.mark.parametrize(
    ("code", "expected"),
    [
        ("from tools import search\nsearch()", ["search"]),
        ("from tools import search as find\nfind()", ["search"]),
        ("from tools.slack import send\nsend()", ["slack.send"]),
        ("from tools.slack import *\nsend()", ["slack.send"]),
        ("from tools import slack\nslack.send()", ["slack.send"]),
        ("import tools\ntools.slack.send()\ntools.search()", ["search", "slack.send"]),
        ("import tools.slack\ntools.slack.send()", ["slack.send"]),
        ("import tools.slack as chat\nchat.send()", ["slack.send"]),
        ("from tools.slack import read, send\nfor c in 'ab':\n    read(c)", ["slack.read"]),
        ("from tools.slack import send\nlist(map(send, ['a']))", ["slack.send"]),
        ("from tools.slack import send", []),
        ("def send(): ...\nsend()", []),
        ("import other.tools\nother.tools.search()", []),
        ("from tools import search\nsearch(", []),
    ],
)
def test_used_tools(code: str, expected: list[str]) -> None:
    assert sorted(tool.dotted_path for tool in used_tools(code, [], _registry())) == expected


def test_used_tools_follows_earlier_blocks() -> None:
    earlier = [
        "from tools.slack import read, send\ndef post(text):\n    send(text)",
        "def post_all(texts):\n    for text in texts:\n        post(text)",
    ]

    def used(code: str) -> list[str]:
        return sorted(tool.dotted_path for tool in used_tools(code, earlier, _registry()))

    assert used("read()") == ["slack.read"]
    assert used("post_all(['a'])") == ["slack.send"]
    assert used("print('hi')") == []
