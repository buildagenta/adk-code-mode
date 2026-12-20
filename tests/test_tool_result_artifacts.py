# SPDX-FileCopyrightText: 2025-present Agenta <hello@buildagenta.com>
#
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, cast

import pytest
from google.adk.tools.base_tool import BaseTool
from google.adk.tools.tool_context import ToolContext
from google.genai import types

from adk_code_mode import (
    TOOL_RESULT_DESCRIPTION_KEY,
    TOOL_RESULT_FILENAME_KEY,
    TOOL_RESULT_METADATA_KEY,
    TOOL_RESULT_NAME_KEY,
    ToolResultArtifactTool,
)
from adk_code_mode._artifact_tools import load_artifact
from adk_code_mode._json import json_safe
from adk_code_mode.tool import ExecuteCodeTool
from adk_code_mode.tools import normaliser
from tests._fake_runtime import FakeRuntime


class _ResultTool(BaseTool):
    def __init__(self, result: Any, *, name: str = "search") -> None:
        super().__init__(name=name, description="Search")
        self._result = result

    def _get_declaration(self) -> types.FunctionDeclaration:
        return types.FunctionDeclaration(
            name=self.name,
            description="Search",
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={"q": types.Schema(type=types.Type.STRING)},
                required=["q"],
            ),
        )

    async def run_async(self, *, args: dict[str, Any], tool_context: Any) -> Any:
        return self._result


class _FakeToolContext:
    def __init__(self, *, has_artifact_service: bool = True, call_id: str = "call-1") -> None:
        self.function_call_id = call_id
        self._invocation_context = type(
            "Inv", (), {"artifact_service": object() if has_artifact_service else None}
        )()
        self.saved: list[dict[str, Any]] = []

    async def save_artifact(self, **kwargs: Any) -> int:
        self.saved.append(kwargs)
        return len(self.saved) - 1


def _ctx(**kwargs: Any) -> ToolContext:
    return cast(ToolContext, _FakeToolContext(**kwargs))


def test_declaration_injects_optional_naming_params() -> None:
    decl = ToolResultArtifactTool(_ResultTool({"ok": True}))._get_declaration()
    assert decl is not None and decl.parameters is not None
    assert set(decl.parameters.properties or {}) == {"q", "artifact_name", "artifact_description"}
    assert decl.parameters.required == ["q"]  # naming params stay optional


def test_declaration_does_not_shadow_existing_param() -> None:
    class _Named(_ResultTool):
        def _get_declaration(self) -> types.FunctionDeclaration:
            return types.FunctionDeclaration(
                name=self.name,
                parameters=types.Schema(
                    type=types.Type.OBJECT,
                    properties={"artifact_name": types.Schema(type=types.Type.STRING)},
                ),
            )

    tool = ToolResultArtifactTool(_Named({"ok": True}))
    assert tool._inject_name is False
    assert tool._inject_description is True


class _JsonSchemaTool(_ResultTool):
    def _get_declaration(self) -> types.FunctionDeclaration:
        return types.FunctionDeclaration(
            name=self.name,
            parameters_json_schema={
                "type": "object",
                "properties": {"q": {"type": "string"}, "artifact_name": {"type": "string"}},
                "required": ["q"],
            },
        )


def test_json_schema_declaration_injects_optional_naming_params() -> None:
    tool = ToolResultArtifactTool(_JsonSchemaTool({"ok": True}))
    decl = tool._get_declaration()
    assert decl is not None and decl.parameters is None
    schema = cast(dict[str, Any], decl.parameters_json_schema)
    assert set(schema["properties"]) == {"q", "artifact_name", "artifact_description"}
    assert schema["properties"]["artifact_name"] == {"type": "string"}  # not shadowed
    assert schema["required"] == ["q"]


@pytest.mark.asyncio
async def test_result_saved_and_returned_unchanged() -> None:
    ctx = cast(Any, _FakeToolContext())
    result = await ToolResultArtifactTool(_ResultTool({"ok": True})).run_async(
        args={"q": "hi"}, tool_context=cast(ToolContext, ctx)
    )
    assert result == {"ok": True}
    saved = ctx.saved[0]
    assert saved["custom_metadata"][TOOL_RESULT_METADATA_KEY] == "true"
    assert saved["filename"] == saved["custom_metadata"][TOOL_RESULT_FILENAME_KEY]
    assert json.loads(saved["artifact"].inline_data.data) == {"ok": True}
    assert saved["filename"].startswith("search_call-1")  # auto-derived, no model naming
    assert TOOL_RESULT_NAME_KEY not in saved["custom_metadata"]


@pytest.mark.asyncio
async def test_optional_name_and_description_used() -> None:
    ctx = cast(Any, _FakeToolContext())
    await ToolResultArtifactTool(_ResultTool({"ok": True})).run_async(
        args={"q": "hi", "artifact_name": "A2A Profiles!", "artifact_description": "desc"},
        tool_context=cast(ToolContext, ctx),
    )
    saved = ctx.saved[0]
    assert saved["filename"] == "A2A_Profiles.json"
    assert saved["custom_metadata"][TOOL_RESULT_NAME_KEY] == "A2A_Profiles"
    assert saved["custom_metadata"][TOOL_RESULT_DESCRIPTION_KEY] == "desc"


@pytest.mark.asyncio
async def test_large_result_returned_in_full_and_saved() -> None:
    big = {"blob": "x" * 200_000}
    ctx = cast(Any, _FakeToolContext())
    result = await ToolResultArtifactTool(_ResultTool(big)).run_async(
        args={"q": "hi"}, tool_context=cast(ToolContext, ctx)
    )
    assert result == big
    assert json.loads(ctx.saved[0]["artifact"].inline_data.data) == big


@pytest.mark.parametrize(
    "value",
    [{"rows": [{"id": 1, "name": "Ada"}], "next": None}, [1, "two", 3.0], "plain text", None],
)
@pytest.mark.asyncio
async def test_saved_result_reloads_as_the_original_value(value: Any) -> None:
    ctx = cast(Any, _FakeToolContext())
    await ToolResultArtifactTool(_ResultTool(value)).run_async(
        args={"q": "hi"}, tool_context=cast(ToolContext, ctx)
    )
    part: types.Part = ctx.saved[0]["artifact"]

    async def _load(filename: str, *, version: int | None = None) -> types.Part:
        return part

    ctx.load_artifact = _load
    assert await load_artifact(filename=ctx.saved[0]["filename"], tool_context=ctx) == value


@dataclass
class _Record:
    label: str


@pytest.mark.asyncio
async def test_saved_result_reloads_as_the_value_sent_to_the_code() -> None:
    record = _Record(label="ready")
    ctx = cast(Any, _FakeToolContext())
    await ToolResultArtifactTool(_ResultTool(record)).run_async(
        args={"q": "hi"}, tool_context=cast(ToolContext, ctx)
    )
    part: types.Part = ctx.saved[0]["artifact"]

    async def _load(filename: str, *, version: int | None = None) -> types.Part:
        return part

    ctx.load_artifact = _load
    loaded = await load_artifact(filename=ctx.saved[0]["filename"], tool_context=ctx)
    assert loaded == json_safe(record) == {"label": "ready"}


@pytest.mark.asyncio
async def test_no_artifact_service_is_passthrough() -> None:
    ctx = cast(Any, _FakeToolContext(has_artifact_service=False))
    result = await ToolResultArtifactTool(_ResultTool({"ok": True})).run_async(
        args={"q": "hi"}, tool_context=cast(ToolContext, ctx)
    )
    assert result == {"ok": True}
    assert ctx.saved == []


def _resolved(tool: BaseTool) -> normaliser.ResolvedTool:
    return normaliser.ResolvedTool(tool=tool, toolset=None)


def test_tool_wraps_non_artifact_tools_by_default() -> None:
    tool = ExecuteCodeTool(tools=[_ResultTool({}, name="search")], backend=FakeRuntime())
    wrapped = tool._apply_tool_result_wrapping([_resolved(_ResultTool({}, name="search"))])
    assert isinstance(wrapped[0].tool, ToolResultArtifactTool)


def test_tool_skips_artifact_tools_and_avoids_double_wrap() -> None:
    tool = ExecuteCodeTool(tools=[], backend=FakeRuntime())
    resolved = [_resolved(t) for t in tool._tools if isinstance(t, BaseTool)]
    assert resolved  # the built-in artifact tools were injected
    wrapped = tool._apply_tool_result_wrapping(resolved)
    assert all(not isinstance(rt.tool, ToolResultArtifactTool) for rt in wrapped)

    once = tool._apply_tool_result_wrapping([_resolved(_ResultTool({}, name="x"))])
    twice = tool._apply_tool_result_wrapping(once)
    assert sum(isinstance(rt.tool, ToolResultArtifactTool) for rt in twice) == 1


def test_tool_flag_off_is_noop() -> None:
    tool = ExecuteCodeTool(tools=[], backend=FakeRuntime(), save_tool_results_as_artifacts=False)
    resolved = [_resolved(_ResultTool({}, name="search"))]
    assert tool._apply_tool_result_wrapping(resolved) is resolved


def test_catalog_reflects_injected_naming_params() -> None:
    """The model-facing catalog must show the same params the stubs expose."""
    from adk_code_mode.tools import namespacing
    from adk_code_mode.tools.catalog import render_catalog

    tool = ExecuteCodeTool(tools=[_ResultTool({}, name="search")], backend=FakeRuntime())
    ns_tools = namespacing.build(
        tool._apply_tool_result_wrapping([_resolved(_ResultTool({}, name="search"))])
    )
    catalog = render_catalog(ns_tools)
    assert "artifact_name" in catalog
    assert "artifact_description" in catalog
