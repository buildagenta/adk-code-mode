# SPDX-FileCopyrightText: 2025-present Agenta <hello@buildagenta.com>
#
# SPDX-License-Identifier: Apache-2.0
"""Details that ADK leaves out of a declaration still reach the stub."""

from __future__ import annotations

from typing import Any
from unittest.mock import MagicMock

import pytest
from google.adk.tools.base_tool import BaseTool
from google.adk.tools.mcp_tool.mcp_tool import McpTool
from google.adk.tools.openapi_tool.openapi_spec_parser.openapi_toolset import OpenAPIToolset
from mcp.types import Tool as McpToolSpec
from mcp.types import ToolAnnotations

from adk_code_mode.tool_result_artifacts import wrap_tool_result_as_artifact
from adk_code_mode.tools import namespacing, stubs
from adk_code_mode.tools.normaliser import ResolvedTool


def _docstring(tool: BaseTool) -> str:
    # Hosts wrap tools to save their results; the details come from the tool inside.
    resolved = ResolvedTool(tool=wrap_tool_result_as_artifact(tool), toolset=None)
    return stubs.render_tool(namespacing.build([resolved])[0]).docstring


async def _api_docstring(**operation: Any) -> str:
    spec = {
        "openapi": "3.0.3",
        "info": {"title": "Parcels", "version": "1"},
        "servers": [{"url": "https://api.example.com"}],
        "paths": {
            "/parcels/{parcelId}": {
                "post": {
                    "operationId": "sendParcel",
                    "description": "Send a parcel.",
                    "responses": {"200": {"description": "ok"}},
                    **operation,
                }
            }
        },
    }
    [tool] = await OpenAPIToolset(spec_dict=spec).get_tools()
    return _docstring(tool)


def _json_body(schema: dict[str, Any], **media: Any) -> dict[str, Any]:
    return {"content": {"application/json": {"schema": schema, **media}}}


async def test_deprecated_operation_and_parameters_are_marked() -> None:
    docstring = await _api_docstring(
        deprecated=True,
        parameters=[
            {
                "name": "parcelId",
                "in": "path",
                "required": True,
                "deprecated": True,
                "schema": {"type": "string"},
            },
            {"name": "region", "in": "query", "deprecated": True, "schema": {"type": "string"}},
            {"name": "speed", "in": "query", "schema": {"type": "string"}},
        ],
    )
    assert docstring.startswith('"""Deprecated. Send a parcel.')
    assert "parcel_id: (deprecated)" in docstring
    assert "region: (deprecated)" in docstring
    assert "speed:" not in docstring


async def test_parameter_examples_join_the_schemas_own() -> None:
    docstring = await _api_docstring(
        parameters=[
            {"name": "one", "in": "query", "example": "eu", "schema": {"type": "string"}},
            {
                "name": "many",
                "in": "query",
                "examples": {"a": {"value": "us"}, "b": {"value": "eu"}},
                "schema": {"type": "string", "example": "eu"},
            },
        ]
    )
    assert "one: (examples=eu)" in docstring
    assert "many: (example=eu, examples=us)" in docstring


async def test_body_examples_are_split_between_its_fields() -> None:
    schema = {
        "type": "object",
        "properties": {
            "address": {"type": "object", "properties": {"zip": {"type": "string"}}},
            "note": {"type": "string"},
        },
    }
    docstring = await _api_docstring(
        requestBody=_json_body(schema, example={"address": {"zip": "90210"}})
    )
    assert 'address: (examples={"zip": "90210"})' in docstring
    assert "note:" not in docstring


async def test_a_body_that_is_one_argument_keeps_its_whole_example() -> None:
    schema = {"type": "array", "items": {"type": "string"}}
    docstring = await _api_docstring(
        requestBody=_json_body(schema, examples={"two": {"value": ["a", "b"]}})
    )
    assert 'array: (examples=["a", "b"])' in docstring


@pytest.mark.parametrize(
    ("annotations", "expected"),
    [
        (ToolAnnotations(read_only_hint=True), "The MCP server marks this tool as read-only."),
        (ToolAnnotations(destructive_hint=True), "The MCP server marks this tool as destructive."),
        (ToolAnnotations(read_only_hint=False, destructive_hint=False), None),
        (None, None),
    ],
)
def test_mcp_hints_follow_the_description(
    annotations: ToolAnnotations | None, expected: str | None
) -> None:
    tool = McpTool(
        mcp_tool=McpToolSpec(
            name="clear_shelf",
            description="Clear a shelf.",
            input_schema={"type": "object", "properties": {}},
            annotations=annotations,
        ),
        mcp_session_manager=MagicMock(),
    )
    docstring = _docstring(tool)
    if expected is None:
        assert "The MCP server" not in docstring
    else:
        assert f"Clear a shelf.\n    \n    {expected}" in docstring


async def test_descriptions_keep_their_lists_and_paragraphs() -> None:
    docstring = await _api_docstring(
        description="Send a parcel.\n\nSpeeds:\n- slow\n  - by sea\n- fast"
    )
    assert "Send a parcel.\n    \n    Speeds:\n    - slow\n      - by sea\n    - fast" in docstring


async def test_args_lists_only_parameters_with_details() -> None:
    bare = {"name": "bare", "in": "query", "schema": {"type": "string"}}
    limit = {"name": "limit", "in": "query", "schema": {"type": "integer", "maximum": 9}}
    docstring = await _api_docstring(parameters=[bare, limit])
    assert "limit: (maximum=9)" in docstring
    assert "bare:" not in docstring

    [tool] = await OpenAPIToolset(
        spec_dict={
            "openapi": "3.0.3",
            "info": {"title": "Parcels", "version": "1"},
            "servers": [{"url": "https://api.example.com"}],
            "paths": {
                "/parcels": {
                    "get": {
                        "operationId": "listParcels",
                        "parameters": [bare],
                        "responses": {"200": {"description": "ok"}},
                    }
                }
            },
        }
    ).get_tools()
    resolved = ResolvedTool(tool=tool, toolset=None)
    assert "Args:" not in stubs.render_tool(namespacing.build([resolved])[0]).docstring
