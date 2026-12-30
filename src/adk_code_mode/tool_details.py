# SPDX-FileCopyrightText: 2025-present Agenta <hello@buildagenta.com>
#
# SPDX-License-Identifier: Apache-2.0
"""Details that ADK leaves out of a tool's declaration."""

from __future__ import annotations

from typing import Any

from fastapi.openapi.models import MediaType, Parameter, RequestBody, Schema
from google.adk.tools.base_tool import BaseTool
from google.adk.tools.mcp_tool.mcp_tool import McpTool
from google.adk.tools.openapi_tool.openapi_spec_parser.rest_api_tool import RestApiTool


def describe(tool: BaseTool, description: str) -> str:
    """Add an API operation's deprecation, or an MCP server's hints, to a description."""
    if isinstance(tool, RestApiTool) and tool.operation.deprecated:
        return f"Deprecated. {description}".strip()
    hints = tool.raw_mcp_tool.annotations if isinstance(tool, McpTool) else None
    if hints is None:
        return description
    if hints.read_only_hint:
        return f"{description}\n\nThe MCP server marks this tool as read-only.".strip()
    if hints.destructive_hint:
        return f"{description}\n\nThe MCP server marks this tool as destructive.".strip()
    return description


def parameter_keywords(tool: BaseTool) -> dict[str, dict[str, Any]]:
    """Schema keywords an API operation sets beside its parameters' schemas, by argument name."""
    if not isinstance(tool, RestApiTool):
        return {}
    declared = {
        (parameter.in_.value, parameter.name): parameter
        for parameter in tool.operation.parameters or []
        if isinstance(parameter, Parameter)
    }
    body = tool.operation.requestBody
    # ADK sends the first media type only.
    media = next(iter(body.content.values()), None) if isinstance(body, RequestBody) else None
    keywords: dict[str, dict[str, Any]] = {}
    for argument in tool._operation_parser.get_parameters():
        found: dict[str, Any] = {}
        parameter = declared.get((argument.param_location, argument.original_name))
        if parameter is not None:
            found["examples"] = _examples(parameter)
            if parameter.deprecated:
                found["deprecated"] = True
        elif argument.param_location == "body" and media is not None:
            found["examples"] = _body_examples(media, argument.original_name)
        keywords[str(argument.py_name)] = found
    return keywords


def _examples(source: Parameter | MediaType) -> list[Any]:
    named = [
        example["value"]
        for example in (source.examples or {}).values()
        if isinstance(example, dict) and "value" in example
    ]
    return named if source.example is None else [source.example, *named]


def _body_examples(media: MediaType, name: str) -> list[Any]:
    """An argument's part of each body example. ADK makes an argument of each body field."""
    schema = media.schema_
    fields = schema.properties if isinstance(schema, Schema) and schema.type == "object" else None
    if not fields:
        return _examples(media)
    return [
        example[name]
        for example in _examples(media)
        if isinstance(example, dict) and name in example
    ]


__all__ = ["describe", "parameter_keywords"]
