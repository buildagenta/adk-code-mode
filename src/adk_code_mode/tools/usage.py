# SPDX-FileCopyrightText: 2025-present Agenta <hello@buildagenta.com>
#
# SPDX-License-Identifier: Apache-2.0
"""Find the tools a block's code uses, before it runs.

Follows every name the code imports from the ``tools`` package and every function it
uses, in this block or an earlier one, since a turn's variables persist. Code can still
hide a tool, e.g. behind ``getattr``, so the dispatcher checks each call too.
"""

from __future__ import annotations

import ast
from collections.abc import Iterator, Sequence

from adk_code_mode.tools.namespacing import NamespacedTool, Registry

_PACKAGE = "tools"


def used_tools(code: str, earlier: Sequence[str], registry: Registry) -> list[NamespacedTool]:
    """Return the tools ``code`` uses, given the turn's ``earlier`` blocks."""
    names: dict[str, str] = {}
    functions: dict[str, ast.AST] = {}
    for block in earlier:
        tree = _parse(block)
        names.update(_imports(tree, registry))
        functions.update(
            (node.name, node)
            for node in ast.walk(tree)
            if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef)
        )
    tree = _parse(code)
    names.update(_imports(tree, registry))
    paths: dict[str, None] = {}
    unread: list[ast.AST] = [tree]
    while unread:
        for node in ast.walk(unread.pop()):
            if path := _path(node, names):
                paths[path] = None
            if isinstance(node, ast.Name) and node.id in functions:
                unread.append(functions.pop(node.id))
    return [tool for path in paths if (tool := registry.by_dotted_path(path))]


def _parse(code: str) -> ast.Module:
    try:
        return ast.parse(code)
    except (SyntaxError, ValueError):
        # The sandbox reports it when it runs the code.
        return ast.Module(body=[], type_ignores=[])


def _imports(tree: ast.Module, registry: Registry) -> Iterator[tuple[str, str]]:
    """Yield each name imported from the tools package, with its dotted path inside it."""
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                package, _, path = alias.name.partition(".")
                if package == _PACKAGE:
                    yield (alias.asname, path) if alias.asname else (_PACKAGE, "")
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            package, _, namespace = node.module.partition(".")
            if package != _PACKAGE:
                continue
            for alias in node.names:
                if alias.name == "*":
                    for tool in registry.tools:
                        if (tool.namespace or "") == namespace:
                            yield tool.attribute, tool.dotted_path
                else:
                    yield alias.asname or alias.name, _join(namespace, alias.name)


def _path(node: ast.AST, names: dict[str, str]) -> str | None:
    """Return the dotted path an expression like ``slack.send_message`` refers to, if any."""
    if isinstance(node, ast.Name):
        return names.get(node.id)
    if isinstance(node, ast.Attribute):
        base = _path(node.value, names)
        return None if base is None else _join(base, node.attr)
    return None


def _join(base: str, name: str) -> str:
    return f"{base}.{name}" if base else name


__all__ = ["used_tools"]
