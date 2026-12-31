# SPDX-FileCopyrightText: 2025-present Agenta <hello@buildagenta.com>
#
# SPDX-License-Identifier: Apache-2.0
"""Placeholders for the results of calls that haven't run.

The host runs a block that needs approval once with every call held, and each answers
with a ``Placeholder``. Code can print one, or take a key or attribute of one to print,
but passing one to a call, checking its value or type, or using one in a condition or loop
raises ``PlaceholderError``. The block then fails, so a block only asks for approval when none
of its calls or branches depends on another call's result.

Python doesn't ask an object about some checks, like ``is None``, ``type`` and ``match``,
and a placeholder's text is a plain string. ``guard`` makes the code ask first.
"""

from __future__ import annotations

import ast
import json
from typing import Any


class PlaceholderError(BaseException):
    """Raised when code uses the result of a call that hasn't run.

    A ``BaseException`` so the code's own ``except Exception`` can't swallow it.
    """


def rule_message(label: str) -> str:
    """Explain the rule a block broke by using ``label``."""
    return (
        f"{label} isn't available: its call hasn't run, because its block needs the person's "
        "approval first. Code can print this, but can't pass it to another call, check its value "
        "or type, or use it in a condition or loop. Make the call in one execute_code block, then "
        "use its result in the next."
    )


class Placeholder:
    """Stands in for the result of a call that hasn't run."""

    __slots__ = ("_label",)

    def __init__(self, label: str) -> None:
        object.__setattr__(self, "_label", label)

    def __str__(self) -> str:
        return self._label

    def __repr__(self) -> str:
        return self._label

    def __format__(self, format_spec: str) -> str:
        return self._label

    def __getitem__(self, key: Any) -> Placeholder:
        return Placeholder(f"{self._label}[{key!r}]")

    def __getattr__(self, name: str) -> Placeholder:
        # Private and dunder lookups are protocol probes (``_repr_html_``, ``__array__``),
        # not the code reading the result.
        if name.startswith("_"):
            raise AttributeError(name)
        return Placeholder(f"{self._label}.{name}")

    def __call__(self, *args: Any, **kwargs: Any) -> Placeholder:
        parts = [repr(arg) for arg in args] + [f"{key}={value!r}" for key, value in kwargs.items()]
        return Placeholder(f"{self._label}({', '.join(parts)})")

    def __setattr__(self, name: str, value: Any) -> None:
        raise PlaceholderError(rule_message(self._label))

    def _refuse(self, *args: Any, **kwargs: Any) -> Any:
        raise PlaceholderError(rule_message(self._label))

    __bool__ = __iter__ = __len__ = __contains__ = __hash__ = _refuse
    __eq__ = __ne__ = __lt__ = __le__ = __gt__ = __ge__ = _refuse  # type: ignore[assignment]
    __int__ = __float__ = __index__ = __setitem__ = __delitem__ = _refuse
    __add__ = __radd__ = __sub__ = __rsub__ = __mul__ = __rmul__ = _refuse
    __truediv__ = __rtruediv__ = __floordiv__ = __rfloordiv__ = __mod__ = __rmod__ = _refuse
    __neg__ = __pos__ = __abs__ = __and__ = __rand__ = __or__ = __ror__ = _refuse


def find(value: Any, labels: set[str]) -> str | None:
    """Return the label of a placeholder inside ``value``, or of one printed into a string."""
    if isinstance(value, Placeholder):
        return str(value)
    if isinstance(value, str):
        return next((label for label in labels if label in value), None)
    if isinstance(value, dict):
        items: list[Any] = [*value.keys(), *value.values()]
    elif isinstance(value, (list, tuple, set, frozenset)):
        items = list(value)
    else:
        return None
    return next((label for item in items if (label := find(item, labels)) is not None), None)


# The name guarded code calls to refuse a placeholder
GUARD_NAME = "__refuse_placeholder__"
_GUARDED_FUNCTIONS = {"callable", "hasattr", "isinstance", "type"}


class _Guard(ast.NodeTransformer):
    """Passes every value the code checks through ``GUARD_NAME``."""

    def _guarded(self, value: ast.expr) -> ast.expr:
        if isinstance(value, ast.Constant | ast.Starred):
            return value
        name = ast.Name(id=GUARD_NAME, ctx=ast.Load())
        return ast.copy_location(ast.Call(func=name, args=[value], keywords=[]), value)

    def visit_Compare(self, node: ast.Compare) -> ast.Compare:
        self.generic_visit(node)
        node.left = self._guarded(node.left)
        node.comparators = [self._guarded(value) for value in node.comparators]
        return node

    def visit_Match(self, node: ast.Match) -> ast.Match:
        self.generic_visit(node)
        node.subject = self._guarded(node.subject)
        return node

    def visit_Call(self, node: ast.Call) -> ast.Call:
        self.generic_visit(node)
        if isinstance(node.func, ast.Name) and node.func.id in _GUARDED_FUNCTIONS:
            node.args = [self._guarded(arg) for arg in node.args]
        return node


def guard(tree: ast.Module) -> ast.Module:
    """Make code refuse a placeholder in the checks Python doesn't ask it about."""
    return ast.fix_missing_locations(_Guard().visit(tree))


_default = json.JSONEncoder.default


def _encode_placeholder(self: json.JSONEncoder, o: Any) -> Any:
    if isinstance(o, Placeholder):
        return str(o)
    return _default(self, o)


# So `print(json.dumps(result))` shows a placeholder like `print(result)` does.
json.JSONEncoder.default = _encode_placeholder  # type: ignore[method-assign]


__all__ = ["GUARD_NAME", "Placeholder", "PlaceholderError", "find", "guard", "rule_message"]
