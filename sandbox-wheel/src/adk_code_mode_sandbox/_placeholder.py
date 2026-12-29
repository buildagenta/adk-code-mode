# SPDX-FileCopyrightText: 2025-present Agenta <hello@buildagenta.com>
#
# SPDX-License-Identifier: Apache-2.0
"""Placeholders for the results of writes that haven't run.

A write is a call that needs approval, or waits behind one that does. The host runs a
block as a dry run first, where each write answers with a ``Placeholder``. Code can print one, or
take a key or attribute of one to print, but passing one to a call or using one in
a condition or loop raises ``PlaceholderError``. The block then fails, so a block
only asks for approval when no call or branch depends on a write's result.

That also means the block can run in full when the person rejects its writes, so a
rejected write answers with a ``Placeholder`` too, which says so.
"""

from __future__ import annotations

import json
from typing import Any


class PlaceholderError(BaseException):
    """Raised when code uses the result of a write that hasn't run.

    A ``BaseException`` so the code's own ``except Exception`` can't swallow it.
    """


def rule_message(label: str) -> str:
    """Explain the rule a block broke by using ``label``."""
    return (
        f"{label} isn't available: a call waiting for the person's approval has a result "
        "only once it runs. Code can print this, but can't pass it to another call or use "
        "it in a condition or loop. Unless the call was rejected, move the calls that use "
        "it to the next execute_code block."
    )


class Placeholder:
    """Stands in for the result of a write that hasn't run."""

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


_default = json.JSONEncoder.default


def _encode_placeholder(self: json.JSONEncoder, o: Any) -> Any:
    if isinstance(o, Placeholder):
        return str(o)
    return _default(self, o)


# So `print(json.dumps(result))` shows a write's placeholder like `print(result)` does.
json.JSONEncoder.default = _encode_placeholder  # type: ignore[method-assign]


__all__ = ["Placeholder", "PlaceholderError", "find", "rule_message"]
