# SPDX-FileCopyrightText: 2025-present Agenta <hello@buildagenta.com>
#
# SPDX-License-Identifier: Apache-2.0
"""Generate Python stub modules for ADK tools.

Each stub is a real ``.py`` file the sandbox writes into ``/tools/``. The
function body is a single delegation into the host via the RPC client, so the
generated file is small and robust. Parameter types come from the tool's
JSON Schema (``BaseTool._get_declaration().parameters_json_schema``); the return
type comes from ``response_json_schema`` (an MCP tool's ``outputSchema``). Objects
in either become ``TypedDict`` classes shared by the tools of one module.

``render_tool`` returns a structured ``RenderedTool``; ``render_tool_source``
turns one into the on-disk ``.py`` stub. The catalog renderer (in
``adk_code_mode.tools.catalog``) consumes the same ``RenderedTool`` to produce
the ``.pyi``-style block injected into the model's system prompt.
"""

from __future__ import annotations

import itertools
import json
import keyword
import re
from dataclasses import dataclass
from typing import Any, Literal

from adk_code_mode.mcp_results import response_schema
from adk_code_mode.tool_details import describe, parameter_keywords
from adk_code_mode.tool_result_artifacts import ToolResultArtifactTool
from adk_code_mode.tools.namespacing import NamespacedTool, PythonNameCollisionError

_PRIMITIVES = {
    "string": "str",
    "integer": "int",
    "number": "float",
    "boolean": "bool",
    "null": "None",
}

# Gemini `types.Schema` renames JSON Schema's keywords; map them back. A value of
# `None` drops the key (it carries nothing a caller can act on).
_KEY_ALIASES: dict[str, str | None] = {
    "max_length": "maxLength",
    "min_length": "minLength",
    "max_items": "maxItems",
    "min_items": "minItems",
    "max_properties": "maxProperties",
    "min_properties": "minProperties",
    "any_of": "anyOf",
    "additional_properties": "additionalProperties",
    "property_ordering": None,
}

# Keywords the type expression, the prose or a dedicated phrase already carries.
_RENDERED_ELSEWHERE = frozenset(
    {
        "type",
        "nullable",
        "enum",
        "properties",
        "required",
        "items",
        "prefixItems",
        "additionalProperties",
        "patternProperties",
        "allOf",
        "anyOf",
        "oneOf",
        "discriminator",
        "title",
        "description",
        "examples",
        "dependentRequired",
        "deprecated",
        "readOnly",
        "writeOnly",
    }
)

# Keywords that describe the document rather than the value. Every other keyword
# reaches the stub, known or not, so don't add one here just because it's new.
_OMITTED = frozenset(
    {
        "$anchor",
        "$comment",
        "$defs",
        "$dynamicAnchor",
        "$dynamicRef",
        "$id",
        "$ref",
        "$schema",
        "$vocabulary",
        "definitions",
        "externalDocs",
        "xml",
        "x-schema-id",
    }
)

# Boolean annotations that change whether a caller should send a value at all.
_FLAGS = (
    ("deprecated", "deprecated"),
    ("readOnly", "read-only"),
    ("writeOnly", "write-only"),
)

# Guards against self-referential schemas, which recurse forever otherwise. Not a
# size budget: the agent can always read the full stub with `help()`.
_MAX_SCHEMA_DEPTH = 8

_REF_PREFIXES = ("#/$defs/", "#/definitions/")

Target = Literal["stub", "catalog"]


def _schema_dict_from_declaration(declaration: Any) -> dict[str, Any]:
    """Return a JSON-Schema-shaped dict for a tool declaration.

    ADK tools expose their schema one of two ways: ``parameters_json_schema``
    (the default) or ``parameters`` (a FunctionTool with ADK's
    ``JSON_SCHEMA_FOR_FUNC_DECL`` feature off, which builds a Gemini
    ``types.Schema`` from the function signature). We normalise both to a plain dict.
    """
    if declaration is None:
        return {}
    pjs = getattr(declaration, "parameters_json_schema", None)
    if pjs:
        return dict(pjs)
    params = getattr(declaration, "parameters", None)
    if params is None:
        return {}
    if hasattr(params, "model_dump"):
        dumped = params.model_dump(mode="json", exclude_none=True)
        return dumped if isinstance(dumped, dict) else {}
    if isinstance(params, dict):
        return dict(params)
    return {}


def _effective_schema(schema: Any, defs: dict[str, Any] | None = None) -> dict[str, Any]:
    """Normalise a schema fragment to plain JSON Schema and flatten ``allOf``.

    Two shapes reach us. With ADK's ``JSON_SCHEMA_FOR_FUNC_DECL`` feature on (the
    default), ``parameters_json_schema`` carries untouched JSON Schema. With it
    off, ADK converts through a Gemini ``types.Schema``, which
    upper-cases ``type`` and snake-cases the validation keywords — and drops the
    body of an ``allOf``-wrapped ``$ref`` entirely, which no amount of work here
    can recover.

    Merging ``allOf`` matters because ``allOf: [$ref] + nullable: true`` is how
    OpenAPI 3.0 spells "nullable reference": without the merge the wrapper looks
    like an empty schema and the target's description and properties are lost.
    """
    if not isinstance(schema, dict):
        return {}

    normalised: dict[str, Any] = {}
    for key, value in schema.items():
        canonical = _KEY_ALIASES.get(key, key)
        if canonical is None or value is None:
            continue
        normalised.setdefault(canonical, value)

    ty = normalised.get("type")
    if isinstance(ty, str):
        normalised["type"] = ty.lower()
    elif isinstance(ty, list):
        normalised["type"] = [t.lower() if isinstance(t, str) else t for t in ty]

    variants = normalised.pop("allOf", None)
    if isinstance(variants, list):
        merged: dict[str, Any] = {}
        # A lone `$ref` keeps its name; one combined with other fields gives them up.
        if len(variants) > 1 or "properties" in normalised:
            variants = [_resolve(part, defs or {}) for part in variants]
        for part in variants:
            merged = _merge_schema(merged, _effective_schema(part))
        # Wrapper keys (e.g. `nullable`) win; `properties` / `required` still merge.
        normalised = _merge_schema(merged, normalised)

    # A one-variant union expresses no choice, so fold it in rather than lose
    # the description and properties hanging off the single branch.
    for key in ("anyOf", "oneOf"):
        branches = normalised.get(key)
        if isinstance(branches, list) and len(branches) == 1:
            folded = _effective_schema(branches[0])
            normalised.pop(key)
            normalised = _merge_schema(folded, normalised)

    return normalised


def _definitions(schema: dict[str, Any]) -> dict[str, Any]:
    return {**(schema.get("definitions") or {}), **(schema.get("$defs") or {})}


def _ref_name(schema: dict[str, Any], defs: dict[str, Any]) -> str | None:
    """The ``defs`` key a local ``$ref`` points to, or None."""
    ref = schema.get("$ref")
    if isinstance(ref, str) and ref.startswith(_REF_PREFIXES):
        name = ref.split("/")[-1]
        return name if name in defs else None
    return None


def _resolve(raw: Any, defs: dict[str, Any]) -> dict[str, Any]:
    """The effective schema, with a ``$ref`` at its top level replaced by its target."""
    schema = _effective_schema(raw, defs)
    name = _ref_name(schema, defs)
    if name is None:
        return schema
    # Without its own name in reach, a definition that is only itself can't loop.
    target = _resolve(defs[name], {key: value for key, value in defs.items() if key != name})
    return _merge_schema(target, {key: value for key, value in schema.items() if key != "$ref"})


def _with_shared_fields(schema: dict[str, Any], variant: Any, defs: dict[str, Any]) -> Any:
    """A union's ``variant``, with the fields declared beside the union merged in."""
    shared = {key: schema[key] for key in ("properties", "required") if key in schema}
    return _merge_schema(shared, _resolve(variant, defs)) if shared else variant


def _merge_schema(base: dict[str, Any], extra: dict[str, Any]) -> dict[str, Any]:
    """Combine two schemas the way ``allOf`` means: properties accumulate.

    A shallow ``update`` replaces the whole ``properties`` dict, so OpenAPI 3.0
    ``allOf: [$ref, {properties: extra}]`` would keep only ``extra``.
    """
    out = dict(base)
    extra_props = extra.get("properties")
    if isinstance(extra_props, dict):
        props = dict(out.get("properties") or {})
        for name, schema in extra_props.items():
            existing = props.get(name)
            if isinstance(existing, dict) and isinstance(schema, dict):
                props[name] = _merge_schema(existing, schema)
            else:
                props[name] = schema
        out["properties"] = props
    extra_required = extra.get("required")
    if isinstance(extra_required, list):
        required = [name for name in (out.get("required") or []) if isinstance(name, str)]
        for name in extra_required:
            if isinstance(name, str) and name not in required:
                required.append(name)
        out["required"] = required
    for key, value in extra.items():
        if key in ("properties", "required"):
            continue
        out[key] = value
    return out


def _with_keywords(schema: dict[str, Any], keywords: dict[str, Any]) -> dict[str, Any]:
    """``schema`` with ``keywords`` set, adding to its examples rather than replacing them."""
    known = [*(schema.get("examples") or []), schema.get("example")]
    examples = [value for value in keywords.get("examples", []) if value not in known]
    merged = {**schema, **keywords}
    merged["examples"] = [*(schema.get("examples") or []), *examples]
    return merged


def _schema_to_type(schema: Any) -> str:
    """Convert a JSON-Schema fragment to a Python type expression (PEP 604).

    Best-effort. Anything we can't resolve cleanly falls back to ``Any``.
    """
    schema = _effective_schema(schema)
    if not schema:
        return "Any"

    # Compositions.
    if "anyOf" in schema or "oneOf" in schema:
        variants = schema.get("anyOf") or schema.get("oneOf") or []
        parts = [_schema_to_type(v) for v in variants]
        parts = list(dict.fromkeys(parts))
        if not parts:
            return "Any"
        if len(parts) == 1:
            return parts[0]
        return " | ".join(parts)

    if "enum" in schema and schema["enum"]:
        lits: list[str] = []
        for value in schema["enum"]:
            if isinstance(value, str):
                lits.append(repr(value))
            elif isinstance(value, bool):
                lits.append("True" if value else "False")
            elif isinstance(value, (int, float)):
                lits.append(repr(value))
            elif value is None:
                lits.append("None")
            else:
                return "Any"
        if schema.get("nullable") and "None" not in lits:
            lits.append("None")
        return "Literal[" + ", ".join(lits) + "]"

    ty = schema.get("type")
    if isinstance(ty, str):
        ty = ty.lower()
    nullable = bool(schema.get("nullable"))
    if isinstance(ty, list):
        parts = [
            _schema_to_type(
                {
                    "type": t.lower() if isinstance(t, str) else t,
                    **{k: v for k, v in schema.items() if k != "type"},
                }
            )
            for t in ty
        ]
        parts = list(dict.fromkeys(parts))
        result = parts[0] if len(parts) == 1 else " | ".join(parts)
    elif ty == "array":
        items = schema.get("items")
        prefix_items = schema.get("prefixItems")
        if prefix_items:
            inner = ", ".join(_schema_to_type(p) for p in prefix_items)
            result = f"tuple[{inner}]"
        elif isinstance(items, dict):
            result = f"list[{_schema_to_type(items)}]"
        else:
            result = "list[Any]"
    elif ty == "object":
        # An open map (`additionalProperties` as a schema, no fixed properties)
        # types precisely; anything with declared keys stays `dict[str, Any]`
        # and gets its shape from the docstring instead.
        extra = schema.get("additionalProperties")
        if isinstance(extra, dict) and not schema.get("properties"):
            result = f"dict[str, {_schema_to_type(extra)}]"
        else:
            result = "dict[str, Any]"
    elif isinstance(ty, str) and ty in _PRIMITIVES:
        result = _PRIMITIVES[ty]
    else:
        result = "Any"

    if nullable and result != "Any":
        result = f"{result} | None"
    return result


def _python_default(schema: dict[str, Any]) -> str | None:
    """Return a Python source expression for the schema's default, or None."""
    if "default" not in schema:
        return None
    try:
        return repr(schema["default"])
    except Exception:
        return None


def _format_scalar(value: Any) -> str:
    """Render a schema value compactly. Gemini widens integers to floats."""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    if isinstance(value, str):
        return value
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False, default=str)
    return str(value)


def _constraints(schema: dict[str, Any]) -> list[str]:
    """What the type expression can't say, such as ``minimum=1``.

    Every keyword is rendered unless ``_RENDERED_ELSEWHERE`` or ``_OMITTED`` names it.
    """
    parts = [
        f"{key}={_format_scalar(value)}"
        for key, value in schema.items()
        if key not in _RENDERED_ELSEWHERE | _OMITTED
    ]
    examples = schema.get("examples")
    if isinstance(examples, list) and examples:
        parts.append("examples=" + ", ".join(_format_scalar(v) for v in examples))
    parts.extend(label for key, label in _FLAGS if schema.get(key) is True)
    if schema.get("additionalProperties") is False:
        parts.append("no other keys")
    dependent = schema.get("dependentRequired")
    if isinstance(dependent, dict):
        parts.extend(
            f"{name} requires {', '.join(needed)}" for name, needed in dependent.items() if needed
        )
    return parts


def _prose(schema: dict[str, Any]) -> str:
    """The schema's human text: ``description``, else ``title``.

    Plenty of real schemas carry only a ``title``; dropping it would leave the
    field with a type and nothing else.
    """
    for key in ("description", "title"):
        text = str(schema.get(key, "")).strip()
        if text:
            return text
    return ""


def _format_docstring(
    *,
    description: str,
    param_details: list[tuple[str, str]],
    returns: str,
) -> str:
    lines: list[str] = []
    summary = (description or "").strip() or "Call the tool."
    lines.extend(line.rstrip() for line in summary.splitlines())
    if param_details:
        lines.extend(["", "Args:"])
        for name, details in param_details:
            first, *rest = details.splitlines() or [""]
            lines.append(f"    {name}: {first}".rstrip())
            lines.extend(f"        {line}" for line in rest)
    if returns:
        lines.extend(["", "Returns:", *(f"    {line}" for line in returns.splitlines())])
    body = "\n    ".join(lines).replace("\\", "\\\\").replace('"""', '""\\"')
    return f'"""{body}\n    """'


# Names a generated class must not take: the stub's own imports.
_TYPING_NAMES = frozenset({"Any", "Literal", "NotRequired", "TYPE_CHECKING", "TypedDict"})

# Each field's key, type expression and details.
_Fields = tuple[tuple[str, str, str], ...]


def _pascal(raw: str) -> str:
    """``first_name`` / ``firstName`` / ``first-name`` -> ``FirstName``."""
    return "".join(part[:1].upper() + part[1:] for part in re.split(r"[^0-9a-zA-Z]+", raw))


def _is_object(schema: dict[str, Any]) -> bool:
    properties = schema.get("properties")
    return (
        schema.get("type") in ("object", None) and isinstance(properties, dict) and bool(properties)
    )


def _typed_dict_source(name: str, fields: _Fields, optional: bool) -> str:
    """Class syntax, or the functional syntax when a key isn't an identifier.

    A field's details go in comments above it.
    """
    total = ", total=False" if optional else ""
    is_class = all(key.isidentifier() and not keyword.iskeyword(key) for key, _, _ in fields)
    body = ""
    for key, ty, details in fields:
        body += "".join(f"\n    # {line}" for line in details.splitlines())
        body += f"\n    {key}: {ty}" if is_class else f"\n    {key!r}: {ty!r},"
    if is_class:
        return f"class {name}(TypedDict{total}):{body}"
    return f"{name} = TypedDict({name!r}, {{{body}\n}}{total})"


def _referenced_defs(schema: Any, defs: dict[str, Any]) -> dict[str, Any]:
    """The ``defs`` entries ``schema`` refers to, transitively."""
    found: dict[str, Any] = {}

    def visit(node: Any) -> None:
        if isinstance(node, list):
            for item in node:
                visit(item)
        elif isinstance(node, dict):
            name = _ref_name(node, defs)
            if name is not None and name not in found:
                found[name] = defs[name]
                visit(defs[name])
            for value in node.values():
                visit(value)

    visit(schema)
    return found


class _ModuleTypes:
    """The ``TypedDict`` parameter and return types of one module's tools, shared by shape.

    Identical shapes get one class, so the catalog defines a shape that many
    tools return once. A class is named after its schema (a ``$defs`` key or
    ``title``), else the property holding it; when that name is taken, in any
    module, the parent's name is prefixed, then a number appended. An
    untitled top-level object is the tool's own ``<Tool>Response``, never shared.
    """

    def __init__(self, taken: set[str]) -> None:
        self.sources: dict[str, str] = {}
        # Each class's field types, apart from the prose in its source.
        self._field_types: dict[str, str] = {}
        self._by_shape: dict[str, str] = {}
        # Shared by every module, so a name means one class across the catalog.
        self._taken = taken

    def uses(self, type_expr: str) -> tuple[str, ...]:
        """Sources of the classes ``type_expr`` refers to, transitively, parents first."""
        names: dict[str, None] = {}

        def visit(text: str) -> None:
            for word in re.findall(r"\w+", text):
                if word in self.sources and word not in names:
                    names[word] = None
                    visit(self._field_types[word])

        visit(type_expr)
        return tuple(self.sources[name] for name in names)

    def type_of(
        self,
        schema: Any,
        *,
        short: str,
        parent: str,
        defs: dict[str, Any],
        depth: int = 0,
        own: bool = False,
    ) -> str:
        """Convert a schema to a type expression, defining its classes.

        ``short`` names an object found here; ``parent`` is the enclosing
        class's preferred name, used to qualify ``short`` on a clash. ``own``
        marks the tool's top level, whose untitled object isn't shared.
        """
        schema = _effective_schema(schema, defs)
        if depth >= _MAX_SCHEMA_DEPTH:
            return "Any"
        ty = schema.get("type")
        ref = _ref_name(schema, defs)
        variants = schema.get("anyOf") or schema.get("oneOf")
        extra = schema.get("additionalProperties")
        title = schema.get("title")

        def child(sub: Any, short: str, own: bool = False) -> str:
            return self.type_of(
                sub, short=short, parent=parent, defs=defs, depth=depth + 1, own=own
            )

        if ref is not None:
            parts = [self._ref(ref, defs[ref], parent=parent, defs=defs, depth=depth)]
        elif "enum" in schema:
            return _schema_to_type(schema)
        elif isinstance(variants, list) and variants:
            parts = [child(_with_shared_fields(schema, v, defs), short, own) for v in variants]
        elif isinstance(ty, list):
            rest = {k: v for k, v in schema.items() if k not in ("type", "nullable")}
            parts = [child({**rest, "type": t}, short, own) for t in ty]
        elif _is_object(schema):
            candidates = [_pascal(title)] if isinstance(title, str) and title else []
            names = [*candidates, short, parent + short]
            share = bool(candidates) or not own
            parts = [self._object(schema, names, defs, depth, share=share)]
        elif ty == "object" and isinstance(extra, dict) and extra:
            parts = [f"dict[str, {child(extra, f'{short}Value')}]"]
        elif ty == "array" and (isinstance(schema.get("items"), dict) or schema.get("prefixItems")):
            # JSON arrays reach code as lists, so `prefixItems` slots join the item union.
            items = schema.get("items")
            slots = [
                *(schema.get("prefixItems") or []),
                *([items] if isinstance(items, dict) else []),
            ]
            elements = list(dict.fromkeys(child(slot, f"{short}Item") for slot in slots))
            parts = [f"list[{'Any' if 'Any' in elements else ' | '.join(elements)}]"]
        else:
            return _schema_to_type(schema)
        unique = list(dict.fromkeys(parts))
        if "Any" in unique:
            return "Any"
        if schema.get("nullable") and "None" not in unique:
            unique.append("None")
        return " | ".join(unique)

    def details(
        self,
        raw: Any,
        *,
        names: str,
        short: str,
        parent: str,
        defs: dict[str, Any],
        depth: int = 0,
        own: bool = False,
    ) -> str:
        """A schema's prose and constraints, unless its title only repeats ``names``.

        Takes what ``type_of`` took for the same schema, so that schemas folded in
        from inside it, such as a union's branches, are labeled with their classes.
        """
        schema = _resolve(raw, defs)
        prose = _prose(schema)
        if not schema.get("description") and _pascal(prose) in re.findall(r"\w+", names):
            prose = ""
        text = "\n".join(line.strip() for line in prose.splitlines() if line.strip())
        parts = _constraints(schema)
        if depth < _MAX_SCHEMA_DEPTH:
            parts += self._nested_details(
                schema, short=short, parent=parent, defs=defs, depth=depth + 1, own=own
            )
        return f"{text} ({', '.join(parts)})".strip() if parts else text

    def _nested_details(
        self,
        schema: dict[str, Any],
        *,
        short: str,
        parent: str,
        defs: dict[str, Any],
        depth: int,
        own: bool,
    ) -> list[str]:
        """Details of the schemas inside ``schema`` that have no line of their own."""
        parts = []

        def fold(
            label: str, sub: Any, short: str, *, typed: bool = False, own: bool = False
        ) -> None:
            ty = self.type_of(sub, short=short, parent=parent, defs=defs, depth=depth, own=own)
            text = self.details(
                sub, names=ty, short=short, parent=parent, defs=defs, depth=depth, own=own
            )
            head = ": ".join(part for part in (label, ty if typed else "") if part)
            if text or (label and typed):
                parts.append(f"{head}: {' '.join(text.split())}" if text else head)

        item = f"{short}Item"
        if isinstance(schema.get("items"), dict):
            fold("items", schema["items"], item)
        for index, slot in enumerate(schema.get("prefixItems") or []):
            fold(f"[{index}]", slot, item, typed=True)
        for variant in schema.get("anyOf") or schema.get("oneOf") or []:
            fold("", _with_shared_fields(schema, variant, defs), short, typed=True, own=own)
        untyped = [
            (f"keys matching {pattern}", value)
            for pattern, value in (schema.get("patternProperties") or {}).items()
        ]
        extra = schema.get("additionalProperties")
        if isinstance(extra, dict) and extra:
            if schema.get("properties"):
                untyped.append(("other keys", extra))
            else:
                fold("values", extra, f"{short}Value")
        for label, value in untyped:
            # A `TypedDict` can't type these keys, so an object here has no class to name.
            if _is_object(target := _resolve(value, defs)):
                parts.append(f"{label}: {_format_scalar(target)}")
            else:
                fold(label, value, f"{short}Value", typed=True)
        return parts

    def _claim(self, candidates: list[str]) -> str:
        valid = [
            name
            for name in candidates
            if name.isidentifier() and not keyword.iskeyword(name) and name not in _TYPING_NAMES
        ] or ["Type"]
        numbered = (f"{valid[0]}{n}" for n in itertools.count(2))
        name = next(name for name in itertools.chain(valid, numbered) if name not in self._taken)
        self._taken.add(name)
        self.sources[name] = ""  # Taken; the source follows once the fields are rendered.
        return name

    def _define(self, name: str, fields: _Fields, optional: bool) -> None:
        self.sources[name] = _typed_dict_source(name, fields, optional)
        self._field_types[name] = " ".join(ty for _, ty, _ in fields)

    def _fields(
        self, schema: dict[str, Any], *, parent: str, defs: dict[str, Any], depth: int
    ) -> tuple[_Fields, bool]:
        """Each property's type, and whether every key is optional (none required)."""
        required = {key for key in schema.get("required") or [] if isinstance(key, str)}
        fields = []
        for key, raw in schema["properties"].items():
            ty = self.type_of(raw, short=_pascal(key), parent=parent, defs=defs, depth=depth + 1)
            details = self.details(
                raw,
                names=f"{_pascal(key)} {ty}",
                short=_pascal(key),
                parent=parent,
                defs=defs,
                depth=depth + 1,
            )
            if required and key not in required:
                ty = f"NotRequired[{ty}]"
            fields.append((key, ty, details))
        return tuple(fields), not required

    def _object(
        self,
        schema: dict[str, Any],
        candidates: list[str],
        defs: dict[str, Any],
        depth: int,
        *,
        share: bool,
    ) -> str:
        fields, optional = self._fields(schema, parent=candidates[0], defs=defs, depth=depth)
        shape = repr((fields, optional) if share else (candidates, fields, optional))
        if shape not in self._by_shape:
            name = self._by_shape[shape] = self._claim(candidates)
            self._define(name, fields, optional)
        return self._by_shape[shape]

    def _ref(self, name: str, target: Any, *, parent: str, defs: dict[str, Any], depth: int) -> str:
        """A ``$defs`` entry, named after its key. Claimed before its fields, so it may recurse."""
        target = _effective_schema(target, defs)
        if not _is_object(target):
            return self.type_of(
                target, short=_pascal(name), parent=parent, defs=defs, depth=depth + 1
            )
        key = [target, _referenced_defs(target, defs)]
        shape = "$ref " + json.dumps(key, sort_keys=True, default=str)
        if shape not in self._by_shape:
            cls = self._by_shape[shape] = self._claim([_pascal(name), parent + _pascal(name)])
            # Each target is defined once, so nesting through refs needs no depth limit.
            fields, optional = self._fields(target, parent=cls, defs=defs, depth=0)
            self._define(cls, fields, optional)
            self._by_shape.setdefault(repr((fields, optional)), cls)
        return self._by_shape[shape]


def _sanitise_param(raw: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_]", "_", raw).strip("_")
    if not cleaned:
        cleaned = "arg"
    if cleaned[0].isdigit():
        cleaned = f"_{cleaned}"
    if keyword.iskeyword(cleaned):
        cleaned = f"{cleaned}_"
    return cleaned


@dataclass(frozen=True)
class RenderedParam:
    """One parameter as it appears in a generated tool function."""

    py_name: str
    raw_name: str
    type_expr: str
    is_required: bool
    schema_default: str | None
    """``repr()`` of the schema's default value if present; otherwise ``None``."""


@dataclass(frozen=True)
class RenderedTool:
    """Structured tool ready for stub or catalog rendering.

    A tool with exactly one required parameter takes it positionally or by
    keyword; every other parameter is keyword-only.

    Argument forwarding rules (Option A):

    - Required, no schema default: ``name: T``; always forwarded.
    - Required, schema default: ``name: T = <default>``; always forwarded.
    - Optional (with or without schema default): ``name: T | None = _MISSING``
      in the on-disk stub (forwarded only if the caller passed a value, so
      the host-side tool's own default behaviour applies on omission); the
      catalog renders this as ``name: T | None = ...`` since the sentinel is
      an implementation detail. Schema default (when present) is surfaced in
      the docstring rather than baked into the signature, since Python erases
      "argument was not passed" once a real default lands in the parameter
      slot.
    """

    attribute: str
    dotted_path: str
    namespace: str | None
    docstring: str
    params: tuple[RenderedParam, ...]
    return_type: str
    types: tuple[str, ...]
    """Source of each ``TypedDict`` the signature uses, transitively, parents first."""

    def signature_for(self, target: Target) -> str:
        """Return the ``def name(...) -> T:`` line for the requested target."""
        params = _render_params(self.params, target=target)
        return f"def {self.attribute}({params}) -> {self.return_type}:"

    @property
    def needs_missing_sentinel(self) -> bool:
        return any(not p.is_required for p in self.params)


def _render_params(params: tuple[RenderedParam, ...], *, target: Target) -> str:
    """Render the parameter list; a sole required parameter may be positional."""
    pieces: list[str] = []
    optional_default = "_MISSING" if target == "stub" else "..."
    positional = sum(p.is_required for p in params) == 1
    for i, p in enumerate(params):
        if i == int(positional):
            pieces.append("*")
        if p.is_required:
            if p.schema_default is None:
                pieces.append(f"{p.py_name}: {p.type_expr}")
            else:
                pieces.append(f"{p.py_name}: {p.type_expr} = {p.schema_default}")
        else:
            pieces.append(f"{p.py_name}: {_ensure_optional_type(p.type_expr)} = {optional_default}")
    return ", ".join(pieces)


def _ensure_optional_type(type_expr: str) -> str:
    """Return ``type_expr`` with ``| None`` added if it doesn't already end with it."""
    return type_expr if type_expr.endswith("| None") else f"{type_expr} | None"


@dataclass(frozen=True)
class StubFile:
    path: str
    source: str


def render_tools(tools: list[NamespacedTool]) -> list[RenderedTool]:
    """Build a ``RenderedTool`` for each tool, in order.

    Captures everything stub and catalog rendering need: signature parts,
    return type and its ``TypedDict``s, formatted docstring, dotted path,
    namespace. Tools of one module share their ``TypedDict``s; names are
    unique across modules and claimed in attribute order, so stubs and the
    catalog agree on them.
    """
    taken = {t.attribute for t in tools}
    modules = {ns: _ModuleTypes(taken) for ns in {t.namespace for t in tools}}
    rendered = {
        id(nt): _render_tool(nt, modules[nt.namespace])
        for nt in sorted(tools, key=lambda t: t.attribute)
    }
    return [rendered[id(nt)] for nt in tools]


def render_tool(nt: NamespacedTool) -> RenderedTool:
    """Build a ``RenderedTool`` for a single tool; see ``render_tools``."""
    return render_tools([nt])[0]


def _render_tool(nt: NamespacedTool, types: _ModuleTypes) -> RenderedTool:
    declaration = nt.resolved.tool._get_declaration()
    schema: dict[str, Any] = _schema_dict_from_declaration(declaration)

    props: dict[str, Any] = dict(schema.get("properties") or {})
    required = set(schema.get("required") or [])
    ordered = sorted(props.items(), key=lambda kv: (kv[0] not in required, kv[0]))

    tool = nt.resolved.tool
    inner = tool._wrapped if isinstance(tool, ToolResultArtifactTool) else tool
    keywords = parameter_keywords(inner)
    defs = _definitions(schema)
    params: list[RenderedParam] = []
    param_details: list[tuple[str, str]] = []

    seen_param_names: dict[str, str] = {}

    for raw_name, subschema in ordered:
        py_name = _sanitise_param(raw_name)
        existing_raw_name = seen_param_names.get(py_name)
        if existing_raw_name is not None:
            raise PythonNameCollisionError(
                f"Tool {nt.tool_name!r} has parameter names {existing_raw_name!r} and "
                f"{raw_name!r} that both map to Python parameter {py_name!r}. Rename one "
                "of the tool parameters so the generated stub signature is unambiguous."
            )
        seen_param_names[py_name] = raw_name
        if raw_name in keywords:
            subschema = _with_keywords(subschema, keywords[raw_name])
        short, parent = _pascal(raw_name), _pascal(nt.attribute)
        type_expr = types.type_of(subschema, short=short, parent=parent, defs=defs)
        default = _python_default(_effective_schema(subschema, defs))
        is_required = raw_name in required
        params.append(
            RenderedParam(
                py_name=py_name,
                raw_name=raw_name,
                type_expr=type_expr,
                is_required=is_required,
                schema_default=default,
            )
        )
        details = types.details(
            subschema, names=f"{short} {type_expr}", short=short, parent=parent, defs=defs
        )
        if details:
            param_details.append((py_name, details))

    description = ""
    if declaration is not None and declaration.description:
        description = declaration.description
    elif tool.description:
        description = tool.description
    response = response_schema(inner) or getattr(declaration, "response_json_schema", None)
    return_type = "Any"
    returns = ""
    if isinstance(response, dict) and response:
        defs = _definitions(response)
        short = _pascal(nt.attribute) + "Response"
        return_type = types.type_of(response, short=short, parent="", defs=defs, own=True)
        returns = types.details(
            response, names=return_type, short=short, parent="", defs=defs, own=True
        )

    return RenderedTool(
        attribute=nt.attribute,
        dotted_path=nt.dotted_path,
        namespace=nt.namespace,
        docstring=_format_docstring(
            description=describe(inner, description), param_details=param_details, returns=returns
        ),
        params=tuple(params),
        return_type=return_type,
        types=types.uses(" ".join([return_type, *(p.type_expr for p in params)])),
    )


def render_tool_source(rt: RenderedTool) -> str:
    """Render the on-disk Python stub source for a tool."""
    sig = rt.signature_for("stub")
    # `NotRequired` is 3.11+; annotations are never evaluated, so a sandbox on
    # 3.10 only needs the import kept out of runtime.
    not_required = any("NotRequired[" in t for t in rt.types)
    lines: list[str] = [
        "# Generated by adk-code-mode. Do not edit.",
        "from __future__ import annotations",
        "",
        f"from typing import {'TYPE_CHECKING, ' if not_required else ''}Any, Literal, TypedDict",
        "",
        "from adk_code_mode_sandbox._rpc_client import call as _call",
        "",
    ]
    if not_required:
        lines.extend(["if TYPE_CHECKING:", "    from typing import NotRequired", ""])
    lines.append("")
    if rt.needs_missing_sentinel:
        lines.extend(["_MISSING = object()", "", ""])
    for source in rt.types:
        lines.extend([source, "", ""])
    lines.append(sig)
    lines.append(f"    {rt.docstring}")

    unconditional = [p for p in rt.params if p.is_required]
    optional = [p for p in rt.params if not p.is_required]
    if unconditional:
        lines.append("    _args: dict[str, Any] = {")
        for p in unconditional:
            lines.append(f"        {p.raw_name!r}: {p.py_name},")
        lines.append("    }")
    else:
        lines.append("    _args: dict[str, Any] = {}")
    for p in optional:
        lines.append(f"    if {p.py_name} is not _MISSING:")
        lines.append(f"        _args[{p.raw_name!r}] = {p.py_name}")
    lines.append(f"    return _call({rt.dotted_path!r}, _args)")
    lines.append("")
    return "\n".join(lines)


def render_namespace_init(tools: list[NamespacedTool]) -> str:
    """Render ``__init__.py`` for a namespace package.

    Re-exports each tool in the namespace so the model can write
    ``from tools.<namespace> import <name>``.
    """
    sorted_tools = sorted(tools, key=lambda t: t.attribute)
    imports = "\n".join(f"from .{t.attribute} import {t.attribute}" for t in sorted_tools)
    all_list = ", ".join(repr(t.attribute) for t in sorted_tools)
    header = "# Generated by adk-code-mode. Do not edit.\n"
    return f"{header}from __future__ import annotations\n\n{imports}\n\n__all__ = [{all_list}]\n"


_ROOT_MARKER = "# Generated by adk-code-mode. Do not edit.\n"


_ERRORS = ("HTTPStatusError", "ToolError")


def render_root_init(top_level: list[NamespacedTool]) -> str:
    """Render the generated ``tools`` package ``__init__.py``.

    Re-exports the errors a tool call raises and any top-level (non-namespaced)
    tools, so the model can write ``from tools import <name>``. Namespaced tools
    are *not* re-exported here — the model uses ``from tools.<namespace> import
    <name>``, which only loads that namespace's stubs.
    """
    sorted_tools = sorted(top_level, key=lambda t: t.attribute)
    imports = "\n".join(
        [
            f"from adk_code_mode_sandbox._rpc_client import {', '.join(_ERRORS)}",
            *(f"from .{t.attribute} import {t.attribute}" for t in sorted_tools),
        ]
    )
    all_list = ", ".join(repr(name) for name in [*_ERRORS, *(t.attribute for t in sorted_tools)])
    return (
        f"{_ROOT_MARKER}from __future__ import annotations\n\n{imports}\n\n__all__ = [{all_list}]\n"
    )


def render_tree(namespaced: list[NamespacedTool]) -> list[StubFile]:
    """Render the full stub tree for a list of tools.

    Files are returned with POSIX paths rooted at the generated ``tools``
    package directory. The runtime mounts that package directory at ``/tools``
    and adds its parent to ``sys.path`` so ``import tools`` resolves directly
    to ``/tools/__init__.py``. The root ``__init__.py`` re-exports top-level tools (so
    ``from tools import <name>`` works) but does **not** re-export
    namespaced tools — the model receives a tool catalog up-front and writes
    ``from tools.<namespace> import <name>`` directly, so eagerly re-exporting
    every stub from the root would be wasteful at large surfaces.
    """
    per_tool = sorted(namespaced, key=lambda t: t.dotted_path)
    files: list[StubFile] = []

    grouped: dict[str | None, list[NamespacedTool]] = {}
    for nt in per_tool:
        grouped.setdefault(nt.namespace, []).append(nt)

    for nt, rendered in zip(per_tool, render_tools(per_tool)):
        sub = "" if nt.namespace is None else f"{nt.namespace}/"
        files.append(StubFile(path=f"{sub}{nt.attribute}.py", source=render_tool_source(rendered)))

    for ns, tools in grouped.items():
        if ns is None:
            continue
        files.append(
            StubFile(
                path=f"{ns}/__init__.py",
                source=render_namespace_init(tools),
            )
        )

    top_level = grouped.get(None, [])
    files.append(StubFile(path="__init__.py", source=render_root_init(top_level)))
    return sorted(files, key=lambda f: f.path)


__all__ = [
    "RenderedParam",
    "RenderedTool",
    "StubFile",
    "render_namespace_init",
    "render_root_init",
    "render_tool",
    "render_tool_source",
    "render_tools",
    "render_tree",
]
