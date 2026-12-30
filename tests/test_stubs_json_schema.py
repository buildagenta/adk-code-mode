# SPDX-FileCopyrightText: 2025-present Agenta <hello@buildagenta.com>
#
# SPDX-License-Identifier: Apache-2.0
"""Coverage of the JSON Schema keyword set, vocabulary by vocabulary.

Grounded in JSON Schema 2020-12 (Core, Applicator, Validation, Meta-Data,
Format-Annotation and Content vocabularies) plus the OpenAPI 3.0 dialect's
`nullable` and singular `example`, since OpenAPI documents are what tools are
built from in practice.

The contract each test asserts is the same: everything the schema says about a
value must reach the generated stub, because the stub and its docstring are the
whole of what the model sees. ``TestEveryKeywordReachesTheStub`` holds that for
every keyword, for parameters and responses.
"""

from __future__ import annotations

from collections.abc import Callable

from google.adk.tools.base_tool import BaseTool
from google.genai import types as genai_types

from adk_code_mode.tools import namespacing, stubs
from adk_code_mode.tools.normaliser import ResolvedTool


class _SchemaTool(BaseTool):
    def __init__(
        self, name: str, *, schema: dict[str, object], response: dict[str, object] | None = None
    ) -> None:
        super().__init__(name=name, description="Tool.")
        self._schema = schema
        self._response = response

    def _get_declaration(self) -> genai_types.FunctionDeclaration | None:
        return genai_types.FunctionDeclaration(
            name=self.name,
            description=self.description,
            parameters_json_schema=self._schema,
            response_json_schema=self._response,
        )


def _render(
    properties: dict[str, object],
    *,
    required: list[str] | None = None,
    response: dict[str, object] | None = None,
) -> str:
    """Render a one-tool stub whose body is the given properties."""
    schema: dict[str, object] = {"type": "object", "properties": properties}
    if required:
        schema["required"] = required
    tool = _SchemaTool("op", schema=schema, response=response)
    resolved = [ResolvedTool(tool=tool, toolset=None)]
    return stubs.render_tool_source(stubs.render_tool(namespacing.build(resolved)[0]))


class TestValidationVocabularyAnyInstance:
    """§6.1 — `type`, `enum`, `const`."""

    def test_type_maps_to_python_primitives(self) -> None:
        source = _render(
            {
                "s": {"type": "string"},
                "i": {"type": "integer"},
                "n": {"type": "number"},
                "b": {"type": "boolean"},
            },
            required=["s", "i", "n", "b"],
        )
        assert "s: str" in source
        assert "i: int" in source
        assert "n: float" in source
        assert "b: bool" in source

    def test_union_type_array_becomes_pep604_union(self) -> None:
        source = _render({"x": {"type": ["string", "integer"]}}, required=["x"])
        assert "x: str | int" in source

    def test_enum_becomes_literal_in_the_signature(self) -> None:
        source = _render(
            {"colour": {"type": "string", "enum": ["red", "green"]}}, required=["colour"]
        )
        assert "colour: Literal['red', 'green']" in source

    def test_const_reaches_the_docstring(self) -> None:
        source = _render({"kind": {"type": "string", "const": "rule"}})
        assert "const=rule" in source


class TestValidationVocabularyNumeric:
    """§6.2 — `multipleOf`, `maximum`, `exclusiveMaximum`, `minimum`, `exclusiveMinimum`."""

    def test_all_numeric_bounds_reach_the_docstring(self) -> None:
        source = _render(
            {
                "ratio": {
                    "type": "number",
                    "minimum": 0,
                    "maximum": 1,
                    "exclusiveMinimum": -1,
                    "exclusiveMaximum": 2,
                    "multipleOf": 0.5,
                }
            }
        )
        for expected in (
            "minimum=0",
            "maximum=1",
            "exclusiveMinimum=-1",
            "exclusiveMaximum=2",
            "multipleOf=0.5",
        ):
            assert expected in source

    def test_bounds_on_array_items_are_not_hidden_by_the_list_type(self) -> None:
        """`list[int]` erases the item schema, so the bound is folded upward."""
        source = _render(
            {
                "daysOfWeek": {
                    "type": "array",
                    "items": {"type": "integer", "minimum": 1, "maximum": 7},
                }
            }
        )
        assert "daysOfWeek: list[int]" in source
        assert "items: (minimum=1, maximum=7)" in source


class TestValidationVocabularyString:
    """§6.3 — `maxLength`, `minLength`, `pattern`."""

    def test_string_constraints_reach_the_docstring(self) -> None:
        source = _render(
            {"code": {"type": "string", "minLength": 3, "maxLength": 3, "pattern": "^[A-Z]{3}$"}}
        )
        assert "minLength=3" in source
        assert "maxLength=3" in source
        assert "pattern=^[A-Z]{3}$" in source


class TestValidationVocabularyArray:
    """§6.4 — `maxItems`, `minItems`, `uniqueItems`, `maxContains`, `minContains`."""

    def test_array_cardinality_reaches_the_docstring(self) -> None:
        source = _render(
            {
                "tags": {
                    "type": "array",
                    "items": {"type": "string"},
                    "minItems": 1,
                    "maxItems": 10,
                    "uniqueItems": True,
                    "minContains": 1,
                    "maxContains": 3,
                }
            }
        )
        for expected in (
            "minItems=1",
            "maxItems=10",
            "uniqueItems=true",
            "minContains=1",
            "maxContains=3",
        ):
            assert expected in source


class TestValidationVocabularyObject:
    """§6.5 — `maxProperties`, `minProperties`, `required`, `dependentRequired`."""

    def test_property_counts_reach_the_docstring(self) -> None:
        source = _render({"meta": {"type": "object", "minProperties": 1, "maxProperties": 5}})
        assert "minProperties=1" in source
        assert "maxProperties=5" in source

    def test_required_marks_nested_fields(self) -> None:
        source = _render(
            {
                "window": {
                    "type": "object",
                    "properties": {"from": {"type": "string"}, "to": {"type": "string"}},
                    "required": ["from"],
                }
            }
        )
        assert "'from': 'str'," in source
        assert "'to': 'NotRequired[str]'," in source

    def test_required_at_the_top_level_drops_the_optional_sentinel(self) -> None:
        source = _render({"a": {"type": "string"}, "b": {"type": "string"}}, required=["a"])
        assert "a: str," in source
        assert "b: str | None = _MISSING" in source

    def test_dependent_required_reaches_the_docstring(self) -> None:
        source = _render(
            {
                "payment": {
                    "type": "object",
                    "properties": {"card": {"type": "string"}, "cvv": {"type": "string"}},
                    "dependentRequired": {"card": ["cvv"]},
                }
            }
        )
        assert "card requires cvv" in source


class TestApplicatorVocabulary:
    """§10 — `properties`, `items`, `prefixItems`, `additionalProperties`,
    `patternProperties`, `allOf`, `anyOf`, `oneOf`."""

    def test_nested_properties_are_expanded_recursively(self) -> None:
        source = _render(
            {
                "conditions": {
                    "type": "object",
                    "properties": {
                        "timeRange": {
                            "type": "object",
                            "properties": {"from": {"type": "string"}},
                        }
                    },
                }
            }
        )
        assert "conditions: Conditions" in source
        assert "timeRange: TimeRange" in source
        assert "'from': 'str'" in source

    def test_prefix_items_lists_each_slot(self) -> None:
        source = _render(
            {"pair": {"type": "array", "prefixItems": [{"type": "string"}, {"type": "integer"}]}},
            required=["pair"],
        )
        assert "pair: list[str | int]" in source
        assert "[0]: str, [1]: int" in source

    def test_prefix_items_object_slots_expand_their_properties(self) -> None:
        source = _render(
            {
                "pair": {
                    "type": "array",
                    "prefixItems": [
                        {"type": "string"},
                        {
                            "type": "object",
                            "required": ["lat", "lng"],
                            "properties": {
                                "lat": {"type": "number"},
                                "lng": {"type": "number"},
                            },
                        },
                    ],
                }
            },
            required=["pair"],
        )
        assert "pair: list[str | PairItem]" in source
        assert "[0]: str, [1]: PairItem" in source
        assert "class PairItem(TypedDict):\n    lat: float\n    lng: float" in source

    def test_additional_properties_schema_types_an_open_map(self) -> None:
        source = _render(
            {"labels": {"type": "object", "additionalProperties": {"type": "string"}}},
            required=["labels"],
        )
        assert "labels: dict[str, str]" in source

    def test_additional_properties_false_is_stated(self) -> None:
        source = _render(
            {
                "conditions": {
                    "type": "object",
                    "properties": {"a": {"type": "string"}},
                    "additionalProperties": False,
                }
            }
        )
        assert "no other keys" in source

    def test_pattern_properties_keys_are_stated(self) -> None:
        source = _render({"env": {"type": "object", "patternProperties": {"^[A-Z_]+$": {}}}})
        assert "keys matching ^[A-Z_]+$: Any" in source

    def test_objects_under_untyped_keys_keep_their_fields(self) -> None:
        value = {"type": "object", "properties": {"port": {"type": "integer"}}}
        source = _render(
            {
                "servers": {"type": "object", "patternProperties": {"^srv": value}},
                "config": {
                    "type": "object",
                    "properties": {"name": {"type": "string"}},
                    "additionalProperties": value,
                },
            }
        )
        fields = '{"type": "object", "properties": {"port": {"type": "integer"}}}'
        assert f"keys matching ^srv: {fields}" in source
        assert f"other keys: {fields}" in source

    def test_allof_wrapped_ref_keeps_description_and_properties(self) -> None:
        """OpenAPI 3.0 spells a nullable `$ref` this way; the wrapper must not
        mask the target."""
        source = _render(
            {
                "capacity": {
                    "allOf": [
                        {
                            "type": "object",
                            "description": "Min/max capacity range.",
                            "properties": {"min": {"type": "integer"}},
                        }
                    ],
                    "nullable": True,
                }
            }
        )
        assert "Min/max capacity range." in source
        assert "min: int" in source

    def test_allof_merges_properties_from_each_branch(self) -> None:
        """OpenAPI 3.0 extends a `$ref` with extra fields via a second `allOf`
        object; those keys must join the first object's, not replace them."""
        source = _render(
            {
                "page": {
                    "allOf": [
                        {
                            "type": "object",
                            "required": ["limit"],
                            "properties": {"limit": {"type": "integer"}},
                        },
                        {
                            "required": ["cursor"],
                            "properties": {"cursor": {"type": "string"}},
                        },
                    ]
                }
            }
        )
        assert "class Page(TypedDict):\n    limit: int\n    cursor: str" in source

    def test_anyof_becomes_a_union_and_a_lone_branch_is_folded(self) -> None:
        source = _render(
            {
                "many": {"anyOf": [{"type": "string"}, {"type": "integer"}]},
                "one": {"anyOf": [{"type": "string", "description": "Only branch."}]},
            },
            required=["many", "one"],
        )
        assert "many: str | int" in source
        assert "one: str" in source
        assert "Only branch." in source

    def test_oneof_object_branches_expand_their_properties(self) -> None:
        """A discriminator union has no `properties` at the `oneOf` itself.

        Each branch is a class of its own, with its details under the class's name.
        """
        source = _render(
            {
                "tools": {
                    "type": "array",
                    "items": {
                        "oneOf": [
                            {
                                "type": "object",
                                "additionalProperties": False,
                                "required": ["type", "specUrl"],
                                "properties": {
                                    "type": {"type": "string", "enum": ["openapi"]},
                                    "specUrl": {"type": "string"},
                                    "operationOverrides": {
                                        "type": "array",
                                        "items": {
                                            "type": "object",
                                            "required": ["sourceId", "enabled"],
                                            "properties": {
                                                "sourceId": {"type": "string"},
                                                "enabled": {"type": "boolean"},
                                            },
                                        },
                                    },
                                },
                            },
                            {
                                "type": "object",
                                "additionalProperties": False,
                                "required": ["type", "url"],
                                "properties": {
                                    "type": {"type": "string", "enum": ["mcp"]},
                                    "url": {"type": "string"},
                                    "toolOverrides": {
                                        "type": "array",
                                        "items": {
                                            "type": "object",
                                            "required": ["sourceId", "enabled"],
                                            "properties": {
                                                "sourceId": {"type": "string"},
                                                "enabled": {"type": "boolean"},
                                            },
                                        },
                                    },
                                },
                            },
                        ]
                    },
                }
            },
            required=["tools"],
        )
        assert "tools: list[ToolsItem | OpToolsItem]" in source
        assert "ToolsItem: (no other keys), OpToolsItem: (no other keys)" in source
        assert "type: Literal['openapi']\n    specUrl: str\n" in source
        assert "operationOverrides: NotRequired[list[OperationOverridesItem]]" in source
        assert "type: Literal['mcp']\n    url: str\n" in source
        assert "sourceId: str\n    enabled: bool" in source

    def test_oneof_branches_show_their_discriminator_value(self) -> None:
        source = _render(
            {
                "tool": {
                    "discriminator": {"propertyName": "kind"},
                    "oneOf": [
                        {
                            "type": "object",
                            "properties": {
                                "kind": {"const": "http"},
                                "path": {"type": "string"},
                            },
                        },
                        {
                            "type": "object",
                            "properties": {
                                "kind": {"const": "stdio"},
                                "command": {"type": "string"},
                            },
                        },
                    ],
                }
            }
        )
        assert "# (const=http)\n    kind: Any\n    path: str" in source
        assert "# (const=stdio)\n    kind: Any\n    command: str" in source

    def test_parent_required_applies_to_oneof_branch_properties(self) -> None:
        source = _render(
            {
                "target": {
                    "required": ["value"],
                    "oneOf": [
                        {
                            "type": "object",
                            "properties": {"value": {"type": "string"}},
                        },
                        {
                            "type": "object",
                            "properties": {"value": {"type": "integer"}},
                        },
                    ],
                }
            }
        )
        assert "class Target(TypedDict):\n    value: str" in source
        assert "class OpTarget(TypedDict):\n    value: int" in source

    def test_oneof_branch_prose_is_preserved(self) -> None:
        source = _render(
            {
                "target": {
                    "oneOf": [
                        {
                            "type": "object",
                            "title": "Email target",
                            "properties": {"value": {"type": "string"}},
                        },
                        {
                            "type": "object",
                            "description": "Phone target.",
                            "properties": {"value": {"type": "integer"}},
                        },
                    ],
                }
            }
        )
        assert "target: EmailTarget | Target | None" in source
        assert "Target: Phone target." in source

    def test_shared_properties_join_each_oneof_branch(self) -> None:
        source = _render(
            {
                "payment": {
                    "properties": {"id": {"type": "string"}},
                    "required": ["id"],
                    "oneOf": [
                        {
                            "type": "object",
                            "properties": {
                                "type": {"type": "string", "enum": ["card"]},
                                "cardNumber": {"type": "string"},
                            },
                        },
                        {
                            "type": "object",
                            "properties": {
                                "type": {"type": "string", "enum": ["bank"]},
                                "iban": {"type": "string"},
                            },
                        },
                    ],
                }
            }
        )
        for kind, field in (("card", "cardNumber"), ("bank", "iban")):
            assert (
                "    id: str\n"
                f"    type: NotRequired[Literal['{kind}']]\n"
                f"    {field}: NotRequired[str]"
            ) in source


class TestMetaDataVocabulary:
    """§9 — `title`, `description`, `default`, `deprecated`, `readOnly`,
    `writeOnly`, `examples`."""

    def test_description_reaches_the_docstring(self) -> None:
        source = _render({"label": {"type": "string", "description": "Human label."}})
        assert "label: Human label." in source

    def test_title_is_used_when_there_is_no_description(self) -> None:
        source = _render({"label": {"type": "string", "title": "Human label"}})
        assert "label: Human label" in source

    def test_default_is_documented_rather_than_baked_into_the_signature(self) -> None:
        source = _render({"expand": {"type": "boolean", "default": False}})
        assert "(default=false)" in source
        assert "expand: bool = False" not in source

    def test_nested_default_reaches_the_docstring(self) -> None:
        source = _render(
            {
                "opts": {
                    "type": "object",
                    "properties": {"expand": {"type": "boolean", "default": False}},
                }
            }
        )
        assert "default=false" in source

    def test_deprecated_read_only_and_write_only_are_flagged(self) -> None:
        source = _render(
            {
                "old": {"type": "string", "deprecated": True},
                "computed": {"type": "string", "readOnly": True},
                "secret": {"type": "string", "writeOnly": True},
            }
        )
        assert "deprecated" in source
        assert "read-only" in source
        assert "write-only" in source

    def test_examples_plural_and_singular_both_reach_the_docstring(self) -> None:
        source = _render(
            {
                "start": {"type": "string", "examples": ["18:00", "19:30"]},
                "end": {"type": "string", "example": "23:59"},
            }
        )
        assert "examples=18:00, 19:30" in source
        assert "example=23:59" in source


class TestFormatAndContentVocabularies:
    """§7 `format`, §8 `contentEncoding` / `contentMediaType`."""

    def test_format_reaches_the_docstring(self) -> None:
        source = _render({"day": {"type": "string", "format": "date"}})
        assert "format=date" in source

    def test_content_keywords_reach_the_docstring(self) -> None:
        source = _render(
            {
                "blob": {
                    "type": "string",
                    "contentEncoding": "base64",
                    "contentMediaType": "image/png",
                }
            }
        )
        assert "contentEncoding=base64" in source
        assert "contentMediaType=image/png" in source


class TestOpenApiDialect:
    """OpenAPI 3.0's departures from JSON Schema proper."""

    def test_nullable_widens_the_type(self) -> None:
        source = _render({"note": {"type": "string", "nullable": True}}, required=["note"])
        assert "note: str | None" in source

    def test_gemini_schema_casing_is_normalised(self) -> None:
        """With ADK's `JSON_SCHEMA_FOR_FUNC_DECL` off, schemas arrive via a
        Gemini `types.Schema`: upper-cased types, snake_cased keywords."""
        source = _render(
            {
                "label": {"type": "STRING", "max_length": 255},
                "tags": {"type": "ARRAY", "min_items": 1, "items": {"type": "STRING"}},
            }
        )
        assert "label: str | None" in source
        assert "maxLength=255" in source
        assert "tags: list[str] | None" in source
        assert "minItems=1" in source


class TestEveryKeywordReachesTheStub:
    """Every keyword reaches the stub, for parameters and responses alike.

    The keyword list is read from the meta-schemas, so a new one fails here
    until it is rendered or named in ``stubs._OMITTED``.
    """

    # A schema using each keyword, and the text that shows the keyword arrived.
    # Any other keyword is tried with a marker value, as an unknown one would be.
    SAMPLES: dict[str, tuple[dict[str, object], str]] = {
        "additionalProperties": (
            {"type": "object", "additionalProperties": {"type": "string", "format": "marker"}},
            "values: (format=marker)",
        ),
        "allOf": ({"allOf": [{"type": "string", "format": "marker"}]}, "format=marker"),
        "anyOf": (
            {"anyOf": [{"type": "string", "format": "marker"}, {"type": "null"}]},
            "str: (format=marker)",
        ),
        "oneOf": (
            {"oneOf": [{"type": "string", "format": "marker"}, {"type": "integer"}]},
            "str: (format=marker)",
        ),
        "items": (
            {"type": "array", "items": {"type": "string", "description": "marker"}},
            "items: marker",
        ),
        "prefixItems": (
            {"type": "array", "prefixItems": [{"type": "string", "description": "marker"}]},
            "[0]: str: marker",
        ),
        "patternProperties": (
            {"type": "object", "patternProperties": {"^x": {"type": "string"}}},
            "keys matching ^x: str",
        ),
        "properties": (
            {"type": "object", "properties": {"marker": {"type": "string"}}},
            "marker: str",
        ),
        "required": (
            {"type": "object", "properties": {"a": {}, "b": {}}, "required": ["a"]},
            "equired",
        ),
        "dependentRequired": (
            {"type": "object", "dependentRequired": {"a": ["b"]}},
            "a requires b",
        ),
        "type": ({"type": "integer"}, "int"),
        "nullable": ({"type": "string", "enum": ["a"], "nullable": True}, "None"),
        "enum": ({"type": "string", "enum": ["marker"]}, "Literal['marker'"),
        "title": ({"type": "string", "title": "marker"}, "marker"),
        "description": ({"type": "string", "description": "marker"}, "marker"),
        "default": ({"type": "string", "default": "marker"}, "marker"),
        "examples": ({"type": "string", "examples": ["a", "b", "marker"]}, "marker"),
        "deprecated": ({"type": "string", "deprecated": True}, "deprecated"),
        "readOnly": ({"type": "string", "readOnly": True}, "read-only"),
        "writeOnly": ({"type": "string", "writeOnly": True}, "write-only"),
        "discriminator": (
            {
                "discriminator": {"propertyName": "kind"},
                "oneOf": [
                    {"type": "object", "properties": {"kind": {"const": "marker"}}},
                    {"type": "object", "properties": {"kind": {"const": "other"}}},
                ],
            },
            "marker",
        ),
    }

    # OpenAPI's own keywords, and extensions in common use.
    OPENAPI = {"nullable", "discriminator", "example", "x-enum-descriptions"}

    @staticmethod
    def _spec_keywords() -> set[str]:
        from jsonschema_specifications import REGISTRY

        base = "https://json-schema.org/draft/2020-12/meta/"
        vocabularies = (
            "core",
            "applicator",
            "validation",
            "meta-data",
            "format-annotation",
            "content",
            "unevaluated",
        )
        keywords: set[str] = set()
        for vocabulary in vocabularies:
            contents = REGISTRY.get_or_retrieve(base + vocabulary).value.contents
            keywords.update(contents.get("properties") or {})
        return keywords

    def _missing(self, render: Callable[[dict[str, object]], str]) -> set[str]:
        """Keywords that leave no trace in what ``render`` returns for a schema."""
        missing = set()
        for keyword in (self._spec_keywords() | self.OPENAPI) - stubs._OMITTED:
            schema, expected = self.SAMPLES.get(
                keyword, ({"type": "string", keyword: "marker"}, f"{keyword}=marker")
            )
            if expected not in render(schema):
                missing.add(keyword)
        return missing

    def test_parameters(self) -> None:
        assert self._missing(lambda schema: _render({"x": schema})) == set()

    def test_responses(self) -> None:
        def render(schema: dict[str, object]) -> str:
            return _render({}, response={"type": "object", "properties": {"x": schema}})

        assert self._missing(render) == set()

    def test_top_level_response(self) -> None:
        assert self._missing(lambda schema: _render({}, response=schema)) == set()

    def test_document_keywords_are_omitted(self) -> None:
        source = _render({"x": {"type": "string", "$comment": "internal note", "$anchor": "thing"}})
        assert "internal note" not in source
        assert "thing" not in source

    def test_an_unrenderable_schema_still_produces_a_callable_stub(self) -> None:
        source = _render({"x": {"not": {"type": "string"}}})
        assert "x: Any | None = _MISSING" in source
        assert 'not={"type": "string"}' in source
