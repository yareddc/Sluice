"""A small JSON Schema checker for structured-output drift.

It covers what ``response_format: json_schema`` schemas use in practice
(type, properties, required, additionalProperties, items, enum, const,
anyOf/oneOf, $ref to local $defs) and ignores keywords it does not know, so
it can only under-report failures, never invent them. Sluice stays free of a
jsonschema dependency.
"""
from __future__ import annotations

from typing import Any

_TYPES = {
    "object": lambda v: isinstance(v, dict),
    "array": lambda v: isinstance(v, list),
    "string": lambda v: isinstance(v, str),
    "integer": lambda v: isinstance(v, int) and not isinstance(v, bool)
    or isinstance(v, float) and v.is_integer(),
    "number": lambda v: isinstance(v, (int, float)) and not isinstance(v, bool),
    "boolean": lambda v: isinstance(v, bool),
    "null": lambda v: v is None,
}


def validate(value: Any, schema: Any, root: Any = None, depth: int = 0) -> bool:
    if not isinstance(schema, dict) or depth > 64:
        return True
    root = schema if root is None else root
    ref = schema.get("$ref")
    if isinstance(ref, str) and ref.startswith("#/"):
        target: Any = root
        for part in ref[2:].split("/"):
            target = target.get(part) if isinstance(target, dict) else None
        return validate(value, target, root, depth + 1)

    t = schema.get("type")
    if t is not None:
        types = t if isinstance(t, list) else [t]
        if not any(_TYPES.get(x, lambda v: True)(value) for x in types):
            return False
    if "enum" in schema and value not in schema["enum"]:
        return False
    if "const" in schema and value != schema["const"]:
        return False
    for key in ("anyOf", "oneOf"):
        if isinstance(schema.get(key), list) and not any(
                validate(value, s, root, depth + 1) for s in schema[key]):
            return False
    if isinstance(schema.get("allOf"), list) and not all(
            validate(value, s, root, depth + 1) for s in schema["allOf"]):
        return False

    if isinstance(value, dict):
        props = schema.get("properties") or {}
        for name in schema.get("required") or []:
            if name not in value:
                return False
        extra = schema.get("additionalProperties", True)
        for k, v in value.items():
            if k in props:
                if not validate(v, props[k], root, depth + 1):
                    return False
            elif extra is False:
                return False
            elif isinstance(extra, dict) and not validate(v, extra, root, depth + 1):
                return False
    if isinstance(value, list) and isinstance(schema.get("items"), dict):
        return all(validate(v, schema["items"], root, depth + 1) for v in value)
    return True
