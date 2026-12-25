"""Schema validation against contracts/*.schema.json."""

from __future__ import annotations

import json
import math
from functools import cache
from pathlib import Path
from typing import Any

import jsonschema

CONTRACTS = Path(__file__).resolve().parents[1] / "contracts"


class SchemaError(ValueError):
    pass


@cache
def load_schema(name: str) -> dict[str, Any]:
    path = CONTRACTS / f"{name}.schema.json"
    with path.open(encoding="utf-8") as f:
        schema: dict[str, Any] = json.load(f)
    jsonschema.Draft202012Validator.check_schema(schema)
    return schema


def _non_finite(x: Any, where: str = "") -> list[str]:
    """Paths of NaN and infinite numbers, which JSON has no word for and JSON Schema lets through."""
    if isinstance(x, float) and not math.isfinite(x):
        return [f"{where or '<root>'} must be finite"]
    if isinstance(x, dict):
        return [p for k, v in x.items() for p in _non_finite(v, f"{where}/{k}".lstrip("/"))]
    if isinstance(x, (list, tuple)):
        return [p for i, v in enumerate(x) for p in _non_finite(v, f"{where}/{i}".lstrip("/"))]
    return []


def validate(instance: Any, name: str) -> None:
    validator = jsonschema.Draft202012Validator(load_schema(name))
    errors = sorted(validator.iter_errors(instance), key=lambda e: list(e.absolute_path))
    msgs = [f"{'/'.join(map(str, e.absolute_path)) or '<root>'}: {e.message}" for e in errors]
    msgs += _non_finite(instance)
    if msgs:
        raise SchemaError(f"{name}: " + "; ".join(msgs[:10]))


def validate_def(instance: Any, name: str, definition: str) -> None:
    """Validate against one `$defs` entry of a schema (e.g. a single run record)."""
    schema = load_schema(name)
    sub = {"$schema": schema["$schema"], "$ref": f"#/$defs/{definition}", "$defs": schema["$defs"]}
    validator = jsonschema.Draft202012Validator(sub)
    msgs = _non_finite(instance) + [e.message for e in validator.iter_errors(instance)]
    if msgs:
        raise SchemaError(f"{name}#{definition}: " + "; ".join(msgs[:10]))
