"""
Project Ultron NOCA-AEGIS v37.0 - Conservative Schema-Aware Tool Argument Repair
Adapted from NVIDIA NOCA (`argument_repair.py`):
  - Decodes JSON-encoded containers sent as strings when the tool schema expects `list` or `dict`.
  - Rejects duplicate JSON object keys and non-finite floats (`NaN`, `Infinity`).
  - Never touches free-form `str` payloads such as `write_file.content` or `run_python.code`.
"""

from __future__ import annotations

import json
import math
from typing import Any, Dict, List, Optional, Tuple


# Lightweight expected container schema per OS tool field (`list` or `dict`).
# Fields omitted or typed `str` are left completely untouched.
TOOL_CONTAINER_SCHEMAS: Dict[str, Dict[str, str]] = {
    "hotkey_or_type": {"keys": "list"},
    "gui_agent": {"steps_hint": "list"},
    "screenshot_clipboard": {"region": "list"},
    "office_com": {"data": "dict", "rows": "list", "slides": "list"},
    "delegate_to_opencode": {"files": "list"},
    "user_workflow": {"steps": "str"},
    "browser": {"args": "dict"},
}


def _unique_object(pairs: List[Tuple[str, Any]]) -> Dict[str, Any]:
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("Duplicate JSON key in tool arguments")
    return obj


def _finite_number(token: str) -> float:
    num = float(token)
    if not math.isfinite(num):
        raise ValueError(f"Non-finite numeric value: {token!r}")
    return num


def _parse_strict_json(text: str) -> Any:
    return json.loads(
        text,
        object_pairs_hook=_unique_object,
        parse_float=_finite_number,
        parse_constant=lambda c: (_ for _ in ()).throw(ValueError(f"Invalid JSON constant {c!r}")),
    )


def _validate_finite_tree(value: Any, depth: int = 0) -> None:
    if depth > 24:
        raise ValueError("Tool argument nesting exceeds max depth")
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError("Non-finite float argument")
    if isinstance(value, list):
        for item in value:
            _validate_finite_tree(item, depth + 1)
    elif isinstance(value, dict):
        for item in value.values():
            _validate_finite_tree(item, depth + 1)


def repair_tool_arguments(
    tool_name: str,
    raw_args: Any,
    *,
    extra_schemas: Optional[Dict[str, Dict[str, str]]] = None,
) -> Tuple[Dict[str, Any], List[str], Optional[str]]:
    """
    Validates and repairs LLM-produced tool arguments safely.

    Returns `(args_dict, repaired_paths, error_code)`:
    - If `raw_args` is a JSON object string (e.g. `'{"path": "a.py"}'`), unwraps it and records `"$"`.
    - For fields declared as `"list"` or `"dict"` in `TOOL_CONTAINER_SCHEMAS`, unwraps stringified
      JSON arrays/objects cleanly.
    - Returns `( {}, [], "INVALID_ARGUMENTS" )` if non-finite floats or malformed top-level values appear.
    """
    repaired: List[str] = []
    if raw_args is None:
        return {}, repaired, None

    root: Any = raw_args
    if isinstance(raw_args, str):
        stripped = raw_args.strip()
        if not stripped:
            return {}, repaired, None
        try:
            root = _parse_strict_json(stripped)
            if not isinstance(root, dict):
                return {}, [], "INVALID_ARGUMENTS"
            repaired.append("$")
        except (ValueError, RecursionError):
            return {}, [], "INVALID_ARGUMENTS"

    if not isinstance(root, dict):
        return {}, [], "INVALID_ARGUMENTS"

    try:
        _validate_finite_tree(root)
    except ValueError:
        return {}, [], "INVALID_ARGUMENTS"

    norm_tool = (tool_name or "").strip().lower()
    schema = dict(TOOL_CONTAINER_SCHEMAS.get(norm_tool, {}))
    if extra_schemas and norm_tool in extra_schemas:
        schema.update(extra_schemas[norm_tool])

    out: Dict[str, Any] = dict(root)
    for field_name, val in list(out.items()):
        expected = schema.get(field_name)
        if expected not in ("list", "dict"):
            continue
        if isinstance(val, str):
            lead = val.lstrip()[:1]
            if (expected == "list" and lead == "[") or (expected == "dict" and lead == "{"):
                try:
                    parsed = _parse_strict_json(val)
                except (ValueError, RecursionError):
                    continue
                if (expected == "list" and isinstance(parsed, list)) or (
                    expected == "dict" and isinstance(parsed, dict)
                ):
                    out[field_name] = parsed
                    repaired.append(f"$.{field_name}")

    return out, repaired, None
