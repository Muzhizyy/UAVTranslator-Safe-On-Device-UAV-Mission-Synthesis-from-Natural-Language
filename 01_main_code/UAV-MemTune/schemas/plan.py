from __future__ import annotations

from typing import Any, Dict, List, Tuple


def _is_number(value: Any) -> bool:
    try:
        float(value)
        return True
    except (TypeError, ValueError):
        return False


def validate_plan(plan: Dict[str, Any]) -> Tuple[bool, List[str]]:
    errors: List[str] = []
    if not isinstance(plan, dict):
        return False, ["plan must be a dict"]

    if plan.get("schema_version") != "plan":
        errors.append("schema_version must be plan")

    commands = plan.get("commands")
    if not isinstance(commands, list):
        errors.append("commands must be a list")
        return len(errors) == 0, errors

    for index, command in enumerate(commands):
        if not isinstance(command, dict):
            errors.append(f"commands[{index}] must be a dict")
            continue
        cmd = command.get("cmd")
        if cmd not in {"GOTO", "WAIT"}:
            errors.append(f"commands[{index}].cmd must be GOTO or WAIT")
            continue
        if cmd == "GOTO":
            for field_name in ["lat", "lon", "alt_m"]:
                if not _is_number(command.get(field_name)):
                    errors.append(f"commands[{index}].{field_name} must be numeric")
        if cmd == "WAIT":
            if not _is_number(command.get("seconds")):
                errors.append(f"commands[{index}].seconds must be numeric")

    return len(errors) == 0, errors
