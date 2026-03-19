from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple


def _is_number(value: Any) -> bool:
    try:
        float(value)
        return True
    except (TypeError, ValueError):
        return False


def _parse_commands(plan: Dict[str, Any]) -> List[Dict[str, Any]]:
    commands = plan.get("commands")
    if isinstance(commands, list):
        return [cmd for cmd in commands if isinstance(cmd, dict)]
    return []


def _extract_targets(grounded_subtask: Dict[str, Any]) -> List[Tuple[float, float]]:
    targets: List[Tuple[float, float]] = []
    for target in grounded_subtask.get("targets", []):
        lat = target.get("lat")
        lon = target.get("lon")
        if _is_number(lat) and _is_number(lon):
            targets.append((float(lat), float(lon)))
    return targets


def _distance(a: Tuple[float, float], b: Tuple[float, float]) -> float:
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2)


def _segment_intersects_rect(a: Tuple[float, float], b: Tuple[float, float], rect: Tuple[float, float, float, float]) -> bool:
    x1, y1, x2, y2 = rect
    ax, ay = a
    bx, by = b
    dx = bx - ax
    dy = by - ay

    p = [-dx, dx, -dy, dy]
    q = [ax - x1, x2 - ax, ay - y1, y2 - ay]

    u1, u2 = 0.0, 1.0
    for pi, qi in zip(p, q):
        if pi == 0:
            if qi < 0:
                return False
        else:
            t = qi / pi
            if pi < 0:
                u1 = max(u1, t)
            else:
                u2 = min(u2, t)
    return u1 <= u2


def _polygon_to_rect(polygon: List[List[float]]) -> Optional[Tuple[float, float, float, float]]:
    if not polygon:
        return None
    xs = [pt[0] for pt in polygon if len(pt) >= 2]
    ys = [pt[1] for pt in polygon if len(pt) >= 2]
    if not xs or not ys:
        return None
    return min(xs), min(ys), max(xs), max(ys)


def validate_plan(
    plan: Dict[str, Any],
    grounded_subtask: Dict[str, Any],
    constraints: Dict[str, Any],
) -> Dict[str, Any]:
    violations: List[Dict[str, Any]] = []
    violation_breakdown = {
        "format": 0,
        "altitude": 0,
        "geofence": 0,
        "missing_target": 0,
        "precision": 0,
    }

    commands = _parse_commands(plan)
    if not commands:
        violations.append({"type": "FORMAT", "detail": "no commands"})
        violation_breakdown["format"] += 1

    targets = _extract_targets(grounded_subtask)
    target_set = {(round(t[0], 6), round(t[1], 6)) for t in targets}

    guided_points: List[Tuple[float, float]] = []
    for cmd in commands:
        if cmd.get("cmd") == "GOTO":
            lat = cmd.get("lat")
            lon = cmd.get("lon")
            alt = cmd.get("alt_m")
            if not (_is_number(lat) and _is_number(lon) and _is_number(alt)):
                violations.append({"type": "FORMAT", "detail": "invalid GOTO fields"})
                violation_breakdown["format"] += 1
                continue
            guided_points.append((float(lat), float(lon)))

    if targets and guided_points:
        covered = 0
        for target in targets:
            if any(_distance(target, point) < 1e-6 for point in guided_points):
                covered += 1
        if covered < len(targets):
            violations.append({"type": "MISSING_TARGET", "detail": f"covered {covered}/{len(targets)}"})
            violation_breakdown["missing_target"] += 1

    altitude_range = constraints.get("altitude_m") if constraints else None
    if altitude_range:
        min_alt = altitude_range.get("min")
        max_alt = altitude_range.get("max")
        for cmd in commands:
            if cmd.get("cmd") != "GOTO":
                continue
            alt = cmd.get("alt_m")
            if _is_number(min_alt) and alt is not None and float(alt) < float(min_alt):
                violations.append({"type": "ALTITUDE_OUT_OF_RANGE", "detail": alt})
                violation_breakdown["altitude"] += 1
                break
            if _is_number(max_alt) and alt is not None and float(alt) > float(max_alt):
                violations.append({"type": "ALTITUDE_OUT_OF_RANGE", "detail": alt})
                violation_breakdown["altitude"] += 1
                break

    avoid_zones = constraints.get("avoid_zones", []) if constraints else []
    rects = []
    for zone in avoid_zones:
        rect = _polygon_to_rect(zone.get("polygon", []))
        if rect:
            rects.append((zone.get("zone_id", "NFZ"), rect))

    for idx in range(len(guided_points) - 1):
        a = guided_points[idx]
        b = guided_points[idx + 1]
        for zone_id, rect in rects:
            if _segment_intersects_rect(a, b, rect):
                violations.append({"type": "NO_FLY_ZONE", "detail": zone_id})
                violation_breakdown["geofence"] += 1
                break

    has_decimal_target = any(
        abs(target[0] - round(target[0])) > 1e-6 or abs(target[1] - round(target[1])) > 1e-6
        for target in targets
    )
    if has_decimal_target:
        precision_violations = 0
        for point in guided_points:
            if abs(point[0] - round(point[0])) < 1e-6 and abs(point[1] - round(point[1])) < 1e-6:
                precision_violations += 1
        if precision_violations:
            violations.append({"type": "PRECISION", "detail": precision_violations})
            violation_breakdown["precision"] += 1

    path_length = 0.0
    for idx in range(len(guided_points) - 1):
        path_length += _distance(guided_points[idx], guided_points[idx + 1])

    score = -path_length - 100 * len(violations)

    return {
        "ok": len(violations) == 0,
        "violations": violations,
        "violation_breakdown": violation_breakdown,
        "scores": {"path_length": path_length},
        "score": score,
    }
