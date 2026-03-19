from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Tuple

from schemas.inv import (
    INVENTORY_VOCAB_COLORS,
    INVENTORY_VOCAB_SHAPES,
    INVENTORY_VOCAB_TYPES,
)
from utils.coordinate_converter import CoordinateConverter


def _normalize_token(value: Any) -> Optional[str]:
    if not isinstance(value, str):
        return None
    normalized = value.strip().lower()
    if not normalized:
        return None
    normalized = normalized.replace("-", "_").replace(" ", "_")
    normalized = re.sub(r"_+", "_", normalized)
    return normalized


def _normalize_type(value: Any) -> str:
    normalized = _normalize_token(value)
    if not normalized:
        return "other"
    if normalized in INVENTORY_VOCAB_TYPES:
        return normalized
    if normalized.endswith("es") and normalized[:-2] in INVENTORY_VOCAB_TYPES:
        return normalized[:-2]
    if normalized.endswith("s") and normalized[:-1] in INVENTORY_VOCAB_TYPES:
        return normalized[:-1]
    aliases = {
        "parkinglot": "parking_lot",
        "parkinglots": "parking_lot",
        "sportsfield": "sports_field",
        "sportsfields": "sports_field",
        "industrialarea": "industrial_area",
        "industrial": "industrial_area",
        "residential": "residential_block",
        "residentialarea": "residential_block",
        "residentialblock": "residential_block",
    }
    if normalized in aliases:
        return aliases[normalized]
    return "other"


def _normalize_query_attr(value: Any, vocab: set[str]) -> Optional[str]:
    normalized = _normalize_token(value)
    if normalized and normalized in vocab and normalized != "unknown":
        return normalized
    return None


def _get_center(obj: Dict[str, Any]) -> Optional[Tuple[float, float]]:
    if "center_xy" in obj and isinstance(obj["center_xy"], list) and len(obj["center_xy"]) >= 2:
        return float(obj["center_xy"][0]), float(obj["center_xy"][1])
    if "center_px" in obj and isinstance(obj["center_px"], list) and len(obj["center_px"]) >= 2:
        return float(obj["center_px"][0]), float(obj["center_px"][1])
    if "coordinates" in obj and isinstance(obj["coordinates"], list) and len(obj["coordinates"]) >= 2:
        return float(obj["coordinates"][0]), float(obj["coordinates"][1])
    return None


def filter_candidates(inv: Dict[str, Any], query: Dict[str, Any]) -> List[Dict[str, Any]]:
    objects = inv.get("objects", [])
    if not objects:
        return []
    qtype = _normalize_type(query.get("type") or query.get("category"))
    attributes = query.get("attributes") or {}
    color = _normalize_query_attr(attributes.get("color"), INVENTORY_VOCAB_COLORS)
    shape = _normalize_query_attr(attributes.get("shape"), INVENTORY_VOCAB_SHAPES)

    filtered: List[Dict[str, Any]] = []
    for obj in objects:
        obj_type = _normalize_type(obj.get("type") or obj.get("category"))
        if qtype and qtype != "other" and obj_type != qtype:
            continue
        obj_attr = obj.get("attributes") or {}
        obj_color = _normalize_query_attr(obj_attr.get("color"), INVENTORY_VOCAB_COLORS)
        if color and obj_color != color:
            continue
        obj_shape = _normalize_query_attr(obj_attr.get("shape"), INVENTORY_VOCAB_SHAPES)
        if shape and obj_shape != shape:
            continue
        filtered.append(obj)

    if not filtered and (color or shape):
        relaxed: List[Dict[str, Any]] = []
        for obj in objects:
            obj_type = _normalize_type(obj.get("type") or obj.get("category"))
            if qtype and qtype != "other" and obj_type != qtype:
                continue
            relaxed.append(obj)
        if relaxed:
            inv.setdefault("notes", []).append(
                {"type": "attribute_relaxed", "query": query}
            )
            return relaxed

    return filtered


def apply_quantifier(candidates: List[Dict[str, Any]], quantifier: str, k: Optional[int]) -> List[Dict[str, Any]]:
    if not candidates:
        return []
    quantifier = (quantifier or "single").lower()
    if quantifier in {"all", "each"}:
        return candidates
    if quantifier in {"exact_k", "exactly_k", "exactly_n"} and k:
        return candidates[: int(k)]
    if quantifier in {"top_k", "topk"} and k:
        return candidates[: int(k)]
    return candidates[:1]


def apply_selection(candidates: List[Dict[str, Any]], selection: Optional[str]) -> List[Dict[str, Any]]:
    if not candidates:
        return []
    selection = (selection or "").lower()
    if selection == "largest":
        return sorted(candidates, key=lambda o: float(o.get("area_px2", 0.0)), reverse=True)[:1]
    if selection == "smallest":
        return sorted(candidates, key=lambda o: float(o.get("area_px2", 0.0)))[:1]
    if selection == "highest_confidence":
        return sorted(candidates, key=lambda o: float(o.get("confidence", 0.0)), reverse=True)[:1]
    return candidates


def apply_spatial_constraints(
    candidates: List[Dict[str, Any]],
    constraints: List[Dict[str, Any]],
    inv: Dict[str, Any],
) -> List[Dict[str, Any]]:
    if not candidates or not constraints:
        return candidates

    filtered = candidates[:]
    for constraint in constraints:
        relation = (constraint.get("relation") or constraint.get("type") or "").upper()
        if relation == "BETWEEN":
            anchor_a = constraint.get("anchor_a", {})
            anchor_b = constraint.get("anchor_b", {})
            anchors = resolve_anchor_query(anchor_a, inv) + resolve_anchor_query(anchor_b, inv)
            if len(anchors) >= 2:
                a = anchors[0]
                b = anchors[1]
                filtered = sorted(
                    filtered,
                    key=lambda obj: _distance_sum(_get_center(obj), a, b),
                )[:1]
        if relation in {"NORTH_OF", "SOUTH_OF", "EAST_OF", "WEST_OF"}:
            anchor = resolve_anchor_query(constraint.get("anchor", {}), inv)
            if anchor:
                ax, ay = anchor[0]
                filtered = [
                    obj
                    for obj in filtered
                    if _direction_match(_get_center(obj), (ax, ay), relation)
                ]
    return filtered


def resolve_anchor_query(anchor_query: Dict[str, Any], inv: Dict[str, Any]) -> List[Tuple[float, float]]:
    if not anchor_query:
        return []
    if "qid_ref" in anchor_query:
        qid = anchor_query.get("qid_ref")
        queries = inv.get("detection_queries", [])
        query = next((q for q in queries if q.get("qid") == qid), None)
    else:
        query = anchor_query.get("query") or anchor_query
    if not query:
        return []
    candidates = filter_candidates(inv, query)
    centers = []
    for obj in candidates:
        center = _get_center(obj)
        if center:
            centers.append(center)
    return centers


def _distance_sum(
    center: Optional[Tuple[float, float]],
    anchor_a: Tuple[float, float],
    anchor_b: Tuple[float, float],
) -> float:
    if center is None:
        return float("inf")
    return _euclid(center, anchor_a) + _euclid(center, anchor_b)


def _direction_match(
    center: Optional[Tuple[float, float]],
    anchor: Tuple[float, float],
    relation: str,
) -> bool:
    if center is None:
        return False
    x, y = center
    ax, ay = anchor
    if relation == "NORTH_OF":
        return y < ay
    if relation == "SOUTH_OF":
        return y > ay
    if relation == "EAST_OF":
        return x > ax
    if relation == "WEST_OF":
        return x < ax
    return True


def _euclid(a: Tuple[float, float], b: Tuple[float, float]) -> float:
    return ((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2) ** 0.5


def ground_mission_ir(
    mission_ir: Dict[str, Any],
    inv: Dict[str, Any],
    converter: Optional[CoordinateConverter] = None,
    image_path: Optional[str] = None,
) -> Dict[str, Any]:
    grounded_subtasks: List[Dict[str, Any]] = []
    detection_queries = {q.get("qid"): q for q in mission_ir.get("detection_queries", [])}
    inv["detection_queries"] = list(detection_queries.values())

    for subtask in mission_ir.get("subtasks", []):
        target_query = subtask.get("target_query", {})
        qid_ref = target_query.get("qid_ref")
        query = detection_queries.get(qid_ref, target_query.get("query", {}))

        candidates = filter_candidates(inv, query or {})
        candidates = apply_selection(candidates, target_query.get("selection"))
        candidates = apply_spatial_constraints(candidates, subtask.get("spatial_constraints", []), inv)
        candidates = apply_quantifier(candidates, target_query.get("quantifier", "single"), target_query.get("k"))

        targets: List[Dict[str, Any]] = []
        for obj in candidates:
            center = _get_center(obj)
            if center is None:
                continue
            lat_lon = center
            if converter and image_path:
                converted = converter.convert_pixel_coordinates_to_latlon(
                    [{"coordinates": [center[0], center[1]]}],
                    image_path,
                )
                if converted and "coordinates" in converted[0]:
                    lat_lon = tuple(converted[0]["coordinates"])
            targets.append(
                {
                    "lat": float(lat_lon[0]),
                    "lon": float(lat_lon[1]),
                    "obj_id": obj.get("id"),
                }
            )

        grounded_subtasks.append(
            {
                "sid": subtask.get("sid"),
                "targets": targets,
                "motion": subtask.get("motion", {}),
                "meta": {
                    "qid_ref": qid_ref,
                    "selection": target_query.get("selection"),
                    "quantifier": target_query.get("quantifier"),
                },
            }
        )

    return {"schema_version": "grounded_subtask", "subtasks": grounded_subtasks}
