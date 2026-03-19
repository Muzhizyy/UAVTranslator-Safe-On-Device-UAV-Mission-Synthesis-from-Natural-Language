from __future__ import annotations

import copy
import re
from typing import Any, Dict, List, Optional, Tuple


INVENTORY_VOCAB_TYPES = {
    "building",
    "parking_lot",
    "road",
    "intersection",
    "bridge",
    "sports_field",
    "water",
    "vegetation",
    "industrial_area",
    "residential_block",
    "other",
    "unknown",
}

INVENTORY_VOCAB_COLORS = {
    "red",
    "green",
    "blue",
    "gray",
    "white",
    "black",
    "brown",
    "yellow",
    "mixed",
    "unknown",
}

INVENTORY_VOCAB_SHAPES = {
    "rectangular",
    "circular",
    "linear",
    "irregular",
    "unknown",
}


def _normalize_token(value: Any) -> Optional[str]:
    if not isinstance(value, str):
        return None
    normalized = value.strip().lower()
    if not normalized:
        return None
    normalized = normalized.replace("-", "_").replace(" ", "_")
    normalized = re.sub(r"_+", "_", normalized)
    return normalized


def _as_float_list(values: Any, expected_len: int) -> Optional[List[float]]:
    if not isinstance(values, (list, tuple)) or len(values) < expected_len:
        return None
    try:
        return [float(value) for value in values[:expected_len]]
    except (TypeError, ValueError):
        return None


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


def _normalize_color(value: Any) -> str:
    normalized = _normalize_token(value)
    if normalized and normalized in INVENTORY_VOCAB_COLORS:
        return normalized
    return "unknown"


def _normalize_shape(value: Any) -> str:
    normalized = _normalize_token(value)
    if not normalized:
        return "unknown"
    aliases = {
        "rectangle": "rectangular",
        "rect": "rectangular",
        "square": "rectangular",
        "circle": "circular",
        "round": "circular",
        "line": "linear",
    }
    if normalized in aliases:
        return aliases[normalized]
    if normalized in INVENTORY_VOCAB_SHAPES:
        return normalized
    return "unknown"


def validate_inv(data: Dict[str, Any]) -> Tuple[bool, List[str]]:
    errors: List[str] = []
    if not isinstance(data, dict):
        return False, ["inv must be a dict"]

    if data.get("schema_version") != "inv":
        errors.append("schema_version must be inv")

    image = data.get("image")
    if not isinstance(image, dict):
        errors.append("image must be a dict")
    else:
        for field_name in ["width", "height", "coord_system", "origin", "x_axis", "y_axis"]:
            if field_name not in image:
                errors.append(f"image.{field_name} is required")

    objects = data.get("objects")
    if not isinstance(objects, list):
        errors.append("objects must be a list")
        return len(errors) == 0, errors

    for index, item in enumerate(objects):
        if not isinstance(item, dict):
            errors.append(f"objects[{index}] must be a dict")
            continue

        if "id" not in item:
            errors.append(f"objects[{index}].id is required")
        if "type" not in item:
            errors.append(f"objects[{index}].type is required")
        else:
            if item["type"] not in INVENTORY_VOCAB_TYPES:
                errors.append(f"objects[{index}].type not in vocab")

        bbox_xyxy = item.get("bbox_xyxy")
        if _as_float_list(bbox_xyxy, 4) is None:
            errors.append(f"objects[{index}].bbox_xyxy must be length-4 numeric list")

        center_xy = item.get("center_xy")
        if _as_float_list(center_xy, 2) is None:
            errors.append(f"objects[{index}].center_xy must be length-2 numeric list")

        attributes = item.get("attributes")
        if not isinstance(attributes, dict):
            errors.append(f"objects[{index}].attributes must be a dict")
        else:
            color = attributes.get("color")
            shape = attributes.get("shape")
            if color not in INVENTORY_VOCAB_COLORS:
                errors.append(f"objects[{index}].attributes.color not in vocab")
            if shape not in INVENTORY_VOCAB_SHAPES:
                errors.append(f"objects[{index}].attributes.shape not in vocab")

    return len(errors) == 0, errors


def normalize_inv(
    data: Dict[str, Any],
    max_total_objects: Optional[int] = None,
    max_per_type: Optional[int] = None,
) -> Dict[str, Any]:
    normalized = copy.deepcopy(data) if isinstance(data, dict) else {}
    normalized.setdefault("schema_version", "inv")

    image = normalized.get("image") or {}
    image.setdefault("width", 0)
    image.setdefault("height", 0)
    image.setdefault("coord_system", "pixel")
    image.setdefault("origin", "top_left")
    image.setdefault("x_axis", "right")
    image.setdefault("y_axis", "down")
    normalized["image"] = image

    notes = normalized.get("notes")
    if notes is None:
        notes = []
    normalized["notes"] = notes

    objects = normalized.get("objects") or []
    normalized_objects: List[Dict[str, Any]] = []
    next_id = 1

    for entry in objects:
        if not isinstance(entry, dict):
            continue

        object_type = entry.get("type") or entry.get("category")
        object_type = _normalize_type(object_type)

        object_id = entry.get("id")
        if object_id is None:
            object_id = next_id
        next_id += 1

        bbox_xyxy = _as_float_list(entry.get("bbox_xyxy") or entry.get("bbox_px"), 4)
        center_xy = _as_float_list(entry.get("center_xy") or entry.get("center_px") or entry.get("coordinates"), 2)
        if center_xy is None and bbox_xyxy is not None:
            center_xy = [
                (bbox_xyxy[0] + bbox_xyxy[2]) / 2.0,
                (bbox_xyxy[1] + bbox_xyxy[3]) / 2.0,
            ]

        area_px2 = entry.get("area_px2")
        if area_px2 is None and bbox_xyxy is not None:
            area_px2 = max(0.0, bbox_xyxy[2] - bbox_xyxy[0]) * max(0.0, bbox_xyxy[3] - bbox_xyxy[1])

        attributes = entry.get("attributes") or {}
        color = _normalize_color(attributes.get("color") or entry.get("dominant_color"))
        roof_color = _normalize_color(attributes.get("roof_color") or attributes.get("color") or entry.get("dominant_color"))
        shape = _normalize_shape(attributes.get("shape") or entry.get("shape"))
        material = attributes.get("material")

        geometry = entry.get("geometry") or {}
        geometry = {
            "polygon_xy": geometry.get("polygon_xy"),
            "polyline_xy": geometry.get("polyline_xy"),
        }

        caption = entry.get("caption") or entry.get("name") or entry.get("description") or ""
        confidence = entry.get("confidence")
        try:
            confidence_value = float(confidence) if confidence is not None else 0.0
        except (TypeError, ValueError):
            confidence_value = 0.0

        normalized_objects.append(
            {
                "id": object_id,
                "type": object_type,
                "subtype": entry.get("subtype"),
                "bbox_xyxy": bbox_xyxy,
                "center_xy": center_xy,
                "area_px2": area_px2,
                "confidence": confidence_value,
                "attributes": {
                    "color": color,
                    "roof_color": roof_color,
                    "shape": shape,
                    "material": material,
                },
                "caption": caption,
                "geometry": geometry,
                "notes": entry.get("notes"),
            }
        )

    if max_total_objects is not None or max_per_type is not None:
        sorted_objects = sorted(
            normalized_objects,
            key=lambda item: float(item.get("confidence", 0.0)),
            reverse=True,
        )
        limited_objects: List[Dict[str, Any]] = []
        type_counts: Dict[str, int] = {}

        for item in sorted_objects:
            if max_total_objects is not None and len(limited_objects) >= max_total_objects:
                break
            item_type = item.get("type", "other")
            current_count = type_counts.get(item_type, 0)
            if max_per_type is not None and current_count >= max_per_type:
                continue
            type_counts[item_type] = current_count + 1
            limited_objects.append(item)

        normalized_objects = limited_objects

    normalized["objects"] = normalized_objects
    return normalized
