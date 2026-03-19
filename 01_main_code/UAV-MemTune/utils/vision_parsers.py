from __future__ import annotations

import json
from typing import Any, Dict, Optional

from schemas.inv import normalize_inv
from utils.llm_json import safe_json_loads


def extract_json(text: str) -> Optional[Any]:
    if not text or not isinstance(text, str):
        return None
    cleaned = text.strip()
    cleaned = cleaned.replace("```json", "").replace("```", "").strip()
    parsed = safe_json_loads(cleaned)
    return parsed


def parse_inv_from_text(text: str) -> Dict[str, Any]:
    parsed = extract_json(text)
    if isinstance(parsed, list):
        parsed = {"objects": parsed}
    if not isinstance(parsed, dict):
        parsed = {}
    if "objects" not in parsed and isinstance(parsed.get("detected_objects"), list):
        parsed["objects"] = parsed["detected_objects"]
    if "objects" not in parsed and isinstance(parsed.get("detections"), list):
        parsed["objects"] = parsed["detections"]
    if "schema_version" not in parsed:
        parsed["schema_version"] = "inv"
    if "objects" not in parsed:
        parsed["objects"] = []
    return normalize_inv(parsed)
