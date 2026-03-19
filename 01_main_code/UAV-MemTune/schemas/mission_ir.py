from __future__ import annotations

import copy
from typing import Any, Dict, List, Optional, Tuple


def _contains_forbidden_keys(value: Any, forbidden_keys: List[str]) -> bool:
    if isinstance(value, dict):
        for key, item in value.items():
            if key in forbidden_keys:
                return True
            if _contains_forbidden_keys(item, forbidden_keys):
                return True
    elif isinstance(value, list):
        for item in value:
            if _contains_forbidden_keys(item, forbidden_keys):
                return True
    return False


def _normalize_quantifier(value: Any) -> str:
    if not isinstance(value, str):
        return "single"
    lowered = value.lower()
    if lowered in {"single", "one", "a", "any"}:
        return "single"
    if lowered in {"all", "each", "every"}:
        return "all"
    if lowered in {"exact_k", "exactly_k", "exactly_n", "exactly"}:
        return "exact_k"
    if lowered in {"top_k", "topk", "top"}:
        return "top_k"
    return lowered


def validate_mission_ir(ir: Dict[str, Any]) -> Tuple[bool, List[str]]:
    errors: List[str] = []
    if not isinstance(ir, dict):
        return False, ["mission_ir must be a dict"]

    required_fields = [
        "schema_version",
        "mission_params",
        "global_constraints",
        "detection_queries",
        "subtasks",
    ]
    for field_name in required_fields:
        if field_name not in ir:
            errors.append(f"{field_name} is required")

    if ir.get("schema_version") != "mission_ir":
        errors.append("schema_version must be mission_ir")

    detection_queries = ir.get("detection_queries")
    if not isinstance(detection_queries, list):
        errors.append("detection_queries must be a list")
    else:
        qids = []
        for index, query in enumerate(detection_queries):
            if not isinstance(query, dict):
                errors.append(f"detection_queries[{index}] must be a dict")
                continue
            qid = query.get("qid")
            if not qid:
                errors.append(f"detection_queries[{index}].qid is required")
            else:
                qids.append(qid)
        if len(qids) != len(set(qids)):
            errors.append("detection_queries.qid must be unique")

    if _contains_forbidden_keys(ir, ["object_id", "object_index"]):
        errors.append("object_id/object_index are not allowed in mission_ir")

    return len(errors) == 0, errors


def normalize_mission_ir(ir: Dict[str, Any]) -> Dict[str, Any]:
    normalized = copy.deepcopy(ir) if isinstance(ir, dict) else {}
    normalized.setdefault("schema_version", "mission_ir")

    mission_params = normalized.get("mission_params") or {}
    mission_params.setdefault("default_alt_m", 100)
    mission_params.setdefault("default_speed_mps", 5)
    mission_params.setdefault("default_hover_s", 5)
    mission_params.setdefault("altitude_source", None)
    mission_params.setdefault("speed_source", None)
    normalized["mission_params"] = mission_params

    global_constraints = normalized.get("global_constraints") or {}
    global_constraints.setdefault("keep_out_regions", [])
    global_constraints.setdefault("max_targets_per_subtask", 20)
    normalized["global_constraints"] = global_constraints

    detection_queries = normalized.get("detection_queries") or []
    normalized_queries: List[Dict[str, Any]] = []
    next_qid_index = 1
    for entry in detection_queries:
        if not isinstance(entry, dict):
            continue
        qid = entry.get("qid")
        if not qid:
            qid = f"q{next_qid_index}"
            next_qid_index += 1

        quantifier = _normalize_quantifier(entry.get("quantifier") or entry.get("quantity"))
        k_value = entry.get("k")
        if quantifier in {"single", "all"}:
            k_value = None

        normalized_queries.append(
            {
                "qid": qid,
                "type": entry.get("type") or "other",
                "attributes": entry.get("attributes") or {},
                "quantifier": quantifier,
                "k": k_value,
            }
        )

    normalized["detection_queries"] = normalized_queries

    subtasks = normalized.get("subtasks") or []
    normalized_subtasks: List[Dict[str, Any]] = []
    next_sid = 1
    for entry in subtasks:
        if not isinstance(entry, dict):
            continue
        sid = entry.get("sid")
        if sid is None:
            sid = next_sid
            next_sid += 1

        target_query = entry.get("target_query") or {}
        target_query.setdefault("qid_ref", None)
        target_query["quantifier"] = _normalize_quantifier(target_query.get("quantifier"))
        if target_query["quantifier"] in {"single", "all"}:
            target_query["k"] = None

        motion = entry.get("motion") or {}
        motion.setdefault("alt_m", None)
        motion.setdefault("speed_mps", None)
        motion.setdefault("hover_s", mission_params.get("default_hover_s", 5))

        normalized_subtasks.append(
            {
                "sid": sid,
                "action": entry.get("action") or "INSPECT",
                "target_query": target_query,
                "spatial_constraints": entry.get("spatial_constraints") or [],
                "motion": motion,
            }
        )

    normalized["subtasks"] = normalized_subtasks
    return normalized
