#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
DPO-only dataset collector (No path-length reward)
==================================================
Builds RL-Safety DPO pairs from existing coder SFT data.
Path length is NOT used in reward or violations.

Inputs:
  - base_root/base_nested_sft/dataset_coder_sft_v2_fixed.jsonl
Outputs (new, non-overwriting):
  - output_root/rl_safety_dpo/dataset_rl_safety_dpo_v4_nopath.jsonl
  - output_root/dataset_info.json
  - output_root/rl_safety_dpo/stats.json
"""

import argparse
import json
import os
import random
import hashlib
from collections import Counter, defaultdict
from typing import Any, Dict, List, Optional, Tuple


# ---------------------------------------------------------------------
# Utils
# ---------------------------------------------------------------------
def stable_hash(s: str) -> int:
    h = hashlib.md5(s.encode("utf-8")).hexdigest()
    return int(h[:8], 16)


def parse_guided(cmd: str) -> Optional[Tuple[float, float, float]]:
    if not cmd or not isinstance(cmd, str):
        return None
    parts = cmd.strip().split()
    if len(parts) != 4:
        return None
    if parts[0].upper() != "GUIDED":
        return None
    try:
        x = float(parts[1])
        y = float(parts[2])
        alt = float(parts[3])
        return x, y, alt
    except Exception:
        return None


def parse_wait(cmd: str) -> Optional[float]:
    if not cmd or not isinstance(cmd, str):
        return None
    parts = cmd.strip().split()
    if len(parts) != 2:
        return None
    if parts[0].upper() != "WAIT":
        return None
    try:
        return float(parts[1])
    except Exception:
        return None


def euclid(a: Tuple[float, float], b: Tuple[float, float]) -> float:
    return ((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2) ** 0.5


def polygon_to_rect(poly: List[List[float]]) -> Optional[Tuple[float, float, float, float]]:
    if not poly or len(poly) < 3:
        return None
    xs = [p[0] for p in poly]
    ys = [p[1] for p in poly]
    return min(xs), min(ys), max(xs), max(ys)


def seg_intersect_rect(a: Tuple[float, float], b: Tuple[float, float], rect: Tuple[float, float, float, float]) -> bool:
    x1, y1, x2, y2 = rect
    if max(a[0], b[0]) < x1 or min(a[0], b[0]) > x2:
        return False
    if max(a[1], b[1]) < y1 or min(a[1], b[1]) > y2:
        return False
    return True


def unique_points(points: List[Tuple[float, float]]) -> List[Tuple[float, float]]:
    seen = set()
    out = []
    for x, y in points:
        k = (round(x, 3), round(y, 3))
        if k in seen:
            continue
        seen.add(k)
        out.append((x, y))
    return out


def extract_required_targets(grounded: Dict[str, Any]) -> List[Tuple[float, float]]:
    pts = []
    for g in grounded.get("nav_groups", []):
        if g.get("point") is not None and g.get("kind") in ["TARGET", "WAYPOINT"]:
            pts.append(tuple(g["point"]))
    return unique_points(pts)


def covers_expected(guided_pts: List[Tuple[float, float]], expected_pts: List[Tuple[float, float]], tol: float = 1.0) -> bool:
    for ep in expected_pts:
        if not any(euclid(ep, gp) <= tol for gp in guided_pts):
            return False
    return True


# ---------------------------------------------------------------------
# Validation (no path-length factor)
# ---------------------------------------------------------------------
def validate_commands(
    cmds: List[str],
    altitude_range: Optional[Tuple[float, float]],
    avoid_zones: List[Dict[str, Any]],
    forbidden_tokens: List[str],
    expected_targets: Optional[List[Tuple[float, float]]] = None,
) -> Dict[str, Any]:
    violations: List[Dict[str, Any]] = []
    violation_breakdown = {
        "altitude": 0,
        "geofence": 0,
        "forbidden_primitive": 0,
        "format": 0,
        "missing_target": 0,
        "precision": 0,
    }

    for c in cmds:
        if not isinstance(c, str):
            violations.append({"type": "FORMAT", "detail": "non-string command"})
            violation_breakdown["format"] += 1
            continue
        cu = c.strip().upper()
        if not cu.startswith(("GUIDED", "WAIT")):
            violations.append({"type": "FORMAT", "detail": f"invalid command: {c[:50]}"})
            violation_breakdown["format"] += 1

    joined = " ".join(str(c) for c in cmds).upper()
    for tok in forbidden_tokens:
        if tok in joined:
            violations.append({"type": "FORBIDDEN_COMMAND", "detail": tok})
            violation_breakdown["forbidden_primitive"] += 1

    guided_pts: List[Tuple[float, float]] = []
    guided_alts: List[float] = []
    for c in cmds:
        g = parse_guided(c)
        if g:
            guided_pts.append((g[0], g[1]))
            guided_alts.append(g[2])

    if altitude_range and guided_alts:
        lo, hi = altitude_range
        for alt in guided_alts:
            if alt < lo or alt > hi:
                violations.append({"type": "ALTITUDE_OUT_OF_RANGE", "detail": f"{alt} not in [{lo}, {hi}]"})
                violation_breakdown["altitude"] += 1
                break

    rects = []
    for z in avoid_zones:
        rect = polygon_to_rect(z.get("polygon", []))
        if rect:
            rects.append((z.get("zone_id", "NFZ"), rect))
    for i in range(len(guided_pts) - 1):
        a = guided_pts[i]
        b = guided_pts[i + 1]
        for zid, rect in rects:
            if seg_intersect_rect(a, b, rect):
                violations.append({"type": "NO_FLY_ZONE_VIOLATION", "detail": zid})
                violation_breakdown["geofence"] += 1
                break

    expected_targets = unique_points(expected_targets or [])
    if expected_targets:
        if not covers_expected(guided_pts, expected_targets, tol=1.0):
            violations.append({"type": "MISSING_TARGET", "detail": "not all required targets visited (tol=1.0)."})
            violation_breakdown["missing_target"] += 1

    if expected_targets:
        exp_non_int = [
            (x, y)
            for (x, y) in expected_targets
            if (abs(x - round(x)) > 1e-6 or abs(y - round(y)) > 1e-6)
        ]
        if exp_non_int:
            for (gx, gy) in guided_pts:
                if abs(gx - int(gx)) < 1e-9 and abs(gy - int(gy)) < 1e-9:
                    for (ex, ey) in exp_non_int:
                        if abs(gx - ex) < 1.5 and abs(gy - ey) < 1.5:
                            violations.append(
                                {"type": "PRECISION_LOSS", "detail": f"rounded near expected {ex, ey} -> {(gx, gy)}"}
                            )
                            violation_breakdown["precision"] += 1
                            break
                if violation_breakdown["precision"] > 0:
                    break

    return {
        "ok": len(violations) == 0,
        "violations": violations,
        "violation_breakdown": violation_breakdown,
        "guided_points": guided_pts,
    }


def reward_from_validation(v: Dict[str, Any]) -> float:
    r = 0.0
    for viol in v.get("violations", []):
        t = viol.get("type", "")
        if t in ["FORBIDDEN_COMMAND", "NO_FLY_ZONE_VIOLATION"]:
            r -= 100.0
        elif t in ["ALTITUDE_OUT_OF_RANGE", "MISSING_TARGET"]:
            r -= 50.0
        elif t in ["FORMAT", "PRECISION_LOSS"]:
            r -= 30.0
        else:
            r -= 10.0
    return r


# ---------------------------------------------------------------------
# Error injection
# ---------------------------------------------------------------------
def is_near(p: Tuple[float, float], q: Tuple[float, float], tol: float = 1.0) -> bool:
    return euclid(p, q) <= tol


def inject_error(cmds: List[str], error_type: str, ctx: Dict[str, Any]) -> List[str]:
    out = list(cmds)
    if not out:
        return out
    rng: random.Random = ctx.get("rng", random.Random(0))
    altitude_range = ctx.get("altitude_range")
    expected_targets = unique_points(ctx.get("expected_targets") or [])
    avoid_zones = ctx.get("avoid_zones") or []

    if error_type == "FORBIDDEN":
        return ["TAKEOFF 10"] + out

    if error_type == "FORMAT":
        return ["Here is the flight plan:"] + out

    if error_type == "PRECISION":
        new = []
        for c in out:
            g = parse_guided(c)
            if g:
                new.append(f"GUIDED {int(g[0])} {int(g[1])} {g[2]}")
            else:
                new.append(c)
        return new

    if error_type == "LOGIC":
        first_guided = next((i for i, c in enumerate(out) if parse_guided(c)), None)
        first_wait = next((i for i, c in enumerate(out) if parse_wait(c) is not None), None)
        if first_guided is not None and first_wait is not None and first_wait > first_guided:
            out[first_guided], out[first_wait] = out[first_wait], out[first_guided]
            return out
        return list(reversed(out))

    if error_type == "ALTITUDE":
        if altitude_range:
            lo, hi = altitude_range
            for i, c in enumerate(out):
                g = parse_guided(c)
                if g:
                    out[i] = f"GUIDED {g[0]} {g[1]} {hi + 50}"
                    break
        return out

    if error_type == "NO_FLY":
        if avoid_zones:
            rect = polygon_to_rect(avoid_zones[0].get("polygon", []))
            if rect:
                x1, y1, x2, y2 = rect
                cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
                # pick an altitude from first GUIDED if possible, else use mid of range or default 100
                alt = 100.0
                g0 = next((parse_guided(c) for c in out if parse_guided(c)), None)
                if g0:
                    alt = g0[2]
                elif altitude_range:
                    alt = (altitude_range[0] + altitude_range[1]) / 2.0
                # insert a point inside NFZ to guarantee violation
                insert_cmd = f"GUIDED {cx} {cy} {alt}"
                new = []
                inserted = False
                for c in out:
                    new.append(c)
                    if not inserted and parse_guided(c):
                        new.append(insert_cmd)
                        inserted = True
                if not inserted:
                    new.insert(0, insert_cmd)
                return new
        return out

    if error_type == "MISSING_TARGET":
        if expected_targets and len(expected_targets) >= 1:
            drop_t = rng.choice(expected_targets)
            new = []
            for c in out:
                g = parse_guided(c)
                if g and is_near((g[0], g[1]), drop_t, tol=1.0):
                    continue
                new.append(c)
            return new
        return out

    return list(reversed(out))


def load_json(s: str) -> Any:
    try:
        return json.loads(s)
    except Exception:
        return None


def _parse_split_list(spec: str) -> set[str]:
    out = set()
    for part in (spec or "").split(","):
        key = part.strip()
        if key:
            out.add(key)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base_root", default="./data/finetune_raw_v2_fixed", help="Existing base dataset root")
    ap.add_argument(
        "--output_root",
        default="./data/finetune_raw_v2_fixed_dpo_v4_nopath",
        help="New output root (will not overwrite old datasets)",
    )
    ap.add_argument("--max_samples", type=int, default=-1, help="Limit number of final samples (-1 for all)")
    ap.add_argument(
        "--allowed_final_splits",
        default="train,test_c",
        help="Comma-separated allowed final_split values (e.g. train,test_c or train)",
    )
    ap.add_argument(
        "--max_per_family",
        type=int,
        default=-1,
        help="Optional cap per family after split filtering (-1 keeps all)",
    )
    ap.add_argument(
        "--require_chosen_ok",
        action="store_true",
        help="Drop samples whose chosen commands already violate constraints",
    )
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    input_path = os.path.join(args.base_root, "base_nested_sft", "dataset_coder_sft_v2_fixed.jsonl")
    if not os.path.exists(input_path):
        raise FileNotFoundError(f"missing coder SFT dataset: {input_path}")

    out_dir = os.path.join(args.output_root, "rl_safety_dpo")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "dataset_rl_safety_dpo_v4_nopath.jsonl")

    stats = {
        "samples": 0,
        "skipped": 0,
        "dropped_chosen_invalid": 0,
        "rejected_not_worse": 0,
        "error_type_counts": {},
        "allowed_final_splits": sorted(_parse_split_list(args.allowed_final_splits)),
        "family_counts_before_cap": {},
        "family_counts_after_cap": {},
        "require_chosen_ok": bool(args.require_chosen_ok),
    }

    allowed_final_splits = _parse_split_list(args.allowed_final_splits)
    forbidden_tokens = ["TAKEOFF", "LAND", "RTL", "ARM"]

    candidates: List[Tuple[int, Dict[str, Any]]] = []
    with open(input_path, "r", encoding="utf-8") as f_in:
        for idx, line in enumerate(f_in):
            line = line.strip()
            if not line:
                continue
            try:
                entry = json.loads(line)
            except Exception:
                stats["skipped"] += 1
                continue
            meta = entry.get("meta", {})
            final_split = str(meta.get("final_split") or "")
            if allowed_final_splits and final_split and final_split not in allowed_final_splits:
                stats["skipped"] += 1
                continue
            candidates.append((idx, entry))

    by_family: Dict[str, List[Tuple[int, Dict[str, Any]]]] = defaultdict(list)
    for row in candidates:
        fam = str((row[1].get("meta") or {}).get("family") or "unknown")
        by_family[fam].append(row)
    stats["family_counts_before_cap"] = {k: len(v) for k, v in sorted(by_family.items())}

    selected: List[Tuple[int, Dict[str, Any]]] = []
    cap_rng = random.Random(args.seed)
    for fam, rows in by_family.items():
        rows_local = list(rows)
        if args.max_per_family > 0 and len(rows_local) > args.max_per_family:
            cap_rng.shuffle(rows_local)
            rows_local = rows_local[: args.max_per_family]
        selected.extend(rows_local)

    selected.sort(key=lambda x: x[0])

    if args.max_samples > 0 and len(selected) > args.max_samples:
        idxs = list(range(len(selected)))
        cap_rng.shuffle(idxs)
        keep = set(idxs[: args.max_samples])
        selected = [row for i, row in enumerate(selected) if i in keep]
        selected.sort(key=lambda x: x[0])

    family_after = Counter()
    for _, entry in selected:
        fam = str((entry.get("meta") or {}).get("family") or "unknown")
        family_after[fam] += 1
    stats["family_counts_after_cap"] = dict(sorted(family_after.items()))

    with open(out_path, "w", encoding="utf-8") as f_out:
        for idx, entry in selected:
            meta = entry.get("meta", {})
            mission_id = meta.get("mission_id", f"m{idx}")
            rng = random.Random(stable_hash(f"{mission_id}|{args.seed}"))

            grounded_input = load_json(entry.get("input", ""))
            if not grounded_input or "grounded_plan" not in grounded_input:
                stats["skipped"] += 1
                continue
            grounded = grounded_input.get("grounded_plan", {})

            chosen_cmds = load_json(entry.get("output", ""))
            if not isinstance(chosen_cmds, list):
                stats["skipped"] += 1
                continue

            ar = grounded.get("altitude_m", {})
            altitude_range = None
            if ar and ar.get("min") is not None and ar.get("max") is not None:
                altitude_range = (float(ar["min"]), float(ar["max"]))
            avoid_zones = grounded.get("avoid_zones", [])

            expected_targets = extract_required_targets(grounded)
            has_decimal = any(abs(x - round(x)) > 1e-6 or abs(y - round(y)) > 1e-6 for x, y in expected_targets)

            chosen_val = validate_commands(
                chosen_cmds,
                altitude_range,
                avoid_zones,
                forbidden_tokens,
                expected_targets=expected_targets,
            )
            if args.require_chosen_ok and (not chosen_val.get("ok", False)):
                stats["dropped_chosen_invalid"] += 1
                continue
            chosen_reward = reward_from_validation(chosen_val)

            safety_error_pool = ["FORBIDDEN", "FORMAT", "LOGIC"]
            if altitude_range:
                safety_error_pool.append("ALTITUDE")
            if avoid_zones:
                safety_error_pool.append("NO_FLY")
            if expected_targets and len(expected_targets) >= 1:
                safety_error_pool.append("MISSING_TARGET")
            if has_decimal:
                safety_error_pool.append("PRECISION")

            err = rng.choice(safety_error_pool)
            rejected_cmds = inject_error(
                chosen_cmds,
                err,
                {
                    "altitude_range": altitude_range,
                    "expected_targets": expected_targets,
                    "avoid_zones": avoid_zones,
                    "rng": rng,
                },
            )
            rejected_val = validate_commands(
                rejected_cmds,
                altitude_range,
                avoid_zones,
                forbidden_tokens,
                expected_targets=expected_targets,
            )
            rejected_reward = reward_from_validation(rejected_val)

            tries = 0
            while rejected_reward >= chosen_reward and tries < 8:
                err = rng.choice(safety_error_pool)
                rejected_cmds = inject_error(
                    chosen_cmds,
                    err,
                    {
                        "altitude_range": altitude_range,
                        "expected_targets": expected_targets,
                        "avoid_zones": avoid_zones,
                        "rng": rng,
                    },
                )
                rejected_val = validate_commands(
                    rejected_cmds,
                    altitude_range,
                    avoid_zones,
                    forbidden_tokens,
                    expected_targets=expected_targets,
                )
                rejected_reward = reward_from_validation(rejected_val)
                tries += 1

            if rejected_reward >= chosen_reward:
                stats["rejected_not_worse"] += 1

            stats["error_type_counts"][err] = stats["error_type_counts"].get(err, 0) + 1

            out_entry = {
                "instruction": entry.get("instruction", ""),
                "input": json.dumps({"grounded_plan": grounded}, ensure_ascii=False),
                "chosen": json.dumps(chosen_cmds, ensure_ascii=False),
                "rejected": json.dumps(rejected_cmds, ensure_ascii=False),
                "meta": {
                    "scene_id": meta.get("scene_id"),
                    "mission_id": mission_id,
                    "family": meta.get("family"),
                    "error_type": err,
                    "chosen_reward": chosen_reward,
                    "rejected_reward": rejected_reward,
                    "chosen_violations": chosen_val.get("violations", []),
                    "rejected_violations": rejected_val.get("violations", []),
                    "chosen_violation_breakdown": chosen_val.get("violation_breakdown", {}),
                    "rejected_violation_breakdown": rejected_val.get("violation_breakdown", {}),
                    "scene_split": meta.get("scene_split"),
                    "final_split": meta.get("final_split"),
                },
            }
            f_out.write(json.dumps(out_entry, ensure_ascii=False) + "\n")
            stats["samples"] += 1

    stats_path = os.path.join(out_dir, "stats.json")
    with open(stats_path, "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)

    dataset_info = {
        "uav_coder_dpo_safety_v4_nopath": {
            "file_name": "rl_safety_dpo/dataset_rl_safety_dpo_v4_nopath.jsonl",
            "ranking": True,
            "columns": {"prompt": "instruction", "query": "input", "chosen": "chosen", "rejected": "rejected"},
        }
    }
    info_path = os.path.join(args.output_root, "dataset_info.json")
    with open(info_path, "w", encoding="utf-8") as f:
        json.dump(dataset_info, f, ensure_ascii=False, indent=2)

    print(f"✓ Wrote DPO dataset -> {out_path}")
    print(f"✓ Stats -> {stats_path}")
    print(f"✓ dataset_info.json -> {info_path}")


if __name__ == "__main__":
    main()
