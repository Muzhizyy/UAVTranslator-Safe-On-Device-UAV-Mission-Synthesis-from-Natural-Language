from __future__ import annotations

import json
import logging
import os
from time import time
from typing import Any, Dict, List, Optional

from agents.coder_plan_agent import CoderPlanAgent
from agents.enhanced_task_agent import EnhancedTaskAgent
from agents.intelligent_object_detector import IntelligentObjectDetector
from agents.planner_ir_agent import PlannerIRAgent
from core.config import Config
from core.exceptions import TaskError
from grounding.grounder import ground_mission_ir
from schemas.inv import normalize_inv
from schemas.mission_ir import normalize_mission_ir
from utils.coordinate_converter import CoordinateConverter
from utils.image_processor import ImageProcessor
from validators.plan_validator import validate_plan

logger = logging.getLogger(__name__)


class UAVMemTuneSystem:
    def __init__(self, config_path: Optional[str] = None):
        self.config = Config(config_path)
        self._setup_logging()

        self.task_agent = EnhancedTaskAgent(self.config)
        self.planner_ir_agent = PlannerIRAgent(self.config)
        self.coder_plan_agent = CoderPlanAgent(self.config)
        self.object_detector = IntelligentObjectDetector(self.config)

        self.coordinate_converter = CoordinateConverter()
        self.image_processor = ImageProcessor()

        self.current_map_source = self.config.get("paths.default_image")
        self.execution_start_time: Optional[float] = None

    def _setup_logging(self) -> None:
        for stream in (os.sys.stdout, os.sys.stderr):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass

    def process_mission_request(self, instruction: str) -> Dict[str, Any]:
        try:
            if not instruction:
                raise ValueError("instruction is required")

            self.execution_start_time = time()

            if self.config.get("memory.enabled", True):
                cached_plan = self.task_agent.hierarchical_memory.find_mission_by_text(instruction)
                if cached_plan:
                    full_plan_str = "\n".join(cached_plan)
                    self._save_flight_plan(full_plan_str, "mission_reuse")
                    self._visualize_flight_plan(cached_plan)
                    return self._build_result(
                        instruction=instruction,
                        flight_plan=cached_plan,
                        mission_ir=None,
                        inventory=None,
                        grounded_subtasks={"subtasks": []},
                        plans=[],
                        validations=[],
                        reused_count=1,
                        total_subtasks=1,
                        method="mission_reuse",
                        success=True,
                    )

            mission_ir = self.planner_ir_agent.plan_instruction_to_ir(instruction, {}, [])
            mission_ir = normalize_mission_ir(mission_ir)

            detection_queries = mission_ir.get("detection_queries", [])
            inv = self.object_detector.detect_objects_targeted(
                detection_queries,
                image_path=self.current_map_source,
            )
            inv = normalize_inv(inv)

            if not inv.get("objects"):
                logger.warning("Targeted detection returned 0 objects, retrying once...")
                try:
                    inv_retry = self.object_detector.detect_objects_targeted(
                        detection_queries,
                        image_path=self.current_map_source,
                    )
                    inv_retry = normalize_inv(inv_retry)
                    if inv_retry.get("objects"):
                        inv = inv_retry
                except Exception as retry_error:
                    logger.warning(f"Targeted detection retry failed: {retry_error}")

            selected_image_path = (
                getattr(self.object_detector, "last_image_path", None) or self.current_map_source
            )
            if selected_image_path and os.path.exists(selected_image_path):
                self.current_map_source = selected_image_path
                grounded = ground_mission_ir(
                    mission_ir,
                    inv,
                    converter=self.coordinate_converter,
                    image_path=selected_image_path,
                )
            else:
                grounded = ground_mission_ir(mission_ir, inv, converter=None, image_path=None)

            grounded_subtasks = grounded.get("subtasks", [])
            if not grounded_subtasks:
                raise TaskError("No grounded subtasks generated")
            if not any(subtask.get("targets") for subtask in grounded_subtasks):
                raise TaskError("No grounded targets detected")

            subtask_map = {subtask.get("sid"): subtask for subtask in mission_ir.get("subtasks", [])}
            detection_map = {
                query.get("qid"): query for query in mission_ir.get("detection_queries", [])
            }

            flight_plan: List[str] = []
            plans: List[Dict[str, Any]] = []
            validations: List[Dict[str, Any]] = []
            reused_count = 0
            success_flags: List[bool] = []

            for grounded_subtask in grounded_subtasks:
                key = self._make_subtask_key(grounded_subtask, subtask_map, detection_map)
                cached_commands = None
                if self.config.get("memory.enabled", True):
                    cached_commands = self.task_agent.hierarchical_memory.find_atomic_tasks_by_subtask(key)

                if cached_commands:
                    reused_count += 1
                    flight_plan.extend(cached_commands)
                    plans.append({"schema_version": "plan", "commands": []})
                    validations.append({"ok": True, "violations": [], "violation_breakdown": {}, "score": 0})
                    success_flags.append(True)
                    continue

                plan = self.coder_plan_agent.generate_plan(grounded_subtask)
                validation = validate_plan(
                    plan, grounded_subtask, mission_ir.get("global_constraints", {})
                )
                if not validation.get("ok", False):
                    try:
                        plan = self.coder_plan_agent.repair_plan_if_needed(
                            grounded_subtask, plan, validation
                        )
                        validation = validate_plan(
                            plan,
                            grounded_subtask,
                            mission_ir.get("global_constraints", {}),
                        )
                    except Exception as repair_error:
                        logger.warning(f"Plan repair failed: {repair_error}")

                plan_commands = self._plan_to_flight_plan(plan)

                plans.append(plan)
                validations.append(validation)
                success_flags.append(validation.get("ok", False))

                if validation.get("ok", False) and plan_commands:
                    flight_plan.extend(plan_commands)
                    if self.config.get("memory.enabled", True):
                        self.task_agent.hierarchical_memory.save_subtask_execution(
                            key, plan_commands
                        )
                else:
                    logger.warning("Plan validation failed or empty plan for subtask")

            overall_success = all(success_flags) and bool(flight_plan)
            if overall_success and self.config.get("memory.enabled", True):
                self.task_agent.hierarchical_memory.save_mission_execution(
                    instruction,
                    flight_plan,
                )

            if flight_plan:
                full_plan_str = "\n".join(flight_plan)
                self._save_flight_plan(full_plan_str, "pipeline")
                self._visualize_flight_plan(flight_plan)

            return self._build_result(
                instruction=instruction,
                flight_plan=flight_plan,
                mission_ir=mission_ir,
                inventory=inv,
                grounded_subtasks=grounded,
                plans=plans,
                validations=validations,
                reused_count=reused_count,
                total_subtasks=len(grounded_subtasks),
                method="pipeline",
                success=overall_success,
            )
        except Exception as exc:
            logger.error(f"[Error] pipeline failed: {exc}")
            return {
                "success": False,
                "error": str(exc),
                "instruction": instruction,
                "processing_method": "pipeline",
                "execution_time": time() - self.execution_start_time if self.execution_start_time else 0.0,
            }

    def _make_subtask_key(
        self,
        grounded_subtask: Dict[str, Any],
        subtask_map: Dict[Any, Dict[str, Any]],
        detection_map: Dict[Any, Dict[str, Any]],
    ) -> str:
        sid = grounded_subtask.get("sid")
        raw_subtask = subtask_map.get(sid, {})
        target_query = raw_subtask.get("target_query", {}) or {}
        qid_ref = target_query.get("qid_ref") or grounded_subtask.get("meta", {}).get("qid_ref")
        query = detection_map.get(qid_ref, target_query.get("query", {})) if qid_ref else {}

        key_payload = {
            "action": raw_subtask.get("action"),
            "target_query": {
                "type": query.get("type"),
                "attributes": query.get("attributes") or {},
                "quantifier": target_query.get("quantifier") or query.get("quantifier"),
                "k": target_query.get("k") or query.get("k"),
                "selection": target_query.get("selection"),
            },
            "spatial_constraints": raw_subtask.get("spatial_constraints") or [],
            "motion": raw_subtask.get("motion") or {},
        }

        return json.dumps(key_payload, ensure_ascii=False, sort_keys=True)

    def _plan_to_flight_plan(self, plan: Dict[str, Any]) -> List[str]:
        flight_plan: List[str] = []
        commands = plan.get("commands", []) if isinstance(plan, dict) else []
        for cmd in commands:
            if not isinstance(cmd, dict):
                continue
            cmd_type = (cmd.get("cmd") or "").upper()
            if cmd_type == "GOTO":
                lat = cmd.get("lat")
                lon = cmd.get("lon")
                alt = cmd.get("alt_m")
                if lat is None or lon is None or alt is None:
                    continue
                flight_plan.append(f"GUIDED {lat} {lon} {alt}")
            elif cmd_type == "WAIT":
                seconds = cmd.get("seconds")
                if seconds is None:
                    continue
                flight_plan.append(f"WAIT {seconds}")
        return flight_plan

    def _save_flight_plan(self, flight_plan: str, generation_method: str) -> str:
        output_dir = self.config.get("paths.output_dir", "./output")
        missions_dir = os.path.join(output_dir, "missions")
        os.makedirs(missions_dir, exist_ok=True)
        timestamp = int(time())
        filename = f"mission_{generation_method}_{timestamp}.txt"
        path = os.path.join(missions_dir, filename)
        with open(path, "w", encoding="utf-8") as f:
            f.write(flight_plan)
        return path

    def _visualize_flight_plan(self, flight_plan: List[str]) -> None:
        try:
            waypoints = []
            for cmd in flight_plan:
                if cmd.startswith("GUIDED"):
                    parts = cmd.split()
                    if len(parts) >= 3:
                        try:
                            lat = float(parts[1])
                            lon = float(parts[2])
                            waypoints.append({"coordinates": [lat, lon], "type": "waypoint"})
                        except ValueError:
                            continue

            if not waypoints:
                return

            image_path = None
            if self.current_map_source and os.path.exists(self.current_map_source):
                image_path = self.current_map_source
            else:
                images_dir = self.config.get("paths.images_dir", "./data/images")
                fallback = os.path.join(images_dir, "1.jpg")
                if os.path.exists(fallback):
                    image_path = fallback

            if not image_path:
                return

            pixel_objects = []
            for wp in waypoints:
                px, py = self.coordinate_converter.latlon_to_pixel(
                    wp["coordinates"][0],
                    wp["coordinates"][1],
                    image_path,
                )
                if px > 0 and py > 0:
                    pixel_objects.append(
                        {
                            "type": "Waypoint",
                            "confidence": 1.0,
                            "coordinates": [px, py],
                        }
                    )

            if pixel_objects:
                timestamp = int(time())
                output_dir = self.config.get("paths.output_dir", "./output")
                identified_dir = os.path.join(output_dir, "identified")
                os.makedirs(identified_dir, exist_ok=True)
                output_path = os.path.join(
                    identified_dir, f"identified_plan_{timestamp}.jpg"
                )
                self.image_processor.draw_detected_objects(
                    image_path,
                    pixel_objects,
                    output_path,
                    coordinate_type="pixel",
                )
        except Exception as exc:
            logger.warning(f"Visualization failed: {exc}")

    def _build_result(
        self,
        instruction: str,
        flight_plan: List[str],
        mission_ir: Optional[Dict[str, Any]],
        inventory: Optional[Dict[str, Any]],
        grounded_subtasks: Dict[str, Any],
        plans: List[Dict[str, Any]],
        validations: List[Dict[str, Any]],
        reused_count: int,
        total_subtasks: int,
        method: str,
        success: bool,
    ) -> Dict[str, Any]:
        execution_time = time() - self.execution_start_time if self.execution_start_time else 0.0
        full_plan_str = "\n".join(flight_plan)

        return {
            "success": success,
            "instruction": instruction,
            "processing_method": method,
            "mission_ir": mission_ir,
            "inventory": inventory,
            "grounded_subtasks": grounded_subtasks,
            "plans": plans,
            "validation": validations,
            "flight_plan": flight_plan,
            "execution_time": execution_time,
            "subtasks_total": total_subtasks,
            "subtasks_reused": reused_count,
            "task_result": {
                "task_id": f"pipeline_{int(time())}",
                "instruction": instruction,
                "task_metadata": {
                    "total_subtasks": total_subtasks,
                    "total_atomic_tasks": len(flight_plan),
                },
            },
            "flight_plan_result": {
                "complete_flight_plan": full_plan_str,
                "generation_method": method,
                "statistics": {
                    "total_commands": len(flight_plan),
                    "reuse_efficiency": reused_count / total_subtasks if total_subtasks else 0.0,
                },
            },
            "execution_result": {
                "success": success,
                "execution_time": execution_time,
            },
            "mission_summary": {"summary": f"{method} execution"},
        }


UAVSystem = UAVMemTuneSystem
