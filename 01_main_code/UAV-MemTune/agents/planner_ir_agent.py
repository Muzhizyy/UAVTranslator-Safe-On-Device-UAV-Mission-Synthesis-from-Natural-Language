from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from agents.api_callers import APICallerFactory
from core.config import Config
from schemas.mission_ir import normalize_mission_ir, validate_mission_ir
from utils.llm_json import safe_json_loads


class PlannerIRAgent:
    def __init__(
        self,
        config: Config,
        prompt_path: Optional[str] = None,
        llm: Optional[Any] = None,
    ):
        self.config = config
        self.prompt_path = prompt_path or self._default_prompt_path()
        if llm is None:
            api_key = config.get_api_key("dashscope")
            model = config.get_model_version("text")
            self.llm = APICallerFactory.get_text_api(api_key, model)
        else:
            self.llm = llm

    def _default_prompt_path(self) -> str:
        repo_root = Path(__file__).resolve().parents[1]
        return str(repo_root / "prompts" / "prompt_planner_ir.txt")

    def _load_prompt(self) -> str:
        prompt_path = Path(self.prompt_path)
        if not prompt_path.exists():
            raise FileNotFoundError(f"Prompt not found: {prompt_path}")
        return prompt_path.read_text(encoding="utf-8")

    def plan_instruction_to_ir(
        self,
        user_instruction: str,
        constraints_ctx: Optional[Dict[str, Any]] = None,
        object_catalog: Optional[List[Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        if not user_instruction:
            raise ValueError("user_instruction is required")

        constraints_ctx = constraints_ctx or {}
        object_catalog = object_catalog or []

        prompt_template = self._load_prompt()
        prompt = prompt_template
        prompt = prompt.replace("{USER_INSTRUCTION}", user_instruction)
        prompt = prompt.replace(
            "{CONSTRAINTS_CONTEXT_JSON}",
            json.dumps(constraints_ctx, ensure_ascii=False),
        )
        prompt = prompt.replace(
            "{OBJECT_CATALOG_JSON}",
            json.dumps(object_catalog, ensure_ascii=False),
        )

        response = self.llm.call(prompt)
        ir = safe_json_loads(response if isinstance(response, str) else json.dumps(response))
        if ir is None:
            raise ValueError("PlannerIRAgent received invalid JSON")

        ok, errors = validate_mission_ir(ir)
        if not ok:
            raise ValueError(f"Invalid mission_ir: {errors}")

        return normalize_mission_ir(ir)
