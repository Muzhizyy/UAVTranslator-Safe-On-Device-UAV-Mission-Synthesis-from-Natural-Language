from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional

from agents.api_callers import APICallerFactory
from core.config import Config
from schemas.plan import validate_plan
from utils.llm_json import safe_json_loads


class CoderPlanAgent:
    def __init__(
        self,
        config: Config,
        prompt_path: Optional[str] = None,
        repair_prompt_path: Optional[str] = None,
        llm: Optional[Any] = None,
    ):
        self.config = config
        repo_root = Path(__file__).resolve().parents[1]
        self.prompt_path = prompt_path or str(repo_root / "prompts" / "prompt_coder_plan.txt")
        self.repair_prompt_path = repair_prompt_path or str(repo_root / "prompts" / "prompt_plan_repair.txt")
        if llm is None:
            api_key = config.get_api_key("dashscope")
            model = config.get_model_version("text")
            self.llm = APICallerFactory.get_text_api(api_key, model)
        else:
            self.llm = llm

    def _load_prompt(self, path: str) -> str:
        prompt_path = Path(path)
        if not prompt_path.exists():
            raise FileNotFoundError(f"Prompt not found: {prompt_path}")
        return prompt_path.read_text(encoding="utf-8")

    def generate_plan(self, grounded_subtask: Dict[str, Any]) -> Dict[str, Any]:
        prompt_template = self._load_prompt(self.prompt_path)
        prompt = prompt_template.replace(
            "{GROUND_SUBTASK_JSON}",
            json.dumps(grounded_subtask, ensure_ascii=False),
        )
        response = self.llm.call(prompt)
        plan = safe_json_loads(response if isinstance(response, str) else json.dumps(response))
        if plan is None:
            raise ValueError("CoderPlanAgent received invalid JSON")
        return plan

    def repair_plan_if_needed(self, grounded_subtask: Dict[str, Any], plan: Dict[str, Any], error_report: Dict[str, Any]) -> Dict[str, Any]:
        prompt_template = self._load_prompt(self.repair_prompt_path)
        prompt = prompt_template.replace("{GROUND_SUBTASK_JSON}", json.dumps(grounded_subtask, ensure_ascii=False))
        prompt = prompt.replace("{PLAN_JSON}", json.dumps(plan, ensure_ascii=False))
        prompt = prompt.replace("{ERROR_REPORT_JSON}", json.dumps(error_report, ensure_ascii=False))
        response = self.llm.call(prompt)
        fixed = safe_json_loads(response if isinstance(response, str) else json.dumps(response))
        if fixed is None:
            raise ValueError("Repair prompt returned invalid JSON")
        ok, errors = validate_plan(fixed)
        if not ok:
            raise ValueError(f"Repaired plan invalid: {errors}")
        return fixed
