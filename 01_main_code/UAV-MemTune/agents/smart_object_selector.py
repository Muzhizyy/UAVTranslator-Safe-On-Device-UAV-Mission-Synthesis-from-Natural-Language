#!/usr/bin/env python3
import json
import logging
import math
from typing import List, Dict, Any, Set
from agents.api_callers import APICallerFactory

logger = logging.getLogger(__name__)

class SmartObjectSelector:
    """
    智能对象筛选器：结合 LLM 的语义理解能力与 Python 的几何计算能力。
    """

    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self._init_llm()

    def _init_llm(self):
        try:
            api_key = self.config.get_api_key('dashscope')
            model = self.config.get_model_version('text')
            self.llm = APICallerFactory.get_text_api(api_key, model)
        except Exception as e:
            logger.warning(f"SmartSelector LLM 初始化失败: {e}")
            self.llm = None

    def select_target_objects(self, instruction: str, all_objects: List[Dict]) -> List[Dict]:
        """
        主入口：筛选符合指令的目标对象。
        逻辑：语义筛选 (LLM) + 几何筛选 (Math) -> 取交集
        """
        if not all_objects:
            return []

        logger.info(f"[Search] 智能筛选开始: '{instruction}' (候选数: {len(all_objects)})")

        # 1. 语义筛选 (Visual/Type Attributes)
        # 让 LLM 挑出 "红色的"、"建筑物" 等，忽略方位
        semantic_candidates = self._filter_by_semantics_llm(instruction, all_objects)
        logger.info(f"  -> 语义筛选后剩余: {len(semantic_candidates)}")

        # 2. 几何筛选 (Spatial/Location)
        # 用 Python 算 "北边"、"西北"、"中心"
        # 注意：我们在语义筛选的结果基础上再筛，或者两者取交集。
        # 为了稳健，我们对 semantic_candidates 进行几何切割。
        final_targets = self._filter_by_geometry_math(instruction, semantic_candidates)
        logger.info(f"  -> 几何筛选后最终结果: {len(final_targets)}")

        return final_targets

    def _filter_by_semantics_llm(self, instruction: str, objects: List[Dict]) -> List[Dict]:
        """利用 LLM 进行非空间属性的筛选"""
        if not self.llm: return objects

        try:
            # 简化对象信息，减少 Token 消耗
            simplified_objs = [
                {"index": i, "desc": obj.get('description', 'unknown'), "type": obj.get('type', 'unknown')}
                for i, obj in enumerate(objects)
            ]

            prompt = f"""
            Task: Select objects that match the visual descriptions in the user instruction.

            User Instruction: "{instruction}"
            Candidate Objects: {json.dumps(simplified_objs, ensure_ascii=False)}

            Rules:
            1. Focus ONLY on visual attributes (color, shape, size, object type).
            2. IGNORE spatial/location words (like "North", "Left", "Center") - I will handle them mathematically.
            3. If the instruction implies ALL objects (e.g., "check the buildings"), select all matching types.
            4. Return the indices of matching objects.

            Output Format: JSON list of integers, e.g., [0, 2, 5]
            """

            response = self.llm.call(prompt)

            # 解析结果
            if isinstance(response, str):
                cleaned = response.replace("```json", "").replace("```", "").strip()
                indices = json.loads(cleaned)
                if isinstance(indices, list):
                    return [objects[i] for i in indices if i < len(objects)]

            return objects # 兜底：解析失败则不过滤

        except Exception as e:
            #logger.warning(f"语义筛选失败，回退到全部对象: {e}")
            return objects

    def _filter_by_geometry_math(self, instruction: str, objects: List[Dict]) -> List[Dict]:
        """利用 Python 进行严格的几何方位筛选"""
        if not objects: return []
        if len(objects) < 2: return objects # 只有一个对象没法谈相对方位

        # 1. 计算几何中心
        lats = [obj['coordinates'][0] for obj in objects]
        lons = [obj['coordinates'][1] for obj in objects]
        avg_lat = sum(lats) / len(lats)
        avg_lon = sum(lons) / len(lons)

        candidates = objects.copy()
        text = instruction.lower()

        # 2. 叠加式方位过滤 (Additive Logic)
        # 这种写法天然支持 "North-West" (同时满足北和西)

        # 纬度过滤
        if 'north' in text:
            candidates = [obj for obj in candidates if obj['coordinates'][0] > avg_lat]
        if 'south' in text:
            candidates = [obj for obj in candidates if obj['coordinates'][0] < avg_lat]

        # 经度过滤
        if 'east' in text:
            candidates = [obj for obj in candidates if obj['coordinates'][1] > avg_lon]
        if 'west' in text:
            candidates = [obj for obj in candidates if obj['coordinates'][1] < avg_lon]

        # 3. 特殊区域过滤
        if 'center' in text or 'middle' in text:
            # 计算到中心的距离，取最近的 50% 或前 1 个
            # 简单实现：按距离排序，取前一半
            candidates.sort(key=lambda o: (o['coordinates'][0]-avg_lat)**2 + (o['coordinates'][1]-avg_lon)**2)
            keep_count = max(1, len(candidates) // 2)
            candidates = candidates[:keep_count]

        # 4. 兜底
        if not candidates:
            #logger.warning(f"几何筛选导致结果为空 (指令: {instruction})，回退。")
            return objects

        return candidates