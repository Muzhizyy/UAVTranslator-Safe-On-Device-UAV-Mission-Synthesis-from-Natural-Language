#!/usr/bin/env python3
"""
离线预演智能体 (Offline Rehearsal Agent)
负责在系统空闲时主动扫描地图，生成潜在任务指令。
[Phase 8 Updated]: 支持坐标提取与虚拟演练
"""

import json
import logging
import os
from typing import List, Dict, Any
from agents.api_callers import APICallerFactory
from utils.coordinate_converter import CoordinateConverter
from agents.intelligent_flight_planner import IntelligentFlightPlanner
from agents.enhanced_hierarchical_memory import EnhancedHierarchicalMemory
from agents.enhanced_task_agent import EnhancedTaskAgent

logger = logging.getLogger(__name__)

class OfflineRehearsalAgent:
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self._init_models()
        self.converter = CoordinateConverter()
        self.planner = IntelligentFlightPlanner(config)
        self.memory = EnhancedHierarchicalMemory(config)
        # 新增：引入任务分解智能体
        self.task_agent = EnhancedTaskAgent(config)

    def _init_models(self):
        """初始化 VLM 和 LLM"""
        try:
            api_key = self.config.get_api_key('dashscope')
            self.vlm = APICallerFactory.get_vision_api(api_key, self.config.get_model_version('vision'))
            self.llm = APICallerFactory.get_text_api(api_key, self.config.get_model_version('text'))
            logger.info("[Rehearsal] 离线预演智能体模型初始化成功")
        except Exception as e:
            logger.error(f"[Rehearsal] 模型初始化失败: {e}")
            raise

    def analyze_scene(self, image_path: str) -> List[Dict]:
        """
        [Step 1] 全景扫描：识别地标并计算其实际经纬度坐标。
        """
        logger.info(f"[Rehearsal] 正在扫描场景与坐标: {image_path}")

        # --- 升级版 VLM Prompt (请求像素坐标) ---
        prompt = """
        Analyze this satellite image. Identify up to 5 most significant landmarks.
        Focus on: Buildings, Parking Lots, distinct features.

        For each object, provide:
        1. Name/Description.
        2. Pixel Coordinates [x, y] of its center (based on image resolution).
        3. Visual features.

        Output Format (Strict JSON List):
        [
            {"name": "Red Roof", "coordinates": [100, 200], "features": "red"}
        ]
        Response (JSON only):
        """

        try:
            response = self.vlm.call(image_path, prompt)

            objects = []
            if isinstance(response, str):
                cleaned = response.replace("```json", "").replace("```", "").strip()
                try:
                    objects = json.loads(cleaned)
                except json.JSONDecodeError:
                    logger.warning(f"[Rehearsal] JSON解析失败: {cleaned}")
                    return []
            elif isinstance(response, list):
                objects = response

            # [Phase 8 Core] 将像素坐标转换为经纬度
            valid_objects = []
            for obj in objects:
                # 检查数据完整性
                if 'coordinates' in obj and isinstance(obj['coordinates'], list) and len(obj['coordinates']) == 2:
                    pixel_coords = obj['coordinates']

                    # 构造临时列表调用转换器
                    temp_list = [{'coordinates': pixel_coords, 'type': 'temp'}]
                    # 调用转换器转为 Lat/Lon (格式: [lat, lon])
                    converted = self.converter.convert_pixel_coordinates_to_latlon(temp_list, image_path)

                    if converted and 'coordinates' in converted[0]:
                        # 覆盖像素坐标为 GPS 坐标
                        obj['coordinates'] = converted[0]['coordinates']
                        valid_objects.append(obj)
                    else:
                        logger.warning(f"[Rehearsal] 坐标转换失败: {obj.get('name')}")

            logger.info(f"[Rehearsal] 成功锁定 {len(valid_objects)} 个带坐标的地标")
            return valid_objects

        except Exception as e:
            logger.warning(f"[Rehearsal] 场景扫描失败: {e}")
            return []

    def generate_hypothetical_instructions(self, scene_objects: List[Dict]) -> List[str]:
        """
        [Step 2] 指令猜想
        """
        if not scene_objects:
            return []

        logger.info(f"[Rehearsal] 基于 {len(scene_objects)} 个地标生成猜想指令...")

        prompt = f"""
        Role: User Simulator.
        Task: Generate likely drone mission commands based on the detected objects.

        Detected Objects:
        {json.dumps(scene_objects, indent=2, ensure_ascii=False)}

        Requirements:
        1. Generate 1 distinct natural language command for EACH object.
        2. Use the format: "Check the [visual_feature] [name] on the [location]".
        3. Keep it simple and direct.
        4. Do NOT include altitude or speed.

        Example Output:
        ["Check the red roof building on the North", "Inspect the large parking lot in the Center"]

        Response (JSON List of strings only):
        """

        try:
            response = self.llm.call(prompt)
            if isinstance(response, str):
                cleaned = response.replace("```json", "").replace("```", "").strip()
                try:
                    instructions = json.loads(cleaned)
                    logger.info(f"[Rehearsal] 生成了 {len(instructions)} 条潜在指令")
                    return instructions
                except:
                    return []
            return response if isinstance(response, list) else []
        except Exception as e:
            logger.warning(f"[Rehearsal] 指令生成失败: {e}")
            return []

    def rehearse_and_memorize(self, image_path: str) -> Dict[str, Any]:
        """
        [Phase 10 Alignment] 虚拟演练主流程。
        升级：在存储前先进行'任务分解'，确保存入的 Key 与在线系统的 Key 一致。
        """
        stats = {
            'scanned': 0, 'dreamed': 0, 'memorized': 0,
            'actual_instructions': []
        }

        # 1. 扫描与定位
        scene_objects = self.analyze_scene(image_path)
        stats['scanned'] = len(scene_objects)
        if not scene_objects:
            logger.warning("[Rehearsal] 未识别到有效对象，终止演练")
            return stats

        # 2. 猜想指令
        raw_instructions = self.generate_hypothetical_instructions(scene_objects)
        stats['dreamed'] = len(raw_instructions)

        # 3. 虚拟演练 (Decompose -> Plan -> Memorize)
        logger.info(f"[Rehearsal] 开始处理 {len(raw_instructions)} 条猜想指令...")

        for raw_inst in raw_instructions:
            # >>> 关键变更：先调用分解器 >>>
            # 这确保了存入数据库的粒度和格式与在线系统完全一致
            subtasks = self.task_agent.decompose_instruction_only(raw_inst)

            for subtask in subtasks:
                instruction = subtask.get('text', '').strip()
                if not instruction: continue

                # 查重
                if self.memory.find_atomic_tasks_by_subtask(instruction):
                    continue

                # 规划 (基于分解后的原子指令)
                commands = self.planner.generate_subtask_plan(instruction, scene_objects)

                if commands:
                    # 存储
                    self.memory.save_subtask_execution(instruction, commands)
                    stats['memorized'] += 1
                    stats['actual_instructions'].append(instruction)
                    logger.info(f"  [Dream] 成功植入记忆: {instruction[:30]}...")
                else:
                    logger.warning(f"  [Fail] 规划失败: {instruction[:30]}...")

        return stats
