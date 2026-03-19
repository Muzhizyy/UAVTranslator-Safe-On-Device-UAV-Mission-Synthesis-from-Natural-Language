"""
增强版任务分解智能体 for UAV-MemTune

支持三层任务分解和记忆复用：
1. 任务层 (Mission Level): 完整任务指令
2. 子任务层 (Subtask Level): 区域级任务
3. 原子任务层 (Atomic Task Level): 具体航点任务
"""

import json
import os
import re
import pandas as pd
from typing import Dict, List, Tuple, Any, Optional
import logging

from agents.api_callers import APICallerFactory
from agents.enhanced_hierarchical_memory import EnhancedHierarchicalMemory
from core.exceptions import TaskError

logger = logging.getLogger(__name__)


class EnhancedTaskAgent:
    """
    增强版UAV任务分解智能体，支持三层任务分解和记忆复用
    """

    def __init__(self, config):
        self.config = config
        self.hierarchical_memory = EnhancedHierarchicalMemory(config)
        self.database_path = os.path.join(
            config.get('paths.data_dir', './data'),
            'tasks',
            'enhanced_task_database.csv'
        )
        self._init_database()

    def _init_database(self):
        """初始化增强任务数据库"""
        os.makedirs(os.path.dirname(self.database_path), exist_ok=True)

        if not os.path.exists(self.database_path):
            self.database = pd.DataFrame([], columns=[
                'task_id', 'instruction', 'task_pattern', 'mission_id',
                'total_subtasks', 'total_atomic_tasks', 'reuse_type',
                'subtask_reuse_rate', 'atomic_task_reuse_rate',
                'execution_count', 'success_rate', 'created_at', 'last_executed'
            ])
            self.database.to_csv(self.database_path, index=False)
        else:
            self.database = pd.read_csv(self.database_path, header=0)

    def decompose_task_hierarchical(self, instruction: str, detected_objects: List[Dict]) -> Dict[str, Any]:
        """
        使用三层层次结构分解任务

        Args:
            instruction: 用户任务指令
            detected_objects: 检测到的对象列表

        Returns:
            包含三层任务分解结果的字典
        """
        try:
            logger.info(f"开始三层任务分解: {instruction}")
            logger.info(f"检测到 {len(detected_objects)} 个对象")

            # 步骤1: 解析区域级指令
            task_structure = self.hierarchical_memory.parse_natural_language_instruction(instruction, detected_objects)

            # 步骤2: 分解为三层层次结构
            hierarchical_task = self.hierarchical_memory.decompose_to_hierarchy(task_structure)

            # 步骤3: 查找三层复用
            enhanced_hierarchical_task = self.hierarchical_memory.find_reusable_hierarchy(hierarchical_task)

            # 步骤4: 生成任务元数据
            task_metadata = self._generate_task_metadata(instruction, enhanced_hierarchical_task)

            # 步骤5: 存储任务信息
            self._save_task_info(task_metadata)

            # 组装最终结果
            result = {
                'task_id': task_metadata['task_id'],
                'instruction': instruction,
                'task_metadata': task_metadata,
                'hierarchical_task': enhanced_hierarchical_task,
                'decomposition_method': 'three_level_hierarchical',
                'reuse_available': enhanced_hierarchical_task.get('flight_plan_ready', False)
            }

            logger.info(f"三层任务分解完成: 任务ID {task_metadata['task_id']}")
            logger.info(f"复用统计: 子任务 {enhanced_hierarchical_task['reuse_statistics']['subtask_reuse_rate']:.2%}, "
                       f"原子任务 {enhanced_hierarchical_task['reuse_statistics']['atomic_task_reuse_rate']:.2%}")

            return result

        except Exception as e:
            logger.error(f"三层任务分解失败: {e}")
            raise TaskError(f"Three-level task decomposition failed: {e}")

    def _generate_task_metadata(self, instruction: str, hierarchical_task: Dict[str, Any]) -> Dict[str, Any]:
        """生成任务元数据"""
        mission_level = hierarchical_task['mission_level']
        reuse_stats = hierarchical_task['reuse_statistics']

        return {
            'task_id': mission_level['mission_id'],
            'instruction': instruction,
            'task_pattern': hierarchical_task['task_pattern'],
            'mission_id': mission_level['mission_id'],
            'total_subtasks': len(hierarchical_task['subtask_level']),
            'total_atomic_tasks': len(hierarchical_task['atomic_task_level']),
            'reuse_type': hierarchical_task.get('reuse_type', 'none'),
            'subtask_reuse_rate': reuse_stats['subtask_reuse_rate'],
            'atomic_task_reuse_rate': reuse_stats['atomic_task_reuse_rate'],
            'estimated_duration': mission_level['estimated_duration'],
            'complexity_score': mission_level['complexity_score'],
            'created_at': pd.Timestamp.now().isoformat()
        }

    def _save_task_info(self, task_metadata: Dict[str, Any]):
        """保存任务信息到数据库"""
        try:
            new_task = {
                'task_id': task_metadata['task_id'],
                'instruction': task_metadata['instruction'],
                'task_pattern': task_metadata['task_pattern'],
                'mission_id': task_metadata['mission_id'],
                'total_subtasks': task_metadata['total_subtasks'],
                'total_atomic_tasks': task_metadata['total_atomic_tasks'],
                'reuse_type': task_metadata.get('reuse_type', 'hierarchy_partial'),
                'subtask_reuse_rate': task_metadata['subtask_reuse_rate'],
                'atomic_task_reuse_rate': task_metadata['atomic_task_reuse_rate'],
                'execution_count': 1,
                'success_rate': 0.0,  # 执行成功后更新
                'created_at': task_metadata['created_at'],
                'last_executed': pd.Timestamp.now().isoformat()
            }

            # 检查是否已存在相同任务
            existing_mask = self.database['task_id'] == task_metadata['task_id']
            if existing_mask.any():
                # 更新现有任务
                self.database.loc[existing_mask, 'execution_count'] += 1
                self.database.loc[existing_mask, 'last_executed'] = pd.Timestamp.now().isoformat()
            else:
                # 添加新任务
                self.database = pd.concat([self.database, pd.DataFrame([new_task])],
                                       ignore_index=True)

            self.database.to_csv(self.database_path, index=False)
            logger.info(f"保存任务信息: {task_metadata['task_id']}")

        except Exception as e:
            logger.error(f"保存任务信息失败: {e}")

    def update_task_execution_result(self, task_id: str, execution_result: Dict):
        """更新任务执行结果"""
        try:
            # 更新任务级别的成功统计
            task_mask = self.database['task_id'] == task_id
            if task_mask.any():
                current_rate = self.database.loc[task_mask, 'success_rate'].iloc[0]
                current_count = self.database.loc[task_mask, 'execution_count'].iloc[0]

                # 计算新的成功率
                success = execution_result.get('success', False)
                new_rate = (current_rate * (current_count - 1) + (1.0 if success else 0.0)) / current_count

                self.database.loc[task_mask, 'success_rate'] = new_rate
                self.database.to_csv(self.database_path, index=False)
                logger.info(f"更新任务 {task_id} 成功率: {new_rate:.2f}")

        except Exception as e:
            logger.error(f"更新任务执行结果失败: {e}")

    def store_hierarchical_execution(self, hierarchical_task: Dict[str, Any], execution_result: Dict):
        """存储三层执行结果"""
        try:
            self.hierarchical_memory.store_hierarchical_execution(hierarchical_task, execution_result)
            logger.info("三层执行结果存储完成")
        except Exception as e:
            logger.error(f"存储三层执行结果失败: {e}")

    def get_task_statistics(self) -> Dict:
        """获取任务统计信息"""
        try:
            if len(self.database) == 0:
                return {}

            total_tasks = len(self.database)
            total_executions = self.database['execution_count'].sum()
            avg_success_rate = self.database['success_rate'].mean()
            avg_subtasks_per_task = self.database['total_subtasks'].mean()
            avg_atomic_tasks_per_task = self.database['total_atomic_tasks'].mean()

            return {
                'total_tasks': total_tasks,
                'total_executions': total_executions,
                'average_success_rate': avg_success_rate,
                'average_subtasks_per_task': avg_subtasks_per_task,
                'average_atomic_tasks_per_task': avg_atomic_tasks_per_task,
                'most_common_task_pattern': self.database['task_pattern'].mode().iloc[0] if not self.database.empty else None,
                'reuse_effectiveness': self._calculate_reuse_effectiveness()
            }
        except Exception as e:
            logger.error(f"获取任务统计失败: {e}")
            return {}

    def _calculate_reuse_effectiveness(self) -> Dict[str, float]:
        """计算复用效果"""
        try:
            if len(self.database) == 0:
                return {'mission_level_reuse_rate': 0.0, 'overall_reuse_efficiency': 0.0}

            # 任务级复用率
            mission_reused_tasks = self.database[self.database['reuse_type'] == 'mission_level']
            mission_level_reuse_rate = len(mission_reused_tasks) / len(self.database)

            # 整体复用效率（基于子任务和原子任务复用率）
            avg_subtask_reuse = self.database['subtask_reuse_rate'].mean()
            avg_atomic_task_reuse = self.database['atomic_task_reuse_rate'].mean()
            overall_reuse_efficiency = (avg_subtask_reuse + avg_atomic_task_reuse) / 2

            return {
                'mission_level_reuse_rate': mission_level_reuse_rate,
                'overall_reuse_efficiency': overall_reuse_efficiency,
                'average_subtask_reuse_rate': avg_subtask_reuse,
                'average_atomic_task_reuse_rate': avg_atomic_task_reuse
            }
        except Exception as e:
            logger.error(f"计算复用效果失败: {e}")
            return {'mission_level_reuse_rate': 0.0, 'overall_reuse_efficiency': 0.0}

    def get_hierarchical_memory_statistics(self) -> Dict:
        """获取三层记忆统计"""
        return self.hierarchical_memory.get_hierarchical_statistics()

    def clear_all_memory(self):
        """清空所有记忆数据"""
        try:
            # 清空任务数据库
            self.database = pd.DataFrame([], columns=[
                'task_id', 'instruction', 'task_pattern', 'mission_id',
                'total_subtasks', 'total_atomic_tasks', 'reuse_type',
                'subtask_reuse_rate', 'atomic_task_reuse_rate',
                'execution_count', 'success_rate', 'created_at', 'last_executed'
            ])
            self.database.to_csv(self.database_path, index=False)

            # 清空三层记忆
            self.hierarchical_memory.clear_all_memories()

            logger.info("所有记忆数据已清空")
        except Exception as e:
            logger.error(f"清空记忆数据失败: {e}")

    def get_mission_reuse_candidates(self, instruction: str) -> List[Dict]:
        """获取任务级复用候选"""
        try:
            # 创建临时任务结构用于匹配
            temp_task_structure = {
                'mission_id': '',
                'instruction': instruction,
                'task_pattern': 'unknown',
                'areas': [],
                'area_sequence': [],
                'total_waypoints': 0
            }

            # 模拟解析区域序列（简化实现）
            area_pattern = r'([A-Za-z0-9]+)区域'
            areas = re.findall(area_pattern, instruction)
            temp_task_structure['area_sequence'] = areas

            # 查找任务复用
            mission_reuse = self.hierarchical_memory._find_mission_reuse({
                'instruction': instruction,
                'area_sequence': areas
            })

            if mission_reuse['is_reusable']:
                return [mission_reuse]
            else:
                return []

        except Exception as e:
            logger.error(f"获取任务复用候选失败: {e}")
            return []

    def can_reuse_entire_mission(self, instruction: str) -> bool:
        """判断是否可以复用整个任务"""
        try:
            candidates = self.get_mission_reuse_candidates(instruction)
            return len(candidates) > 0 and candidates[0]['is_reusable']
        except Exception as e:
            logger.error(f"判断任务复用失败: {e}")
            return False

    def get_reusable_mission_flight_plan(self, instruction: str) -> Optional[str]:
        """获取可复用的完整任务飞行计划"""
        try:
            candidates = self.get_mission_reuse_candidates(instruction)
            if candidates and candidates[0]['is_reusable']:
                flight_plan = candidates[0]['flight_plan_full']
                # 检查飞行计划是否有效
                if flight_plan and isinstance(flight_plan, str) and len(flight_plan.strip()) > 10:
                    return flight_plan
            return None
        except Exception as e:
            logger.error(f"获取可复用飞行计划失败: {e}")
            return None

    def get_stored_hierarchical_task(self, instruction: str) -> Optional[Dict]:
        """获取存储的分层任务结构"""
        try:
            candidates = self.get_mission_reuse_candidates(instruction)
            if candidates and candidates[0]['is_reusable']:
                # 从数据库中获取完整的分层任务结构
                mission_id = candidates[0]['mission_id']

                # 获取任务级信息
                missions_db = self.hierarchical_memory.missions_db
                mission_row = missions_db[missions_db['mission_id'] == mission_id]

                if mission_row.empty:
                    return None

                mission_data = mission_row.iloc[0].to_dict()

                # 解析存储的任务信息，重建完整的分层结构
                return {
                    'mission_level': {
                        'mission_id': mission_data['mission_id'],
                        'instruction': mission_data['instruction'],
                        'subtask_sequence': mission_data.get('subtask_sequence', '').split('→') if mission_data.get('subtask_sequence') else [],
                        'total_subtasks': len(mission_data.get('subtask_sequence', '').split('→')) if mission_data.get('subtask_sequence') else 0,
                        'total_atomic_tasks': mission_data.get('total_atomic_tasks', 0),
                        'estimated_duration': 30,  # 默认值
                        'complexity_score': 10.0,  # 默认值
                        'is_reused': True,
                        'reuse_info': candidates[0],
                        'flight_plan_ready': True,
                        'complete_flight_plan': mission_data['flight_plan_full']
                    },
                    'subtask_level': [],  # 任务级复用时不需要详细信息
                    'atomic_task_level': [],  # 任务级复用时不需要详细信息
                    'reuse_type': 'mission_level',
                    'reuse_statistics': {
                        'subtask_reuse_rate': 1.0,
                        'atomic_task_reuse_rate': 1.0,
                        'reused_subtasks_count': 0,
                        'reused_atomic_tasks_count': 0
                    },
                    'instruction': instruction,
                    'flight_plan_ready': True,
                    'complete_flight_plan': mission_data['flight_plan_full']
                }

            return None
        except Exception as e:
            logger.error(f"获取存储的分层任务失败: {e}")
            return None

    def _generate_task_id(self, instruction: str) -> str:
        """生成任务ID"""
        try:
            import hashlib
            import time

            # 基于指令内容和当前时间戳生成唯一ID
            content = f"{instruction}_{time.time()}"
            hash_object = hashlib.md5(content.encode())
            return hash_object.hexdigest()[:12]
        except Exception as e:
            logger.error(f"生成任务ID失败: {e}")

    def decompose_instruction_only(self, instruction: str) -> List[Dict]:
        """
        [Phase 1 New Interface]
        仅执行纯文本的任务分解。

        功能：
        1. 接收用户的长指令。
        2. 调用 LLM 将其切分为子任务列表。
        3. 绝对不调用 VLM，不查坐标。
        """
        try:
            logger.info(f"正在进行纯文本任务分解: {instruction}")

            # --- 优化后的 Prompt ---
            prompt = f"""
            Role: Professional UAV Mission Planning Assistant.
            Task: Decompose the User Instruction into a sequence of atomic subtasks.

            User Instruction: "{instruction}"

            Guidelines:
            1. **Action Focus**: Each subtask MUST contain a verb (e.g., check, fly, scan).
            2. **Parameter Extraction**: If the instruction starts with conditions like "At 100m height" or "With speed 5m/s", EXTRACT them into `params`, DO NOT make them the `text` of the task.
            3. **Atomic Split**: Split long sentences (e.g., "then", "after") into separate JSON objects.
            4. **No Vision/Code**: DO NOT simulate coordinates or generate Python code.

            Example 1:
            Input: "At 100m, check the North area."
            Output: [{{"index": 1, "text": "check the North area", "intent": "inspection", "params": {{"altitude": 100}}}}]
            (BAD Output: [{{"text": "At 100m"}}, ...])

            Example 2:
            Input: "Fly to A, then check B."
            Output: [
                {{"index": 1, "text": "Fly to A", "intent": "move", "params": {{}}}},
                {{"index": 2, "text": "check B", "intent": "inspection", "params": {{}}}}
            ]

            Output Format (Strict JSON List):
            [
                {{
                    "index": 1,
                    "text": "core action description here",
                    "intent": "inspection/move/etc",
                    "params": {{"altitude": 100, "speed": 5}}
                }}
            ]

            Response (JSON only):
            """
            # ---------------------------------------------

            # 调用 LLM API (复用现有的 api_callers 逻辑)
            api_key = self.config.get_api_key('dashscope')
            model = self.config.get_model_version('text')

            # 获取 Text API 实例
            text_api = APICallerFactory.get_text_api(api_key, model)

            # 执行调用
            response = text_api.call(prompt)

            # 清洗和解析 JSON
            if isinstance(response, str):
                # 移除可能的 Markdown 标记 (```json ... ```)
                cleaned = response.replace("```json", "").replace("```", "").strip()
                try:
                    subtasks = json.loads(cleaned)
                    logger.info(f"[Success] 分解成功: 获得 {len(subtasks)} 个子任务")
                    return subtasks
                except json.JSONDecodeError:
                    logger.error(f"JSON解析失败，原始响应: {cleaned}")
                    # 降级策略：如果解析失败，把整句话当成一个任务返回，保证流程不断
                    return [{"index": 1, "text": instruction, "params": {}}]

            # 如果 API 直接返回了 List 或 Dict
            return response if isinstance(response, list) else [response]

        except Exception as e:
            logger.error(f"纯文本分解失败: {e}")
            # 终极兜底：原样返回
            return [{"index": 1, "text": instruction, "params": {}}]
