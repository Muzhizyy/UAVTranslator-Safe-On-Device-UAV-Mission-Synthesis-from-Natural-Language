#!/usr/bin/env python3
"""
智能语义理解模块
基于LLM的指令语义解析，支持任意复杂指令的理解
"""

import json
import logging
import re
from typing import Dict, List, Any, Optional
from agents.api_callers import APICallerFactory

logger = logging.getLogger(__name__)

class IntelligentSemanticUnderstanding:
    """智能语义理解系统"""

    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.llm_api = None
        self._initialize_llm()

    def _initialize_llm(self) -> None:
        """初始化LLM API"""
        try:
            api_key = self.config.get_api_key('dashscope')
            model_version = self.config.get_model_version('text')
            self.llm_api = APICallerFactory.get_text_api(api_key, model_version)
            logger.info("智能语义理解模块LLM初始化成功")
        except Exception as e:
            logger.error(f"智能语义理解模块LLM初始化失败: {e}")
            raise RuntimeError(f"LLM初始化失败: {e}")

    def understand_instruction(self, instruction: str) -> Dict[str, Any]:
        """
        完全理解无人机飞行指令的语义

        Args:
            instruction: 用户输入的飞行指令

        Returns:
            包含完整语义理解的字典
        """
        try:
            logger.info(f"开始智能语义理解: {instruction}")

            # 调用LLM进行语义理解
            semantic_result = self._call_llm_for_understanding(instruction)

            # 后处理和验证
            processed_result = self._process_semantic_result(semantic_result)

            # 生成语义指纹用于快速匹配
            semantic_fingerprint = self._generate_semantic_fingerprint(processed_result)
            processed_result['semantic_fingerprint'] = semantic_fingerprint

            # 提取关键特征
            features = self._extract_key_features(processed_result)
            processed_result['extracted_features'] = features

            logger.info(f"语义理解完成，识别到 {len(processed_result.get('objects_to_detect', []))} 个对象")
            return processed_result

        except Exception as e:
            logger.error(f"语义理解失败: {e}")
            raise RuntimeError(f"语义理解失败: {e}")

    def _call_llm_for_understanding(self, instruction: str) -> Dict[str, Any]:
        """调用LLM进行指令语义理解"""

        prompt = f"""
        分析以下无人机飞行指令，准确理解需要检测的对象数量和类型。

        指令: "{instruction}"

        请特别注意：
        1. 如果指令包含"all"、"every"、"each"等词，表示需要检测该类型的所有对象
        2. 如果对象是复数形式（如"buildings"、"cars"、"roads"），通常表示多个对象
        3. 不要限制检测数量，应该检测图像中所有符合描述的对象
        4. 如果没有明确数量限制，应该检测所有可见的相关对象

        分析示例：
        - "check all the buildings" → 检测所有建筑物（数量意图：all）
        - "inspect buildings" → 检测所有建筑物（复数表示多个）
        - "fly over roads" → 检测所有道路
        - "check the building" → 检测单个建筑物（单数）

        请返回JSON格式，准确反映检测对象的数量意图：
        {{
            "objects_to_detect": [
                {{
                    "description": "对象的完整描述",
                    "quantity_intent": "single/multiple/all/unlimited",
                    "properties": {{
                        "type": "对象类型（房子、工厂、道路、农田、车辆等）",
                        "color": "颜色（如：红色、绿色、蓝色等，如无则为null）",
                        "size": "大小特征（最大、最小、中等、大、小等，如无则为null）",
                        "shape": "形状特征（圆形、方形、矩形等，如无则为null）",
                        "quantity": "数量描述（所有、三个、第一个、最后一个等）",
                        "location_hint": "位置提示（起点、终点、周围、中心等）",
                        "spatial_relationship": "空间关系（在A和B之间、从A到B、围绕A等）"
                    }},
                    "flight_action": "建议的飞行动作（环绕、跟随、盘旋、掠过、悬停等）",
                    "importance": "重要程度（high/medium/low）"
                }}
            ],
            "mission_intent": {{
                "primary_goal": "主要目标（观察、检查、巡逻、搜索等）",
                "flight_mode": "飞行模式偏好（详细、快速、精确等）",
                "altitude_preference": "高度偏好（高、中、低、具体数值）",
                "speed_preference": "速度偏好（快、中、慢、精确）"
            }},
            "complexity_level": "任务复杂度（simple/medium/complex）"
        }}

        示例分析：

        指令: "检查最大的红色房子"
        输出: {{
            "objects_to_detect": [
                {{
                    "description": "最大的红色房子",
                    "properties": {{
                        "type": "房子",
                        "color": "红色",
                        "size": "最大",
                        "shape": null,
                        "quantity": "一个",
                        "location_hint": null,
                        "spatial_relationship": null
                    }},
                    "flight_action": "环绕观察",
                    "importance": "high"
                }}
            ],
            "mission_intent": {{
                "primary_goal": "检查",
                "flight_mode": "精确",
                "altitude_preference": "中等",
                "speed_preference": "慢"
            }},
            "complexity_level": "simple"
        }}

        指令: "从绿色工厂飞到蓝色农田，然后巡视周围的道路"
        输出: {{
            "objects_to_detect": [
                {{
                    "description": "绿色工厂",
                    "properties": {{
                        "type": "工厂",
                        "color": "绿色",
                        "size": null,
                        "shape": null,
                        "quantity": "一个",
                        "location_hint": "起点",
                        "spatial_relationship": "从绿色工厂飞到蓝色农田"
                    }},
                    "flight_action": "起飞点",
                    "importance": "high"
                }},
                {{
                    "description": "蓝色农田",
                    "properties": {{
                        "type": "农田",
                        "color": "蓝色",
                        "size": null,
                        "shape": null,
                        "quantity": "一个",
                        "location_hint": "中间点",
                        "spatial_relationship": "从绿色工厂飞到蓝色农田"
                    }},
                    "flight_action": "飞越点",
                    "importance": "high"
                }},
                {{
                    "description": "周围的道路",
                    "properties": {{
                        "type": "道路",
                        "color": null,
                        "size": null,
                        "shape": null,
                        "quantity": "所有",
                        "location_hint": "周围区域",
                        "spatial_relationship": "巡视周围"
                    }},
                    "flight_action": "跟随飞行",
                    "importance": "medium"
                }}
            ],
            "mission_intent": {{
                "primary_goal": "巡视",
                "flight_mode": "详细",
                "altitude_preference": "中等",
                "speed_preference": "中等"
            }},
            "complexity_level": "complex"
        }}

        指令: "检查比红色房子小的所有蓝色建筑物"
        输出: {{
            "objects_to_detect": [
                {{
                    "description": "红色房子",
                    "properties": {{
                        "type": "房子",
                        "color": "红色",
                        "size": null,
                        "shape": null,
                        "quantity": "一个",
                        "location_hint": "参考对象",
                        "spatial_relationship": "比较基准"
                    }},
                    "flight_action": "参考点",
                    "importance": "medium"
                }},
                {{
                    "description": "所有蓝色建筑物",
                    "properties": {{
                        "type": "建筑物",
                        "color": "蓝色",
                        "size": "比红色房子小",
                        "shape": null,
                        "quantity": "所有",
                        "location_hint": null,
                        "spatial_relationship": "大小比较"
                    }},
                    "flight_action": "环绕检查",
                    "importance": "high"
                }}
            ],
            "mission_intent": {{
                "primary_goal": "检查",
                "flight_mode": "精确",
                "altitude_preference": "低空",
                "speed_preference": "慢"
            }},
            "complexity_level": "complex"
        }}

        请只返回JSON，不要任何解释或额外文字。
        """

        try:
            response = self.llm_api.call(prompt)

            # 尝试解析JSON
            if isinstance(response, str):
                # 清理响应，移除可能的markdown格式
                cleaned_response = response.strip()
                if cleaned_response.startswith('```json'):
                    cleaned_response = cleaned_response[7:]
                if cleaned_response.endswith('```'):
                    cleaned_response = cleaned_response[:-3]
                cleaned_response = cleaned_response.strip()

                return json.loads(cleaned_response)
            else:
                return response

        except json.JSONDecodeError as e:
            logger.error(f"LLM响应JSON解析失败: {e}, 响应内容: {response}")
            # 尝试提取JSON部分
            return self._extract_json_from_response(response)
        except Exception as e:
            logger.error(f"LLM调用失败: {e}")
            raise RuntimeError(f"LLM语义理解调用失败: {e}")

    def _extract_json_from_response(self, response: str) -> Dict[str, Any]:
        """从响应中提取JSON内容"""
        try:
            # 查找JSON对象
            json_match = re.search(r'\{.*\}', response, re.DOTALL)
            if json_match:
                json_str = json_match.group()
                return json.loads(json_str)
            else:
                raise RuntimeError("无法从响应中提取有效的JSON")
        except Exception as e:
            logger.error(f"JSON提取失败: {e}")
            raise RuntimeError(f"语义理解失败，无法解析LLM响应: {e}")

    def _process_semantic_result(self, semantic_result: Dict[str, Any]) -> Dict[str, Any]:
        """处理和验证语义理解结果"""

        # 确保必要的字段存在
        if 'objects_to_detect' not in semantic_result:
            semantic_result['objects_to_detect'] = []

        if 'mission_intent' not in semantic_result:
            semantic_result['mission_intent'] = {
                'primary_goal': '观察',
                'flight_mode': '标准',
                'altitude_preference': '中等',
                'speed_preference': '中等'
            }

        if 'complexity_level' not in semantic_result:
            semantic_result['complexity_level'] = 'medium'

        # 验证对象列表
        processed_objects = []
        for obj in semantic_result.get('objects_to_detect', []):
            if not isinstance(obj, dict):
                continue

            # 确保必要属性
            if 'description' not in obj:
                obj['description'] = '未知对象'

            if 'properties' not in obj:
                obj['properties'] = {}

            properties = obj['properties']

            # 设置默认值
            properties.setdefault('type', '未知')
            properties.setdefault('color', None)
            properties.setdefault('size', None)
            properties.setdefault('shape', None)
            properties.setdefault('quantity', '一个')
            properties.setdefault('location_hint', None)
            properties.setdefault('spatial_relationship', None)

            obj.setdefault('flight_action', '观察')
            obj.setdefault('importance', 'medium')

            processed_objects.append(obj)

        semantic_result['objects_to_detect'] = processed_objects

        # 添加处理时间戳
        import datetime
        semantic_result['processed_at'] = datetime.datetime.now().isoformat()

        return semantic_result

    def _generate_semantic_fingerprint(self, semantic_result: Dict[str, Any]) -> str:
        """生成语义指纹用于快速匹配"""
        try:
            objects = semantic_result.get('objects_to_detect', [])
            intent = semantic_result.get('mission_intent', {})

            # 提取关键特征
            object_types = [obj['properties'].get('type', '未知') for obj in objects]
            colors = [obj['properties'].get('color') for obj in objects if obj['properties'].get('color')]
            sizes = [obj['properties'].get('size') for obj in objects if obj['properties'].get('size')]
            primary_goal = intent.get('primary_goal', '观察')

            # 生成指纹
            fingerprint_parts = [
                primary_goal,
                '|'.join(sorted(set(object_types))),
                '|'.join(sorted(set(colors))) if colors else 'nocolor',
                '|'.join(sorted(set(sizes))) if sizes else 'nosize',
                str(len(objects))
            ]

            return '#'.join(fingerprint_parts)

        except Exception as e:
            logger.error(f"语义指纹生成失败: {e}")
            # 返回基础指纹
            return f"basic_fingerprint_{hash(str(semantic_result)) % 10000}"

    def _extract_key_features(self, semantic_result: Dict[str, Any]) -> Dict[str, Any]:
        """提取关键特征用于记忆匹配"""
        try:
            objects = semantic_result.get('objects_to_detect', [])
            intent = semantic_result.get('mission_intent', {})

            features = {
                'object_count': len(objects),
                'has_colors': any(obj['properties'].get('color') for obj in objects),
                'has_sizes': any(obj['properties'].get('size') for obj in objects),
                'has_spatial_relationships': any(obj['properties'].get('spatial_relationship') for obj in objects),
                'primary_goal': intent.get('primary_goal', '观察'),
                'complexity_level': semantic_result.get('complexity_level', 'medium'),
                'object_types': list(set(obj['properties'].get('type', '未知') for obj in objects)),
                'dominant_action': self._get_dominant_action(objects),
                'has_quantifiers': any(obj['properties'].get('quantity') not in ['一个', None] for obj in objects)
            }

            return features

        except Exception as e:
            logger.error(f"特征提取失败: {e}")
            return {'error': str(e)}

    def _get_dominant_action(self, objects: List[Dict]) -> str:
        """获取主导的飞行动作"""
        actions = [obj.get('flight_action', '观察') for obj in objects]
        if not actions:
            return '观察'

        # 统计动作频率
        action_counts = {}
        for action in actions:
            action_counts[action] = action_counts.get(action, 0) + 1

        # 返回最常见的动作
        return max(action_counts, key=action_counts.get)

    def compare_semantic_similarity(self, current_understanding: Dict, stored_understanding: Dict) -> float:
        """
        比较两个语义理解的相似度

        Args:
            current_understanding: 当前的语义理解
            stored_understanding: 存储的语义理解

        Returns:
            相似度分数 (0-1)
        """
        try:
            # 使用语义指纹进行快速比较
            current_fingerprint = current_understanding.get('semantic_fingerprint', '')
            stored_fingerprint = stored_understanding.get('semantic_fingerprint', '')

            if current_fingerprint == stored_fingerprint:
                return 1.0

            # 使用特征进行详细比较
            current_features = current_understanding.get('extracted_features', {})
            stored_features = stored_understanding.get('extracted_features', {})

            similarity = self._calculate_feature_similarity(current_features, stored_features)

            # 如果相似度较高，使用LLM进行精确比较
            if similarity > 0.6:
                llm_similarity = self._llm_semantic_comparison(current_understanding, stored_understanding)
                # 加权平均
                return similarity * 0.3 + llm_similarity * 0.7

            return similarity

        except Exception as e:
            logger.error(f"语义相似度比较失败: {e}")
            return 0.0

    def _calculate_feature_similarity(self, features1: Dict, features2: Dict) -> float:
        """计算特征相似度"""
        try:
            similarity_scores = []

            # 对象数量相似度
            count1 = features1.get('object_count', 0)
            count2 = features2.get('object_count', 0)
            count_similarity = 1.0 - abs(count1 - count2) / max(count1, count2, 1)
            similarity_scores.append(count_similarity)

            # 对象类型相似度
            types1 = set(features1.get('object_types', []))
            types2 = set(features2.get('object_types', []))
            if types1 or types2:
                type_similarity = len(types1 & types2) / len(types1 | types2)
                similarity_scores.append(type_similarity)

            # 主要目标相似度
            goal1 = features1.get('primary_goal', '')
            goal2 = features2.get('primary_goal', '')
            goal_similarity = 1.0 if goal1 == goal2 else 0.0
            similarity_scores.append(goal_similarity)

            # 复杂度相似度
            complexity1 = features1.get('complexity_level', 'medium')
            complexity2 = features2.get('complexity_level', 'medium')
            complexity_similarity = 1.0 if complexity1 == complexity2 else 0.5
            similarity_scores.append(complexity_similarity)

            return sum(similarity_scores) / len(similarity_scores)

        except Exception as e:
            logger.error(f"特征相似度计算失败: {e}")
            return 0.0

    def _llm_semantic_comparison(self, understanding1: Dict, understanding2: Dict) -> float:
        """使用LLM进行精确的语义比较"""
        try:
            prompt = f"""
            请比较以下两个无人机任务的语义相似度，返回0-1之间的相似度分数：

            任务A: {json.dumps(understanding1, ensure_ascii=False, indent=2)}
            任务B: {json.dumps(understanding2, ensure_ascii=False, indent=2)}

            请从以下维度评估相似度：
            1. 目标对象的相似性
            2. 任务意图的相似性
            3. 空间关系的相似性
            4. 整体复杂度的相似性

            返回JSON格式：{{"similarity_score": 0.85, "reason": "相似的原因"}}

            只返回JSON，不要其他文字。
            """

            response = self.llm_api.call(prompt)

            if isinstance(response, str):
                cleaned_response = response.strip()
                if cleaned_response.startswith('```json'):
                    cleaned_response = cleaned_response[7:]
                if cleaned_response.endswith('```'):
                    cleaned_response = cleaned_response[:-3]
                cleaned_response = cleaned_response.strip()

                result = json.loads(cleaned_response)
                return float(result.get('similarity_score', 0.0))

            return float(response.get('similarity_score', 0.0))

        except Exception as e:
            logger.error(f"LLM语义比较失败: {e}")
            return 0.0