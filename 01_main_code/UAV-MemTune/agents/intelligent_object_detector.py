#!/usr/bin/env python3
"""
智能对象检测模块
基于语义理解的动态对象检测系统，完全消除硬编码
"""

import json
import logging
import os
from typing import Dict, List, Any, Optional
from agents.api_callers import APICallerFactory
from agents.intelligent_semantic_understanding import IntelligentSemanticUnderstanding
from utils.coordinate_converter import CoordinateConverter
from utils.vision_parsers import parse_inv_from_text
from utils.llm_json import safe_json_loads

logger = logging.getLogger(__name__)

class IntelligentObjectDetector:
    """智能对象检测系统"""

    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.semantic_understanding = IntelligentSemanticUnderstanding(config)
        self.vision_api = None
        self._initialize_vision_api()
        # 初始化坐标转换器
        self.coordinate_converter = CoordinateConverter()
        # 设置默认图片路径
        self.image_dir = self.config.get('paths.default_image', None)
        self.last_image_path = None

    def _initialize_vision_api(self) -> None:
        """初始化视觉API"""
        try:
            api_key = self.config.get_api_key('dashscope')
            model_version = self.config.get_model_version('vision')
            self.vision_api = APICallerFactory.get_vision_api(api_key, model_version)
            logger.info("智能对象检测视觉API初始化成功")
        except Exception as e:
            logger.error(f"智能对象检测视觉API初始化失败: {e}")
            raise RuntimeError(f"视觉API初始化失败: {e}")

    def detect_objects_intelligently(self, instruction: str, image_path: str = None) -> Dict[str, Any]:
        """
        智能检测指令中描述的对象

        Args:
            instruction: 用户输入的飞行指令
            image_path: 自定义图片路径（可选，默认为None则使用默认图片）

        Returns:
            包含检测结果的字典
        """
        try:
            logger.info(f"开始智能对象检测: {instruction}")

            # 1. 语义理解
            semantic_understanding = self.semantic_understanding.understand_instruction(instruction)

            # 2. 动态生成VLM提示词
            vlm_prompt = self._generate_dynamic_vlm_prompt(semantic_understanding)

            # 3. 执行视觉检测
            detection_results = self._execute_vision_detection(vlm_prompt, image_path)

            # 4. 智能匹配检测结果与期望对象
            matched_objects = self._match_detection_with_expectations(
                semantic_understanding, detection_results
            )

            # 5. 生成检测报告
            detection_report = self._generate_detection_report(
                semantic_understanding, matched_objects, detection_results
            )

            logger.info(f"智能对象检测完成，成功检测到 {len(matched_objects)} 个对象")
            return detection_report

        except Exception as e:
            logger.error(f"智能对象检测失败: {e}")
            raise RuntimeError(f"智能对象检测失败: {e}")

    def _create_empty_match_result(self) -> List[Dict[str, Any]]:
        """创建空的匹配结果"""
        return [{
            'expected_description': '未知对象',
            'expected_properties': {},
            'detected_object': None,
            'match_quality': {'overall_score': 0.0, 'details': '系统错误'},
            'is_successful': False,
            'recommended_action': '观察',
            'suggestion': '系统发生错误，请检查配置'
        }]

    def _generate_dynamic_vlm_prompt(self, semantic_understanding: Dict[str, Any]) -> str:
        """基于语义理解动态生成VLM提示词"""

        objects_to_detect = semantic_understanding.get('objects_to_detect', [])
        mission_intent = semantic_understanding.get('mission_intent', {})

        # 为每个对象生成具体的检测描述
        detection_instructions = []
        for i, obj in enumerate(objects_to_detect):
            desc = obj['description']
            properties = obj['properties']
            quantity_intent = obj.get('quantity_intent', 'multiple')

            # 根据数量意图构建检测描述
            if quantity_intent in ['all', 'multiple', 'unlimited']:
                detection_desc = f"检测图像中所有的{desc}"
            else:
                detection_desc = f"检测{desc}"

            # 添加属性描述
            if properties.get('color'):
                detection_desc += f"\n  - 颜色特征：{properties['color']}"
            if properties.get('size'):
                detection_desc += f"\n  - 大小特征：{properties['size']}"
            if properties.get('shape'):
                detection_desc += f"\n  - 形状特征：{properties['shape']}"
            if properties.get('location_hint'):
                detection_desc += f"\n  - 位置提示：{properties['location_hint']}"

            detection_instructions.append(detection_desc)

        # 构建完整的VLM提示词
        prompt = f"""
        你是一个资深的卫星图像分析专家。这是一张城市或区域的卫星图像，可能这张图片的分辨率有些低，但是还是请仔细检测以下对象：

        检测任务清单：
        {chr(10).join(detection_instructions)}

        **重要说明**：
        1. 注意，一定要从一个卫星的视角分析，也就是高空俯视图
        2. 请检测图像中**所有**符合描述的对象，不要限制数量
        3. 即使检测到很多对象，也请全部列出来
        4. 优先保证检测的完整性，不要遗漏任何符合条件的对象
        5. 如果某种类型的对象有多个，请全部检测并标记

        检测要求和标准：
        1. 仔细识别每个对象的准确位置和特征
        2. 确保检测结果的完整性和准确性
        3. 不要人为限制检测对象的数量
        4. 对于指定颜色的对象，请确认颜色特征是否匹配
        5. 对于指定大小的对象（如"最大"、"最小"），请在图像中找到符合描述的对象

        请返回JSON格式的检测结果：
        {{
            "detected_objects": [
                {{
                    "index": 1,
                    "matched_description": "匹配的对象描述",
                    "object_type": "对象类型",
                    "coordinates": [x, y],
                    "confidence": 0.95,
                    "visual_attributes": {{
                        "observed_color": "实际观察到的颜色",
                        "observed_size": "相对大小描述（大/中/小）",
                        "observed_shape": "形状描述",
                        "distinctive_features": "显著特征描述"
                    }},
                    "location_context": "在图像中的位置描述",
                    "matches_expectation": true
                }}
                // 可以包含任意数量的对象，不要限制
            ],
            "detection_summary": {{
                "total_objects_found": 实际检测到的对象总数,
                "high_confidence_detections": 高置信度检测数量,
                "uncertain_detections": 不确定检测数量,
                "coverage_description": "检测覆盖范围描述"
            }}
        }}

        重要：请包含所有检测到的对象，不要人为限制数量。确保检测的完整性和准确性。
        只返回JSON，不要其他文字或解释。
        """

        # 输出完整的Prompt用于调试
        print("\n" + "="*80)
        print("🔍 给VLM的完整Prompt:")
        print("="*80)
        print(prompt)
        print("="*80)
        print("\n")

        return prompt

    def detect_objects_targeted(self, detection_queries: List[Dict[str, Any]], image_path: str = None) -> Dict[str, Any]:
        """
        Targeted VLM detection based on detection_queries, returns inv.
        """
        if detection_queries is None:
            detection_queries = []

        prompt = f"""
        You are a remote-sensing analyst.

        Task:
        Detect objects in the satellite image according to the queries.

        Detection Queries (JSON):
        {json.dumps(detection_queries, ensure_ascii=False)}

        Requirements:
        1. Output MUST be strict JSON. No markdown. No extra text.
        2. Use schema_version = "inv".
        3. Each object must include: id, type, bbox_xyxy, center_xy, confidence, attributes{{color, shape}}.

        Return JSON only.
        """

        # select image
        selected_image_path = image_path
        if not selected_image_path:
            if self.image_dir and os.path.exists(self.image_dir):
                selected_image_path = self.image_dir
            else:
                images_dir = self.config.get('paths.images_dir', './data/images')
                if os.path.exists(images_dir):
                    sample_images = [f for f in os.listdir(images_dir) if f.lower().endswith(('.jpg', '.png', '.jpeg'))]
                    if sample_images:
                        selected_image_path = os.path.join(images_dir, sample_images[0])

        if not selected_image_path or not os.path.exists(selected_image_path):
            raise FileNotFoundError("No valid image found for detection")

        self.last_image_path = selected_image_path
        response = self.vision_api.call(selected_image_path, prompt)
        if isinstance(response, dict):
            inv = response
        elif isinstance(response, str):
            parsed = safe_json_loads(response)
            if isinstance(parsed, dict):
                inv = parsed
            elif isinstance(parsed, list):
                inv = {"schema_version": "inv", "objects": parsed}
            else:
                inv = {"schema_version": "inv", "objects": []}
        elif isinstance(response, list):
            inv = {"schema_version": "inv", "objects": response}
        else:
            inv = {"schema_version": "inv", "objects": []}

        if isinstance(inv, dict):
            inv.setdefault("schema_version", "inv")
            if not any(key in inv for key in ("objects", "detected_objects", "detections")):
                inv.setdefault("objects", [])
        else:
            inv = {"schema_version": "inv", "objects": []}

        return parse_inv_from_text(json.dumps(inv, ensure_ascii=False))

    def _execute_vision_detection(self, vlm_prompt: str, custom_image_path: str = None) -> Dict[str, Any]:
        """执行视觉检测，支持自定义图片路径"""

        try:
            # 选择图片路径：优先使用自定义路径，否则使用默认路径
            if custom_image_path and os.path.exists(custom_image_path):
                selected_image_path = custom_image_path
                logger.info(f"[IntelligentObjectDetector] 使用自定义图片路径: {custom_image_path}")
            elif self.image_dir and os.path.exists(self.image_dir):
                selected_image_path = self.image_dir
                logger.info(f"[IntelligentObjectDetector] 使用默认图片路径: {self.image_dir}")
            else:
                # 兼容原有的目录选择逻辑
                images_dir = self.config.get('paths.images_dir', './data/images')
                if not os.path.exists(images_dir):
                    raise FileNotFoundError(f"图像目录不存在: '{images_dir}'")

                sample_images = [f for f in os.listdir(images_dir) if f.endswith(('.jpg', '.png', '.jpeg'))]
                if not sample_images:
                    raise FileNotFoundError(f"在图像目录 '{images_dir}' 中未找到图像文件")

                selected_image_path = os.path.join(images_dir, sample_images[0])
                logger.info(f"[IntelligentObjectDetector] 使用目录中的第一张图片: {selected_image_path}")

            logger.info(f"使用图像进行检测: {selected_image_path}")

            # 调用视觉API
            response = self.vision_api.call(selected_image_path, vlm_prompt)
            logger.info(f"VLM API响应类型: {type(response)}")
            if response:
                logger.info(f"VLM API响应长度: {len(str(response))}")
                logger.info(f"VLM API字符串响应前100字符: {str(response)[:100]}")
                # 输出完整原始响应用于调试
                print("\n" + "="*60)
                print("🔍 VLM原始回复:")
                print("="*60)
                print(response)
                print("="*60)
                print("\n")

            # 检查响应是否为None
            if response is None:
                logger.error("VLM API返回None响应")
                return {
                    "detected_objects": [],
                    "detection_summary": {
                        "total_objects_found": 0,
                        "high_confidence_detections": 0,
                        "uncertain_detections": 0,
                        "missing_objects": ["API调用失败"]
                    }
                }

            # 解析响应
            if isinstance(response, str):
                logger.info(f"VLM API字符串响应前100字符: {response[:100]}")
                cleaned_response = response.strip()
                if cleaned_response.startswith('```json'):
                    cleaned_response = cleaned_response[7:]
                if cleaned_response.endswith('```'):
                    cleaned_response = cleaned_response[:-3]
                cleaned_response = cleaned_response.strip()

                try:
                    parsed_response = json.loads(cleaned_response)
                    logger.info("VLM响应JSON解析成功")

                    # 转换像素坐标为地理坐标
                    parsed_response = self._convert_coordinates_to_geographic(parsed_response, selected_image_path)

                    return parsed_response
                except json.JSONDecodeError as e:
                    logger.error(f"VLM响应JSON解析失败: {e}")
                    logger.error(f"原始响应: {cleaned_response}")
                    # 尝试提取JSON
                    return self._extract_json_from_vision_response(response)
            else:
                logger.info("VLM API返回非字符串响应，直接返回")
                return response

        except json.JSONDecodeError as e:
            logger.error(f"VLM响应JSON解析失败: {e}")
            # 尝试提取JSON
            return self._extract_json_from_vision_response(response)
        except Exception as e:
            logger.error(f"视觉检测执行失败: {e}")
            # 返回默认失败结果而不是抛出异常
            return {
                "detected_objects": [],
                "detection_summary": {
                    "total_objects_found": 0,
                    "high_confidence_detections": 0,
                    "uncertain_detections": 0,
                    "missing_objects": ["检测执行失败"]
                }
            }

    def _extract_json_from_vision_response(self, response: str) -> Dict[str, Any]:
        """从VLM响应中提取JSON"""
        try:
            import re
            json_match = re.search(r'\{.*\}', response, re.DOTALL)
            if json_match:
                json_str = json_match.group()
                return json.loads(json_str)
            else:
                raise RuntimeError("无法从VLM响应中提取有效的JSON")
        except Exception as e:
            logger.error(f"VLM JSON提取失败: {e}")
            raise RuntimeError(f"视觉检测失败，无法解析VLM响应: {e}")

    def _match_detection_with_expectations(
        self, semantic_understanding: Dict, detection_results: Dict
    ) -> List[Dict[str, Any]]:
        """智能匹配检测结果与期望对象"""

        try:
            # 安全获取语义理解结果
            if not semantic_understanding:
                logger.error("语义理解结果为空")
                return self._create_empty_match_result()

            expected_objects = semantic_understanding.get('objects_to_detect', [])

            # 安全获取检测结果
            if not detection_results:
                logger.error("检测结果为空")
                return self._create_empty_match_result()

            detected_objects = detection_results.get('detected_objects', [])

            # 如果检测结果是None，创建空列表
            if detected_objects is None:
                detected_objects = []
                logger.warning("检测到的对象列表为None，使用空列表")

            logger.info(f"期望对象数量: {len(expected_objects)}")
            logger.info(f"检测到对象数量: {len(detected_objects)}")

            matched_objects = []

            # 如果没有检测到任何对象，为每个期望对象创建失败记录
            if not detected_objects:
                logger.warning("VLM没有检测到任何对象，创建失败匹配记录")
                for expected_obj in expected_objects:
                    if expected_obj is None:
                        logger.warning("期望对象为None，跳过")
                        continue

                    expected_properties = expected_obj.get('properties', {})
                    expected_desc = expected_obj.get('description', '未知对象')

                    failed_obj = {
                        'expected_description': expected_desc,
                        'expected_properties': expected_properties,
                        'detected_object': None,
                        'match_quality': {'overall_score': 0.0, 'details': 'VLM未检测到对象'},
                        'is_successful': False,
                        'recommended_action': expected_obj.get('flight_action', '观察') if expected_obj else '观察',
                        'suggestion': self._generate_missing_object_suggestion(expected_obj) if expected_obj else "期望对象信息缺失"
                    }
                    matched_objects.append(failed_obj)

                return matched_objects

            for expected_obj in expected_objects:
                if expected_obj is None:
                    logger.warning("期望对象为None，跳过")
                    continue

                expected_properties = expected_obj.get('properties', {})
                expected_desc = expected_obj.get('description', '未知对象')

                # 寻找最佳匹配的检测对象
                best_match = self._find_best_match(expected_obj, detected_objects)

                if best_match:
                    # 验证匹配质量
                    match_quality = self._validate_match_quality(expected_obj, best_match)

                    matched_obj = {
                        'expected_description': expected_desc,
                        'expected_properties': expected_properties,
                        'detected_object': best_match,
                        'match_quality': match_quality,
                        'is_successful': match_quality['overall_score'] > 0.6,
                        'recommended_action': expected_obj.get('flight_action', '观察')
                    }

                    matched_objects.append(matched_obj)
                else:
                    # 没有找到匹配的对象
                    unmatched_obj = {
                        'expected_description': expected_desc,
                        'expected_properties': expected_properties,
                        'detected_object': None,
                        'match_quality': {'overall_score': 0.0, 'details': '未找到匹配对象'},
                        'is_successful': False,
                        'recommended_action': expected_obj.get('flight_action', '观察') if expected_obj else '观察',
                        'suggestion': self._generate_missing_object_suggestion(expected_obj) if expected_obj else "期望对象信息缺失"
                    }

                    matched_objects.append(unmatched_obj)

            return matched_objects

        except Exception as e:
            logger.error(f"检测结果匹配失败: {e}")
            raise RuntimeError(f"检测结果匹配失败: {e}")

    def _find_best_match(self, expected_obj: Dict, detected_objects: List[Dict]) -> Optional[Dict]:
        """寻找与期望对象最佳匹配的检测对象"""

        try:
            expected_properties = expected_obj['properties']
            expected_type = expected_properties.get('type', '').lower()
            expected_color = expected_properties.get('color', '').lower() if expected_properties.get('color') else None
            expected_size = expected_properties.get('size', '').lower() if expected_properties.get('size') else None

            best_match = None
            best_score = 0.0

            for detected_obj in detected_objects:
                score = 0.0

                # 对象类型匹配
                detected_type = detected_obj.get('object_type', '').lower()
                if expected_type in detected_type or detected_type in expected_type:
                    score += 0.4

                # 颜色匹配
                if expected_color:
                    detected_color = detected_obj.get('visual_attributes', {}).get('observed_color', '').lower()
                    if expected_color in detected_color or detected_color in expected_color:
                        score += 0.3

                # 大小匹配
                if expected_size:
                    detected_size = detected_obj.get('visual_attributes', {}).get('observed_size', '').lower()
                    if self._size_matches(expected_size, detected_size):
                        score += 0.3

                # 置信度权重
                confidence = detected_obj.get('confidence', 0.0)
                score *= confidence

                if score > best_score:
                    best_score = score
                    best_match = detected_obj

            return best_match if best_score > 0.3 else None

        except Exception as e:
            logger.error(f"最佳匹配查找失败: {e}")
            return None

    def _size_matches(self, expected_size: str, detected_size: str) -> bool:
        """检查大小描述是否匹配"""
        size_mappings = {
            '最大': ['大', '最大', 'large', 'big'],
            '最小': ['小', '最小', 'small', 'tiny'],
            '大': ['大', 'large', 'big'],
            '小': ['小', 'small', 'tiny'],
            '中等': ['中', '中等', 'medium', 'normal']
        }

        expected_keywords = size_mappings.get(expected_size.lower(), [expected_size.lower()])
        return any(keyword in detected_size for keyword in expected_keywords)

    def _validate_match_quality(self, expected_obj: Dict, detected_obj: Dict) -> Dict[str, Any]:
        """验证匹配质量"""

        try:
            expected_properties = expected_obj['properties']
            visual_attributes = detected_obj.get('visual_attributes', {})

            quality_scores = {}

            # 对象类型匹配度
            expected_type = expected_properties.get('type', '').lower()
            detected_type = detected_obj.get('object_type', '').lower()
            type_score = 1.0 if expected_type in detected_type or detected_type in expected_type else 0.0
            quality_scores['type_match'] = type_score

            # 颜色匹配度
            if expected_properties.get('color'):
                expected_color = expected_properties['color'].lower()
                detected_color = visual_attributes.get('observed_color', '').lower()
                color_score = 1.0 if expected_color in detected_color or detected_color in expected_color else 0.0
                quality_scores['color_match'] = color_score
            else:
                quality_scores['color_match'] = 1.0  # 没有颜色要求，给满分

            # 大小匹配度
            if expected_properties.get('size'):
                expected_size = expected_properties['size'].lower()
                detected_size = visual_attributes.get('observed_size', '').lower()
                size_score = 1.0 if self._size_matches(expected_size, detected_size) else 0.0
                quality_scores['size_match'] = size_score
            else:
                quality_scores['size_match'] = 1.0  # 没有大小要求，给满分

            # 置信度
            confidence = detected_obj.get('confidence', 0.0)
            quality_scores['confidence'] = confidence

            # 计算总分
            weights = {'type_match': 0.4, 'color_match': 0.2, 'size_match': 0.2, 'confidence': 0.2}
            overall_score = sum(quality_scores[key] * weights[key] for key in weights)

            return {
                'overall_score': overall_score,
                'detailed_scores': quality_scores,
                'match_level': self._get_match_level(overall_score)
            }

        except Exception as e:
            logger.error(f"匹配质量验证失败: {e}")
            return {'overall_score': 0.0, 'details': f'验证失败: {str(e)}'}

    def _get_match_level(self, score: float) -> str:
        """根据分数获取匹配等级"""
        if score >= 0.9:
            return 'excellent'
        elif score >= 0.7:
            return 'good'
        elif score >= 0.5:
            return 'fair'
        elif score >= 0.3:
            return 'poor'
        else:
            return 'very_poor'

    def _generate_missing_object_suggestion(self, expected_obj: Dict) -> str:
        """为未找到的对象生成建议"""

        if not expected_obj:
            return "期望对象信息不完整，无法生成具体建议。"

        expected_desc = expected_obj.get('description', '未知对象')
        properties = expected_obj.get('properties', {})

        suggestions = []

        if properties.get('color'):
            suggestions.append(f"确认图像中确实存在{properties['color']}的对象")
        if properties.get('size'):
            suggestions.append(f"确认图像中存在{properties['size']}的对象")
        if properties.get('location_hint'):
            suggestions.append(f"检查{properties['location_hint']}区域")

        base_suggestion = f"未找到'{expected_desc}'。"
        if suggestions:
            base_suggestion += " 建议：" + "；".join(suggestions)
        else:
            base_suggestion += " 该对象可能不在当前图像中，或者需要更精确的描述。"

        return base_suggestion

    def _generate_detection_report(
        self, semantic_understanding: Dict, matched_objects: List[Dict], vlm_response: Dict = None
    ) -> Dict[str, Any]:

        try:
            # 检查matched_objects是否为None或空
            if not matched_objects:
                logger.warning("没有匹配对象，生成失败报告")
                return {
                    'detection_status': 'failed',
                    'semantic_understanding': semantic_understanding,
                    'detection_results': {
                        'matched_objects': [],
                        'summary': {
                            'total_expected': 0,
                            'successfully_detected': 0,
                            'failed_to_detect': 0,
                            'success_rate': 0.0,
                            'average_confidence': 0.0
                        }
                    },
                    'flight_planning_data': {
                        'detected_objects_coords': [],
                        'recommended_actions': [],
                        'object_priorities': []
                    },
                    'recommendations': ['未检测到任何对象，请检查指令描述或图像内容'],
                    'processed_at': semantic_understanding.get('processed_at') if semantic_understanding else None
                }

            # 统计检测结果
            successful_matches = [obj for obj in matched_objects if obj.get('is_successful', False)]
            failed_matches = [obj for obj in matched_objects if not obj.get('is_successful', False)]

            # 计算成功率
            success_rate = len(successful_matches) / len(matched_objects) if matched_objects else 0.0

            # 生成检测报告
            report = {
                'detection_status': 'success' if success_rate > 0.6 else 'partial' if success_rate > 0 else 'failed',
                'semantic_understanding': semantic_understanding,
                'vlm_response': vlm_response or {},  # 添加VLM原始响应
                'detection_results': {
                    'matched_objects': matched_objects,
                    'summary': {
                        'total_expected': len(matched_objects),
                        'successfully_detected': len(successful_matches),
                        'failed_to_detect': len(failed_matches),
                        'success_rate': success_rate,
                        'average_confidence': self._calculate_average_confidence(successful_matches)
                    }
                },
                'flight_planning_data': {
                    'detected_objects_coords': [
                        obj['detected_object']['coordinates']
                        for obj in successful_matches
                        if obj.get('detected_object') and obj['detected_object'].get('coordinates')
                    ],
                    'recommended_actions': [
                        obj['recommended_action'] for obj in matched_objects
                    ],
                    'object_priorities': [
                        obj.get('expected_properties', {}).get('importance', 'medium') if obj.get('expected_properties') else 'medium'
                        for obj in matched_objects
                    ]
                },
                'recommendations': self._generate_recommendations(matched_objects, success_rate),
                'processed_at': semantic_understanding.get('processed_at') if semantic_understanding else None
            }

            return report

        except Exception as e:
            logger.error(f"检测报告生成失败: {e}")
            raise RuntimeError(f"检测报告生成失败: {e}")

    def _calculate_average_confidence(self, successful_matches: List[Dict]) -> float:
        """计算平均置信度"""
        if not successful_matches:
            return 0.0

        confidences = []
        for match in successful_matches:
            detected_obj = match.get('detected_object')
            if detected_obj:
                confidences.append(detected_obj.get('confidence', 0.0))

        return sum(confidences) / len(confidences) if confidences else 0.0

    def _generate_recommendations(self, matched_objects: List[Dict], success_rate: float) -> List[str]:
        """生成检测建议"""

        recommendations = []

        if success_rate < 0.5:
            recommendations.append("检测成功率较低，建议：1) 使用更清晰或包含目标对象的图像 2) 提供更详细的对象描述")

        failed_objects = [obj for obj in matched_objects if not obj['is_successful']]
        if failed_objects:
            for failed_obj in failed_objects[:3]:  # 只显示前3个失败对象
                suggestion = failed_obj.get('suggestion', '')
                if suggestion:
                    recommendations.append(suggestion)

        if success_rate > 0.8:
            recommendations.append("检测效果良好，可以继续执行飞行计划")

        low_confidence_objects = [
            obj for obj in matched_objects
            if obj.get('detected_object') and obj.get('detected_object').get('confidence', 1.0) < 0.7
        ]
        if low_confidence_objects:
            recommendations.append(f"有{len(low_confidence_objects)}个对象检测置信度较低，建议飞行时仔细确认")

        return recommendations

    def _convert_coordinates_to_geographic(self, vlm_response: Dict[str, Any], image_path: str) -> Dict[str, Any]:
        """
        将VLM返回的像素坐标转换为地理坐标

        Args:
            vlm_response: VLM返回的包含像素坐标的响应
            image_path: 图像文件路径

        Returns:
            转换后包含地理坐标的响应
        """
        try:
            if 'detected_objects' not in vlm_response:
                logger.warning("VLM响应中没有检测对象字段")
                return vlm_response

            detected_objects = vlm_response['detected_objects']

            # 使用坐标转换器批量转换对象坐标
            converted_objects = self.coordinate_converter.convert_pixel_coordinates_to_latlon(
                detected_objects, image_path
            )

            # 更新响应中的对象列表
            vlm_response['detected_objects'] = converted_objects

            # 记录转换结果
            successful_conversions = 0
            for obj in converted_objects:
                if 'lat_lon_coordinates' in obj or (obj.get('coordinates') and len(obj['coordinates']) == 2 and
                                                   all(isinstance(coord, (int, float)) and 0 < coord < 180 for coord in obj['coordinates'])):
                    successful_conversions += 1

            logger.info(f"坐标转换完成，处理了 {len(converted_objects)} 个对象，成功转换 {successful_conversions} 个")

            return vlm_response

        except Exception as e:
            logger.error(f"坐标转换过程中发生错误: {e}")
            return vlm_response
