#!/usr/bin/env python3
"""
智能飞行计划生成器
基于语义理解的动态飞行策略生成系统
"""

import json
import logging
from typing import Dict, List, Any, Optional
from agents.api_callers import APICallerFactory
from agents.intelligent_semantic_understanding import IntelligentSemanticUnderstanding
from agents.smart_object_selector import SmartObjectSelector

logger = logging.getLogger(__name__)

class IntelligentFlightPlanner:
    """智能飞行计划生成器"""

    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.semantic_understanding = IntelligentSemanticUnderstanding(config)
        self.selector = SmartObjectSelector(config)
        self.llm_api = None
        self._initialize_llm()

    def _initialize_llm(self) -> None:
        """初始化LLM API"""
        try:
            api_key = self.config.get_api_key('dashscope')
            model_version = self.config.get_model_version('text')
            self.llm_api = APICallerFactory.get_text_api(api_key, model_version)
            logger.info("智能飞行计划生成器LLM初始化成功")
        except Exception as e:
            logger.error(f"智能飞行计划生成器LLM初始化失败: {e}")
            raise RuntimeError(f"LLM初始化失败: {e}")

    def generate_intelligent_flight_plan(self, instruction: str, semantic_understanding: Dict,
                                       detected_objects: List[Dict]) -> Dict[str, Any]:
        """
        生成智能飞行计划

        Args:
            instruction: 用户指令
            semantic_understanding: 语义理解结果
            detected_objects: 检测到的对象列表

        Returns:
            完整的飞行计划
        """
        try:
            logger.info(f"开始生成智能飞行计划: {instruction}")

            # 1. 分析飞行需求和约束
            flight_requirements = self._analyze_flight_requirements(semantic_understanding, detected_objects)

            # 2. 生成飞行策略
            flight_strategy = self._generate_flight_strategy(semantic_understanding, detected_objects, flight_requirements)

            # 3. 分解为飞行段
            flight_segments = self._decompose_into_flight_segments(semantic_understanding, detected_objects, flight_strategy)

            # 4. 生成具体飞行指令
            flight_commands = self._generate_flight_commands(flight_segments, detected_objects)

            # 5. 优化飞行路径
            optimized_flight_plan = self._optimize_flight_path(flight_commands, detected_objects)

            # 6. 生成完整计划文档
            complete_flight_plan = self._assemble_complete_flight_plan(
                instruction, semantic_understanding, detected_objects, flight_strategy, optimized_flight_plan
            )

            logger.info(f"智能飞行计划生成完成，包含 {len(flight_segments)} 个飞行段")
            return complete_flight_plan

        except Exception as e:
            logger.error(f"智能飞行计划生成失败: {e}")
            raise RuntimeError(f"智能飞行计划生成失败: {e}")

    def _analyze_flight_requirements(self, semantic_understanding: Dict, detected_objects: List[Dict]) -> Dict[str, Any]:
        """分析飞行需求和约束"""

        try:
            mission_intent = semantic_understanding.get('mission_intent', {})
            objects_to_detect = semantic_understanding.get('objects_to_detect', [])

            requirements = {
                'primary_goal': mission_intent.get('primary_goal', '观察'),
                'flight_mode_preference': mission_intent.get('flight_mode', '标准'),
                'altitude_preference': mission_intent.get('altitude_preference', '中等'),
                'speed_preference': mission_intent.get('speed_preference', '中等'),
                'object_count': len(detected_objects),
                'complexity_level': semantic_understanding.get('complexity_level', 'medium'),
                'has_spatial_relationships': any(
                    obj['properties'].get('spatial_relationship')
                    for obj in objects_to_detect
                ),
                'safety_requirements': self._determine_safety_requirements(semantic_understanding),
                'performance_optimization': self._determine_optimization_goals(semantic_understanding)
            }

            logger.info(f"飞行需求分析完成: {requirements}")
            return requirements

        except Exception as e:
            logger.error(f"飞行需求分析失败: {e}")
            return {'error': str(e)}

    def _determine_safety_requirements(self, semantic_understanding: Dict) -> Dict[str, Any]:
        """确定安全要求"""

        complexity = semantic_understanding.get('complexity_level', 'medium')
        mission_intent = semantic_understanding.get('mission_intent', {})

        safety_requirements = {
            'min_altitude': 30,  # 最小安全高度（米）
            'max_altitude': 200,  # 最大安全高度（米）
            'safety_distance': 15,  # 安全距离（米）
            'emergency_landing_zones': 3,  # 紧急着陆区数量
            'weather_constraints': 'good',  # 天气约束
            'communication_range': 1000  # 通信范围（米）
        }

        # 根据复杂度调整安全要求
        if complexity == 'complex':
            safety_requirements['safety_distance'] = 25
            safety_requirements['min_altitude'] = 50
        elif complexity == 'simple':
            safety_requirements['safety_distance'] = 10

        # 根据飞行模式调整
        if mission_intent.get('flight_mode') == '精确':
            safety_requirements['max_altitude'] = 150
            safety_requirements['speed_limit'] = 'slow'

        return safety_requirements

    def _determine_optimization_goals(self, semantic_understanding: Dict) -> Dict[str, float]:
        """确定优化目标权重"""

        mission_intent = semantic_understanding.get('mission_intent', {})
        flight_mode = mission_intent.get('flight_mode', '标准')

        # 基础权重
        optimization_weights = {
            'accuracy': 0.4,      # 精度权重
            'efficiency': 0.3,     # 效率权重
            'safety': 0.2,         # 安全权重
            'fuel_consumption': 0.1  # 燃料消耗权重
        }

        # 根据飞行模式调整权重
        if flight_mode == '精确':
            optimization_weights['accuracy'] = 0.6
            optimization_weights['efficiency'] = 0.2
        elif flight_mode == '快速':
            optimization_weights['efficiency'] = 0.5
            optimization_weights['accuracy'] = 0.2
        elif flight_mode == '详细':
            optimization_weights['accuracy'] = 0.5
            optimization_weights['efficiency'] = 0.1
            optimization_weights['safety'] = 0.3

        return optimization_weights

    def _generate_flight_strategy(self, semantic_understanding: Dict, detected_objects: List[Dict],
                                requirements: Dict) -> Dict[str, Any]:
        """生成飞行策略"""

        try:
            prompt = f"""
            基于以下信息，为无人机任务生成最优的飞行策略：

            任务语义理解：
            {json.dumps(semantic_understanding, ensure_ascii=False, indent=2)}

            检测到的对象：
            {json.dumps(detected_objects, ensure_ascii=False, indent=2)}

            飞行需求：
            {json.dumps(requirements, ensure_ascii=False, indent=2)}

            请生成JSON格式的飞行策略：
            {{
                "strategy_overview": "策略概述",
                "primary_flight_pattern": "主要飞行模式（circle/follow/grid/hover/point_to_point/spiral）",
                "altitude_strategy": {{
                    "baseline_altitude": 基准高度（米）,
                    "altitude_adjustments": "高度调整策略",
                    "safety_altitude_margin": 安全高度余量（米）
                }},
                "speed_strategy": {{
                    "cruise_speed": 巡航速度（m/s）,
                    "observation_speed": 观察速度（m/s）,
                    "speed_transitions": "速度转换策略"
                }},
                "segment_prioritization": [
                    {{
                        "segment_name": "飞行段名称",
                        "priority": "优先级（high/medium/low）",
                        "target_objects": [目标对象索引],
                        "recommended_pattern": "推荐的飞行模式"
                    }}
                ],
                "safety_considerations": {{
                    "emergency_procedures": "应急程序",
                    "collision_avoidance": "避撞策略",
                    "communication_plan": "通信计划"
                }},
                "optimization_focus": "主要优化目标（accuracy/efficiency/safety/fuel）"
            }}

            飞行模式说明：
            - circle: 环绕目标飞行，适合建筑物、固定设施
            - follow: 沿着路径飞行，适合道路、河流、边界
            - grid: 网格化搜索，适合区域、农田、停车场
            - hover: 悬停观察，适合特定点目标
            - point_to_point: 点到点飞行，适合多个离散目标
            - spiral: 螺旋飞行，适合垂直结构观察

            请根据对象特征和任务要求智能选择最合适的飞行模式组合。
            只返回JSON，不要解释。
            """

            response = self.llm_api.call(prompt)

            if isinstance(response, str):
                cleaned_response = response.strip()
                if cleaned_response.startswith('```json'):
                    cleaned_response = cleaned_response[7:]
                if cleaned_response.endswith('```'):
                    cleaned_response = cleaned_response[:-3]
                cleaned_response = cleaned_response.strip()

                strategy = json.loads(cleaned_response)
            else:
                strategy = response

            logger.info(f"飞行策略生成完成: {strategy.get('strategy_overview', '未知')}")
            return strategy

        except Exception as e:
            logger.error(f"飞行策略生成失败: {e}")
            # 返回默认策略
            return self._generate_default_strategy(semantic_understanding, detected_objects)

    def _generate_default_strategy(self, semantic_understanding: Dict, detected_objects: List[Dict]) -> Dict[str, Any]:
        """生成默认飞行策略"""

        return {
            'strategy_overview': '使用默认安全飞行策略',
            'primary_flight_pattern': 'circle',
            'altitude_strategy': {
                'baseline_altitude': 100,
                'altitude_adjustments': 'fixed',
                'safety_altitude_margin': 20
            },
            'speed_strategy': {
                'cruise_speed': 10,
                'observation_speed': 5,
                'speed_transitions': 'gradual'
            },
            'segment_prioritization': [
                {
                    'segment_name': f'观察目标{i+1}',
                    'priority': 'medium',
                    'target_objects': [i],
                    'recommended_pattern': 'circle'
                }
                for i in range(len(detected_objects))
            ],
            'safety_considerations': {
                'emergency_procedures': 'standard',
                'collision_avoidance': 'maintain_safe_distance',
                'communication_plan': 'continuous'
            },
            'optimization_focus': 'safety'
        }

    def _decompose_into_flight_segments(self, semantic_understanding: Dict, detected_objects: List[Dict],
                                      flight_strategy: Dict) -> List[Dict[str, Any]]:
        """将任务分解为飞行段"""

        try:
            objects_to_detect = semantic_understanding.get('objects_to_detect', [])
            segment_priorities = flight_strategy.get('segment_prioritization', [])

            flight_segments = []

            # 1. 起飞段
            flight_segments.append({
                'segment_id': 'takeoff',
                'segment_name': '起飞至巡航高度',
                'flight_pattern': 'vertical_ascent',
                'target_altitude': flight_strategy.get('altitude_strategy', {}).get('baseline_altitude', 100),
                'target_objects': [],
                'priority': 'high',
                'estimated_duration': 30,  # 秒
                'commands': ['arm throttle', 'takeoff {altitude}']
            })

            # 2. 任务执行段
            for priority_info in segment_priorities:
                segment_name = priority_info.get('segment_name', f'任务段{len(flight_segments)}')
                target_objects_indices = priority_info.get('target_objects', [])
                recommended_pattern = priority_info.get('recommended_pattern', 'circle')
                priority = priority_info.get('priority', 'medium')

                # 获取目标对象
                segment_objects = []
                for idx in target_objects_indices:
                    if idx < len(detected_objects):
                        segment_objects.append(detected_objects[idx])

                if segment_objects:
                    flight_segments.append({
                        'segment_id': f'segment_{len(flight_segments)}',
                        'segment_name': segment_name,
                        'flight_pattern': recommended_pattern,
                        'target_objects': segment_objects,
                        'priority': priority,
                        'estimated_duration': self._estimate_segment_duration(recommended_pattern, segment_objects),
                        'commands': self._generate_segment_commands(recommended_pattern, segment_objects)
                    })

            # 3. 返回段
            flight_segments.append({
                'segment_id': 'return_to_base',
                'segment_name': '返回基地',
                'flight_pattern': 'point_to_point',
                'target_objects': [],
                'priority': 'high',
                'estimated_duration': 60,  # 秒
                'commands': ['mode guided home_x home_y home_z', 'rtl']
            })

            # 4. 着陆段
            flight_segments.append({
                'segment_id': 'landing',
                'segment_name': '安全着陆',
                'flight_pattern': 'vertical_descent',
                'target_objects': [],
                'priority': 'high',
                'estimated_duration': 20,  # 秒
                'commands': ['land', 'disarm']
            })

            logger.info(f"飞行段分解完成: {len(flight_segments)} 个段")
            return flight_segments

        except Exception as e:
            logger.error(f"飞行段分解失败: {e}")
            return self._generate_default_segments(detected_objects)

    def _estimate_segment_duration(self, pattern: str, objects: List[Dict]) -> int:
        """估算飞行段持续时间"""

        if not objects:
            return 30

        base_duration = {
            'circle': 60,      # 环绕观察
            'follow': 90,      # 跟随路径
            'grid': 120,       # 网格搜索
            'hover': 45,       # 悬停观察
            'point_to_point': 30,  # 点到点
            'spiral': 80       # 螺旋飞行
        }

        base = base_duration.get(pattern, 60)
        return base * len(objects) // 2 + base  # 根据对象数量调整

    def _generate_segment_commands(self, pattern: str, objects: List[Dict]) -> List[str]:
        """生成飞行段指令"""

        if not objects:
            return ['mode circle']

        commands = []

        if pattern == 'circle':
            for obj in objects:
                coords = obj.get('coordinates', [0, 0])
                commands.append(f'mode guided {coords[0]} {coords[1]} altitude')
                commands.append('mode circle')
                commands.append('wait 10')

        elif pattern == 'follow':
            for obj in objects:
                coords = obj.get('coordinates', [0, 0])
                commands.append(f'mode guided {coords[0]} {coords[1]} altitude')
            commands.append('mode follow_path')

        elif pattern == 'grid':
            # 网格搜索需要起始点和覆盖范围
            if objects:
                first_obj = objects[0]
                coords = first_obj.get('coordinates', [0, 0])
                commands.append(f'mode guided {coords[0]} {coords[1]} altitude')
                commands.append('mode grid_search')

        elif pattern == 'hover':
            for obj in objects:
                coords = obj.get('coordinates', [0, 0])
                commands.append(f'mode guided {coords[0]} {coords[1]} altitude')
                commands.append('hover')
                commands.append('wait 15')

        elif pattern == 'point_to_point':
            for obj in objects:
                coords = obj.get('coordinates', [0, 0])
                commands.append(f'mode guided {coords[0]} {coords[1]} altitude')

        else:  # 默认
            for obj in objects:
                coords = obj.get('coordinates', [0, 0])
                commands.append(f'mode guided {coords[0]} {coords[1]} altitude')

        return commands

    def _generate_default_segments(self, detected_objects: List[Dict]) -> List[Dict[str, Any]]:
        """生成默认飞行段"""

        segments = [
            {
                'segment_id': 'takeoff',
                'segment_name': '起飞',
                'flight_pattern': 'vertical_ascent',
                'target_altitude': 100,
                'target_objects': [],
                'priority': 'high',
                'estimated_duration': 30,
                'commands': ['arm throttle', 'takeoff 100']
            }
        ]

        for i, obj in enumerate(detected_objects):
            segments.append({
                'segment_id': f'segment_{i+1}',
                'segment_name': f'观察目标{i+1}',
                'flight_pattern': 'circle',
                'target_objects': [obj],
                'priority': 'medium',
                'estimated_duration': 60,
                'commands': [f'mode guided {obj.get("coordinates", [0, 0])[0]} {obj.get("coordinates", [0, 0])[1]} 100', 'mode circle', 'wait 10']
            })

        segments.extend([
            {
                'segment_id': 'return',
                'segment_name': '返回基地',
                'flight_pattern': 'point_to_point',
                'target_objects': [],
                'priority': 'high',
                'estimated_duration': 60,
                'commands': ['rtl']
            },
            {
                'segment_id': 'landing',
                'segment_name': '着陆',
                'flight_pattern': 'vertical_descent',
                'target_objects': [],
                'priority': 'high',
                'estimated_duration': 20,
                'commands': ['land', 'disarm']
            }
        ])

        return segments

    def _generate_flight_commands(self, flight_segments: List[Dict], detected_objects: List[Dict]) -> List[str]:
        """生成完整飞行指令序列"""

        all_commands = []

        for segment in flight_segments:
            segment_commands = segment.get('commands', [])

            # 替换模板变量
            for i, command in enumerate(segment_commands):
                if '{altitude}' in command:
                    altitude = segment.get('target_altitude', 100)
                    command = command.replace('{altitude}', str(altitude))

                if 'home_x home_y home_z' in command:
                    # 使用默认基地坐标
                    command = command.replace('home_x home_y home_z', '0 0 50')

                all_commands.append(command)

        # 确保指令顺序正确
        return self._ensure_command_sequence(all_commands)

    def _ensure_command_sequence(self, commands: List[str]) -> List[str]:
        """确保指令序列正确"""

        # 确保基本序列：arm -> takeoff -> flight -> rtl -> land -> disarm
        sequence_ensured = []
        has_arm = False
        has_takeoff = False
        has_land = False
        has_disarm = False

        for command in commands:
            if 'arm' in command:
                if not has_arm:
                    sequence_ensured.append(command)
                    has_arm = True
            elif 'takeoff' in command:
                if not has_takeoff:
                    sequence_ensured.append(command)
                    has_takeoff = True
            else:
                sequence_ensured.append(command)

        # 确保以land和disarm结束
        if not any('land' in cmd for cmd in sequence_ensured):
            sequence_ensured.append('land')
            has_land = True

        if not any('disarm' in cmd for cmd in sequence_ensured):
            sequence_ensured.append('disarm')
            has_disarm = True

        return sequence_ensured

    def _optimize_flight_path(self, flight_commands: List[str], detected_objects: List[Dict]) -> Dict[str, Any]:
        """优化飞行路径"""

        try:
            # 基础优化：去除重复指令，确保路径合理
            optimized_commands = []
            seen_commands = set()

            for command in flight_commands:
                # 简化命令用于重复检测
                simplified = command.split()[0] if command else ''
                if simplified not in seen_commands or simplified in ['arm', 'takeoff', 'land', 'disarm']:
                    optimized_commands.append(command)
                    seen_commands.add(simplified)

            # 计算路径统计
            guided_commands = [cmd for cmd in optimized_commands if 'mode guided' in cmd]
            total_distance = len(guided_commands) * 50  # 简化距离估算
            estimated_time = len(optimized_commands) * 5  # 简化时间估算

            return {
                'optimized_commands': optimized_commands,
                'path_statistics': {
                    'total_commands': len(optimized_commands),
                    'guided_segments': len(guided_commands),
                    'estimated_distance_m': total_distance,
                    'estimated_time_seconds': estimated_time,
                    'optimization_applied': True
                }
            }

        except Exception as e:
            logger.error(f"路径优化失败: {e}")
            return {
                'optimized_commands': flight_commands,
                'path_statistics': {
                    'total_commands': len(flight_commands),
                    'guided_segments': len([cmd for cmd in flight_commands if 'mode guided' in cmd]),
                    'estimated_distance_m': len(flight_commands) * 50,
                    'estimated_time_seconds': len(flight_commands) * 5,
                    'optimization_applied': False
                }
            }

    def _assemble_complete_flight_plan(self, instruction: str, semantic_understanding: Dict,
                                     detected_objects: List[Dict], flight_strategy: Dict,
                                     optimized_plan: Dict) -> Dict[str, Any]:
        """组装完整的飞行计划"""

        try:
            complete_plan = {
                'plan_metadata': {
                    'instruction': instruction,
                    'generated_at': semantic_understanding.get('processed_at', ''),
                    'plan_version': 'intelligent_v1.0',
                    'complexity_level': semantic_understanding.get('complexity_level', 'medium')
                },
                'semantic_analysis': {
                    'understanding': semantic_understanding,
                    'detected_objects_count': len(detected_objects),
                    'objects_summary': [
                        {
                            'type': obj.get('type', 'unknown'),
                            'description': obj.get('description', ''),
                            'confidence': obj.get('confidence', 0.0)
                        }
                        for obj in detected_objects
                    ]
                },
                'flight_strategy': flight_strategy,
                'execution_plan': {
                    'commands': optimized_plan['optimized_commands'],
                    'statistics': optimized_plan['path_statistics'],
                    'segments_count': len(flight_strategy.get('segment_prioritization', [])) + 3  # +3 for takeoff/return/landing
                },
                'safety_and_validation': {
                    'pre_flight_checks': [
                        'battery_level_check',
                        'gps_signal_check',
                        'communication_check',
                        'weather_condition_check'
                    ],
                    'emergency_procedures': flight_strategy.get('safety_considerations', {}).get('emergency_procedures', 'standard'),
                    'fail_safe_modes': ['rtl_on_signal_loss', 'auto_land_on_low_battery']
                },
                'performance_expectations': {
                    'success_probability': self._calculate_success_probability(semantic_understanding, detected_objects),
                    'estimated_flight_time': optimized_plan['path_statistics']['estimated_time_seconds'],
                    'confidence_level': 'high' if len(detected_objects) > 0 else 'medium'
                }
            }

            logger.info(f"完整飞行计划组装完成，包含 {len(optimized_plan['optimized_commands'])} 条指令")
            return complete_plan

        except Exception as e:
            logger.error(f"飞行计划组装失败: {e}")
            raise RuntimeError(f"飞行计划组装失败: {e}")

    def _calculate_success_probability(self, semantic_understanding: Dict, detected_objects: List[Dict]) -> float:
        """计算成功概率"""

        base_probability = 0.8  # 基础成功概率

        # 根据检测效果调整
        if detected_objects:
            avg_confidence = sum(obj.get('confidence', 0.0) for obj in detected_objects) / len(detected_objects)
            base_probability *= avg_confidence

        # 根据复杂度调整
        complexity = semantic_understanding.get('complexity_level', 'medium')
        if complexity == 'simple':
            base_probability *= 1.1
        elif complexity == 'complex':
            base_probability *= 0.9

        # 确保在合理范围内
        return max(0.3, min(0.95, base_probability))

    def convert_to_legacy_format(self, complete_plan: Dict) -> Dict[str, Any]:
        """转换为传统格式以保持兼容性"""

        try:
            commands = complete_plan['execution_plan']['commands']
            statistics = complete_plan['execution_plan']['statistics']

            legacy_format = {
                'generation_method': 'intelligent',
                'total_commands': len(commands),
                'flight_commands': commands,
                'segments': [],
                'estimated_time': statistics['estimated_time_seconds'],
                'estimated_distance': statistics['estimated_distance_m'],
                'optimization_info': {
                    'optimization_applied': statistics['optimization_applied'],
                    'original_commands': statistics['total_commands']
                },
                'metadata': {
                    'strategy_used': complete_plan['flight_strategy'].get('strategy_overview', ''),
                    'success_probability': complete_plan['performance_expectations']['success_probability'],
                    'complexity_level': complete_plan['plan_metadata']['complexity_level']
                }
            }

            return legacy_format

        except Exception as e:
            logger.error(f"格式转换失败: {e}")
            return {
                'generation_method': 'intelligent_fallback',
                'flight_commands': complete_plan.get('execution_plan', {}).get('commands', []),
                'error': str(e)
            }

    def generate_subtask_plan(self, subtask_text: str, all_detected_objects: List[Dict]) -> List[str]:
        """
        [Phase 5 Final] 生成子任务原子指令。
        集成 SmartObjectSelector 进行精准对象筛选。
        """
        try:
            logger.info(f"正在生成原子任务指令: {subtask_text}")

            # >>>>>> 核心变更：调用智能筛选器 >>>>>>
            target_objects = self.selector.select_target_objects(subtask_text, all_detected_objects)
            logger.info(f"[Target] 智能筛选: 锁定 {len(target_objects)} 个目标对象")
            # <<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<

            if not target_objects:
                logger.warning("没有筛选到目标对象，无法生成指令")
                return []

            # Prompt 保持对精度的强约束
            prompt = f"""
            Role: Drone Flight Control Expert.
            Task: Generate ATOMIC flight commands.

            Context:
            - Intent: "{subtask_text}"
            - Targets: {json.dumps(target_objects, ensure_ascii=False)}

            Instructions:
            1. Visit EACH target in the list.
            2. Commands: `GUIDED lat lon alt` and `WAIT time`.
            3. Altitude: Default 100m.

            CRITICAL RULES:
            1. **PRESERVE COORDINATES**: Copy lat/lon EXACTLY. Do not round decimals.
            2. **NO EXTRAS**: No TAKEOFF/RTL.
            3. **JSON ONLY**: Return a list of strings.

            Response:
            """

            response = self.llm_api.call(prompt)

            if isinstance(response, str):
                cleaned = response.replace("```json", "").replace("```", "").strip()
                try:
                    commands = json.loads(cleaned)
                    filtered = [c for c in commands if not any(x in c.upper() for x in ['TAKEOFF', 'RTL', 'LAND'])]
                    return filtered
                except:
                    return []

            return response if isinstance(response, list) else []

        except Exception as e:
            logger.error(f"子任务规划失败: {e}")
            return []