#!/usr/bin/env python3
"""
增强型分层记忆系统
支持语义特征存储和智能匹配的记忆系统
"""

import json
import logging
import os
import pandas as pd
import hashlib
from datetime import datetime
from typing import Dict, List, Any, Optional, Tuple
from agents.intelligent_semantic_understanding import IntelligentSemanticUnderstanding

logger = logging.getLogger(__name__)

class EnhancedHierarchicalMemory:
    """增强型分层记忆系统"""

    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.semantic_understanding = IntelligentSemanticUnderstanding(config)
        self.tolerance = config.get('memory.coordinate_tolerance', 5.0)
        self.similarity_threshold = config.get('memory.similarity_threshold', 0.7)

        # 初始化数据库
        self._initialize_databases()

    def _initialize_databases(self) -> None:
        """初始化数据库文件"""
        try:
            # 创建数据目录
            for level in ['missions', 'subtasks', 'atomic_tasks']:
                dir_path = f'./data/memory/{level}'
                os.makedirs(dir_path, exist_ok=True)

                # 创建数据库文件
                file_path = f'{dir_path}/{level}_database_enhanced.csv'
                if not os.path.exists(file_path):
                    self._create_enhanced_database_file(level, file_path)

                # 加载数据库
                if level == 'missions':
                    self.missions_db = pd.read_csv(file_path)
                elif level == 'subtasks':
                    self.subtasks_db = pd.read_csv(file_path)
                elif level == 'atomic_tasks':
                    self.atomic_tasks_db = pd.read_csv(file_path)

            logger.info("增强型记忆系统数据库初始化完成")

        except Exception as e:
            logger.error(f"记忆系统数据库初始化失败: {e}")
            raise RuntimeError(f"记忆系统初始化失败: {e}")

    def _create_enhanced_database_file(self, level: str, file_path: str) -> None:
        """创建增强型数据库文件"""

        if level == 'missions':
            columns = [
                'mission_id', 'instruction', 'semantic_understanding', 'semantic_fingerprint',
                'extracted_features', 'flight_strategy', 'success_rate', 'usage_count',
                'avg_execution_time', 'complexity_level', 'created_at', 'last_used'
            ]
        elif level == 'subtasks':
            columns = [
                'subtask_id', 'area_name', 'semantic_description', 'target_objects',
                'flight_pattern', 'success_rate', 'execution_count', 'estimated_duration',
                'parent_mission_id', 'semantic_fingerprint', 'created_at'
            ]
        elif level == 'atomic_tasks':
            columns = [
                'atomic_task_id', 'start_coords', 'end_coords', 'flight_commands',
                'success_rate', 'usage_count', 'execution_time', 'parent_subtask_id',
                'semantic_description', 'created_at'
            ]

        df = pd.DataFrame(columns=columns)
        df.to_csv(file_path, index=False)
        logger.info(f"创建{level}级数据库文件: {file_path}")

    def store_mission_with_semantics(self, instruction: str, semantic_understanding: Dict,
                                   flight_strategy: Dict, execution_result: Dict) -> str:
        """存储任务及其语义信息"""

        try:
            # 生成任务ID
            mission_id = self._generate_mission_id(instruction, semantic_understanding)

            # 计算语义指纹
            semantic_fingerprint = semantic_understanding.get('semantic_fingerprint', '')
            extracted_features = semantic_understanding.get('extracted_features', {})

            # 准备存储数据
            mission_data = {
                'mission_id': mission_id,
                'instruction': instruction,
                'semantic_understanding': json.dumps(semantic_understanding, ensure_ascii=False),
                'semantic_fingerprint': semantic_fingerprint,
                'extracted_features': json.dumps(extracted_features, ensure_ascii=False),
                'flight_strategy': json.dumps(flight_strategy, ensure_ascii=False),
                'success_rate': execution_result.get('success_rate', 0.0),
                'usage_count': 1,
                'avg_execution_time': execution_result.get('execution_time', 0.0),
                'complexity_level': semantic_understanding.get('complexity_level', 'medium'),
                'created_at': datetime.now().isoformat(),
                'last_used': datetime.now().isoformat()
            }

            # 检查是否已存在相似任务
            existing_mission = self._find_similar_mission(semantic_understanding)
            if existing_mission is not None:
                # 更新现有任务
                self._update_existing_mission(existing_mission, mission_data, execution_result)
                logger.info(f"更新现有任务: {existing_mission}")
                return existing_mission
            else:
                # 添加新任务
                self.missions_db = pd.concat([self.missions_db, pd.DataFrame([mission_data])], ignore_index=True)
                self.missions_db.to_csv('./data/memory/missions/missions_database_enhanced.csv', index=False)
                logger.info(f"存储新任务: {mission_id}")
                return mission_id

        except Exception as e:
            logger.error(f"任务存储失败: {e}")
            raise RuntimeError(f"任务存储失败: {e}")

    def find_mission_reuse_intelligent(self, current_semantic_understanding: Dict) -> Dict[str, Any]:
        """智能查找任务复用"""

        try:
            logger.info("开始智能任务复用查找")

            # 1. 语义指纹快速匹配
            fingerprint_matches = self._find_fingerprint_matches(current_semantic_understanding)

            if fingerprint_matches:
                logger.info(f"找到{len(fingerprint_matches)}个指纹匹配任务")
                best_fingerprint_match = self._select_best_fingerprint_match(fingerprint_matches, current_semantic_understanding)

                if best_fingerprint_match['similarity'] > 0.9:
                    return {
                        'is_reusable': True,
                        'match_type': 'fingerprint_exact',
                        'mission_data': best_fingerprint_match['data'],
                        'similarity': best_fingerprint_match['similarity'],
                        'confidence': 0.95
                    }

            # 2. 语义特征详细匹配
            feature_matches = self._find_feature_matches(current_semantic_understanding)

            if feature_matches:
                logger.info(f"找到{len(feature_matches)}个特征匹配任务")
                best_feature_match = self._select_best_feature_match(feature_matches, current_semantic_understanding)

                if best_feature_match['similarity'] > self.similarity_threshold:
                    return {
                        'is_reusable': True,
                        'match_type': 'semantic_feature',
                        'mission_data': best_feature_match['data'],
                        'similarity': best_feature_match['similarity'],
                        'confidence': best_feature_match['similarity'] * 0.9
                    }

            # 3. LLM语义比较
            llm_matches = self._find_llm_semantic_matches(current_semantic_understanding)

            if llm_matches:
                best_llm_match = max(llm_matches, key=lambda x: x['similarity'])
                if best_llm_match['similarity'] > 0.6:
                    return {
                        'is_reusable': True,
                        'match_type': 'llm_semantic',
                        'mission_data': best_llm_match['data'],
                        'similarity': best_llm_match['similarity'],
                        'confidence': best_llm_match['similarity'] * 0.8
                    }

            # 没有找到合适的复用任务
            logger.info("未找到合适的复用任务")
            return {
                'is_reusable': False,
                'match_type': 'none',
                'mission_data': None,
                'similarity': 0.0,
                'confidence': 0.0
            }

        except Exception as e:
            logger.error(f"智能任务复用查找失败: {e}")
            return {
                'is_reusable': False,
                'match_type': 'error',
                'mission_data': None,
                'similarity': 0.0,
                'confidence': 0.0,
                'error': str(e)
            }

    def _find_fingerprint_matches(self, semantic_understanding: Dict) -> List[Dict]:
        """基于语义指纹查找匹配"""

        current_fingerprint = semantic_understanding.get('semantic_fingerprint', '')
        if not current_fingerprint:
            return []

        matches = []
        for _, row in self.missions_db.iterrows():
            stored_fingerprint = row.get('semantic_fingerprint', '')
            if stored_fingerprint and self._calculate_fingerprint_similarity(current_fingerprint, stored_fingerprint) > 0.8:
                matches.append({
                    'data': row.to_dict(),
                    'similarity': self._calculate_fingerprint_similarity(current_fingerprint, stored_fingerprint)
                })

        return matches

    def _calculate_fingerprint_similarity(self, fp1: str, fp2: str) -> float:
        """计算语义指纹相似度"""
        if fp1 == fp2:
            return 1.0

        # 分割指纹组件
        parts1 = fp1.split('#')
        parts2 = fp2.split('#')

        if len(parts1) != len(parts2):
            return 0.0

        similarities = []
        for p1, p2 in zip(parts1, parts2):
            if p1 == p2:
                similarities.append(1.0)
            elif '|' in p1 or '|' in p2:
                # 处理包含多个项目的指纹部分
                items1 = set(p1.split('|')) if '|' in p1 else {p1}
                items2 = set(p2.split('|')) if '|' in p2 else {p2}
                intersection = len(items1 & items2)
                union = len(items1 | items2)
                similarities.append(intersection / union if union > 0 else 0.0)
            else:
                similarities.append(0.0)

        return sum(similarities) / len(similarities) if similarities else 0.0

    def _find_feature_matches(self, semantic_understanding: Dict) -> List[Dict]:
        """基于特征查找匹配"""

        current_features = semantic_understanding.get('extracted_features', {})
        if not current_features:
            return []

        matches = []
        for _, row in self.missions_db.iterrows():
            try:
                stored_features_str = row.get('extracted_features', '{}')
                stored_features = json.loads(stored_features_str) if stored_features_str else {}

                similarity = self._calculate_feature_similarity(current_features, stored_features)
                if similarity > 0.6:
                    matches.append({
                        'data': row.to_dict(),
                        'similarity': similarity
                    })
            except Exception as e:
                logger.warning(f"特征匹配计算失败: {e}")
                continue

        return matches

    def _calculate_feature_similarity(self, features1: Dict, features2: Dict) -> float:
        """计算特征相似度"""

        similarity_scores = []

        # 对象数量相似度
        count1 = features1.get('object_count', 0)
        count2 = features2.get('object_count', 0)
        if count1 > 0 or count2 > 0:
            count_sim = 1.0 - abs(count1 - count2) / max(count1, count2, 1)
            similarity_scores.append(count_sim)

        # 对象类型相似度
        types1 = set(features1.get('object_types', []))
        types2 = set(features2.get('object_types', []))
        if types1 or types2:
            type_sim = len(types1 & types2) / len(types1 | types2)
            similarity_scores.append(type_sim)

        # 主要目标相似度
        goal1 = features1.get('primary_goal', '')
        goal2 = features2.get('primary_goal', '')
        if goal1 and goal2:
            goal_sim = 1.0 if goal1 == goal2 else 0.0
            similarity_scores.append(goal_sim)

        # 复杂度相似度
        complexity1 = features1.get('complexity_level', 'medium')
        complexity2 = features2.get('complexity_level', 'medium')
        complexity_sim = 1.0 if complexity1 == complexity2 else 0.5
        similarity_scores.append(complexity_sim)

        return sum(similarity_scores) / len(similarity_scores) if similarity_scores else 0.0

    def _find_llm_semantic_matches(self, semantic_understanding: Dict) -> List[Dict]:
        """使用LLM进行语义匹配"""

        matches = []

        # 限制候选数量，避免过多LLM调用
        candidate_missions = self.missions_db.head(20).to_dict('records')

        for mission_data in candidate_missions:
            try:
                stored_understanding_str = mission_data.get('semantic_understanding', '{}')
                stored_understanding = json.loads(stored_understanding_str) if stored_understanding_str else {}

                # 使用语义理解模块进行比较
                similarity = self.semantic_understanding.compare_semantic_similarity(
                    semantic_understanding, stored_understanding
                )

                if similarity > 0.5:
                    matches.append({
                        'data': mission_data,
                        'similarity': similarity
                    })

            except Exception as e:
                logger.warning(f"LLM语义匹配计算失败: {e}")
                continue

        return matches

    def _select_best_fingerprint_match(self, matches: List[Dict], current_semantic: Dict) -> Dict:
        """选择最佳指纹匹配"""
        return max(matches, key=lambda x: x['similarity'])

    def _select_best_feature_match(self, matches: List[Dict], current_semantic: Dict) -> Dict:
        """选择最佳特征匹配"""
        # 优先选择成功率高的匹配
        for match in matches:
            success_rate = match['data'].get('success_rate', 0.0)
            match['adjusted_similarity'] = match['similarity'] * (0.5 + 0.5 * success_rate)

        return max(matches, key=lambda x: x['adjusted_similarity'])

    def _find_similar_mission(self, semantic_understanding: Dict) -> Optional[str]:
        """查找相似任务（用于避免重复存储）"""

        current_fingerprint = semantic_understanding.get('semantic_fingerprint', '')
        if not current_fingerprint:
            return None

        for _, row in self.missions_db.iterrows():
            stored_fingerprint = row.get('semantic_fingerprint', '')
            if stored_fingerprint == current_fingerprint:
                return row['mission_id']

        return None

    def _update_existing_mission(self, mission_id: str, new_data: Dict, execution_result: Dict) -> None:
        """更新现有任务"""

        try:
            # 找到要更新的任务
            mask = self.missions_db['mission_id'] == mission_id
            if not mask.any():
                return

            # 更新使用统计
            current_data = self.missions_db[mask].iloc[0]
            current_count = current_data.get('usage_count', 0)
            current_success_rate = current_data.get('success_rate', 0.0)
            current_avg_time = current_data.get('avg_execution_time', 0.0)

            new_success_rate = execution_result.get('success_rate', 0.0)
            new_execution_time = execution_result.get('execution_time', 0.0)

            # 计算新的平均值
            updated_count = current_count + 1
            updated_success_rate = (current_success_rate * current_count + new_success_rate) / updated_count
            updated_avg_time = (current_avg_time * current_count + new_execution_time) / updated_count

            # 更新数据
            self.missions_db.loc[mask, 'usage_count'] = updated_count
            self.missions_db.loc[mask, 'success_rate'] = updated_success_rate
            self.missions_db.loc[mask, 'avg_execution_time'] = updated_avg_time
            self.missions_db.loc[mask, 'last_used'] = datetime.now().isoformat()

            # 保存到文件
            self.missions_db.to_csv('./data/memory/missions/missions_database_enhanced.csv', index=False)
            logger.info(f"任务{mission_id}统计信息已更新")

        except Exception as e:
            logger.error(f"任务更新失败: {e}")

    def _generate_mission_id(self, instruction: str, semantic_understanding: Dict) -> str:
        """生成任务ID"""
        # 使用指令和语义指纹生成唯一ID
        content = f"{instruction}_{semantic_understanding.get('semantic_fingerprint', '')}_{datetime.now().isoformat()}"
        return hashlib.md5(content.encode()).hexdigest()[:12]

    def get_memory_statistics(self) -> Dict[str, Any]:
        """获取记忆系统统计信息"""

        try:
            stats = {
                'missions_count': len(self.missions_db),
                'subtasks_count': len(self.subtasks_db) if hasattr(self, 'subtasks_db') else 0,
                'atomic_tasks_count': len(self.atomic_tasks_db) if hasattr(self, 'atomic_tasks_db') else 0,
                'average_success_rate': self.missions_db['success_rate'].mean() if len(self.missions_db) > 0 else 0.0,
                'most_used_complexity': self.missions_db['complexity_level'].mode().iloc[0] if len(self.missions_db) > 0 else 'unknown',
                'total_usage_count': self.missions_db['usage_count'].sum() if len(self.missions_db) > 0 else 0,
                'last_updated': datetime.now().isoformat()
            }

            return stats

        except Exception as e:
            logger.error(f"统计信息获取失败: {e}")
            return {'error': str(e)}

    def cleanup_old_memories(self, days_threshold: int = 30) -> int:
        """清理旧的记忆数据"""

        try:
            cutoff_date = datetime.now().timestamp() - (days_threshold * 24 * 3600)

            # 转换created_at为时间戳进行比较
            def parse_date(date_str):
                try:
                    return datetime.fromisoformat(date_str.replace('Z', '+00:00')).timestamp()
                except:
                    return 0

            # 标记要删除的记录
            mask = self.missions_db['created_at'].apply(parse_date) < cutoff_date
            old_count = mask.sum()

            if old_count > 0:
                # 保留成功率高的记忆
                high_success_mask = self.missions_db['success_rate'] >= 0.8
                keep_mask = ~mask | high_success_mask

                self.missions_db = self.missions_db[keep_mask]
                self.missions_db.to_csv('./data/memory/missions/missions_database_enhanced.csv', index=False)
                logger.info(f"清理了{old_count}条旧记忆记录")

            return old_count

        except Exception as e:
            logger.error(f"记忆清理失败: {e}")
            return 0

    def find_atomic_tasks_by_subtask(self, subtask_text: str) -> Optional[List[str]]:
        """
        [Phase 1 New Interface]
        根据子任务文本描述查找已存储的原子飞行指令。

        逻辑说明：
        1. 标准化文本（转小写，去空格）。
        2. 计算 MD5 指纹（这就是我们的查找键）。
        3. 去 subtasks_db 表里找这个指纹。
        4. 如果找到了，把 'flight_commands' 字段里的字符串解析回列表返回。
        """
        try:
            # 1. 计算简单的文本指纹
            normalized_text = subtask_text.lower().strip()
            text_fingerprint = hashlib.md5(normalized_text.encode('utf-8')).hexdigest()

            # 2. 检查数据库是否存在
            if not hasattr(self, 'subtasks_db') or self.subtasks_db.empty:
                return None

            # 3. 查找匹配记录
            # 注意：我们假设数据库里有 'semantic_fingerprint' 这个列
            match = self.subtasks_db[self.subtasks_db['semantic_fingerprint'] == text_fingerprint]

            if not match.empty:
                # 获取最新的一条记录
                record = match.iloc[-1]
                commands_str = record.get('flight_commands')

                # 空值检查
                if pd.isna(commands_str) or not commands_str:
                    return None

                # 4. 解析存储的字符串列表
                try:
                    if isinstance(commands_str, str):
                        # 兼容处理：有时候存进去的是单引号，JSON需要双引号
                        return json.loads(commands_str.replace("'", '"'))
                    elif isinstance(commands_str, list):
                        return commands_str
                except Exception as parse_e:
                    logger.warning(f"指令解析失败: {parse_e}")
                    return None

            return None

        except Exception as e:
            logger.error(f"查找子任务指令失败: {e}")
            return None

    def save_subtask_execution(self, subtask_text: str, atomic_commands: List[str]) -> bool:
        """
        [Phase 1 New Interface]
        将新生成的子任务及其对应的原子指令存入数据库。

        逻辑说明：
        1. 同样计算文本指纹。
        2. 将指令列表转成 JSON 字符串（方便存 CSV）。
        3. 构造一行新数据，追加到 subtasks_db 中。
        4. 立即保存到磁盘文件。
        """
        try:
            # 1. 准备数据
            normalized_text = subtask_text.lower().strip()
            text_fingerprint = hashlib.md5(normalized_text.encode('utf-8')).hexdigest()

            # 将列表转换为字符串存储
            commands_json = json.dumps(atomic_commands, ensure_ascii=False)

            new_record = {
                'subtask_id': f"sub_{text_fingerprint[:8]}_{int(datetime.now().timestamp())}",
                'semantic_description': subtask_text,
                'semantic_fingerprint': text_fingerprint,
                'flight_commands': commands_json, # 核心数据：具体的指令
                'created_at': datetime.now().isoformat(),
                'success_rate': 1.0,
                'execution_count': 1
            }

            # 2. 存入 DataFrame
            new_df = pd.DataFrame([new_record])

            # 3. 追加保存
            if not hasattr(self, 'subtasks_db'):
                self.subtasks_db = new_df
            else:
                self.subtasks_db = pd.concat([self.subtasks_db, new_df], ignore_index=True)

            # 4. 写入文件 (请确保这个路径与你 __init__ 里定义的路径一致)
            save_path = './data/memory/subtasks/subtasks_database_enhanced.csv'

            # 确保目录存在
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            self.subtasks_db.to_csv(save_path, index=False)

            # [Phase 10] 填充原子任务表
            self._populate_atomic_db(new_record['subtask_id'], atomic_commands)

            logger.info(f"[Saved] 子任务已存储: {subtask_text[:30]}...")
            return True

        except Exception as e:
            logger.error(f"[Error] 存储子任务失败: {e}")
            return False

    def _populate_atomic_db(self, subtask_id: str, commands: List[str]):
        """
        [Phase 10 Helper] 辅助填充原子任务表，保持数据完整性。
        """
        try:
            atomic_records = []
            for i, cmd in enumerate(commands):
                atomic_records.append({
                    'atomic_task_id': f"{subtask_id}_atom_{i}",
                    'parent_subtask_id': subtask_id,
                    'flight_commands': cmd,
                    'created_at': datetime.now().isoformat()
                })

            if atomic_records:
                new_df = pd.DataFrame(atomic_records)
                if not hasattr(self, 'atomic_tasks_db') or self.atomic_tasks_db is None:
                     self.atomic_tasks_db = new_df
                else:
                     self.atomic_tasks_db = pd.concat([self.atomic_tasks_db, new_df], ignore_index=True)

                save_path = './data/memory/atomic_tasks/atomic_tasks_database_enhanced.csv'
                os.makedirs(os.path.dirname(save_path), exist_ok=True)
                self.atomic_tasks_db.to_csv(save_path, index=False)

        except Exception as e:
            logger.warning(f"原子表填充失败（不影响主流程）: {e}")

    def find_mission_by_text(self, instruction: str) -> Optional[List[str]]:
        """
        [Phase 10 New] 任务级快速查重。
        """
        try:
            fingerprint = hashlib.md5(instruction.lower().strip().encode('utf-8')).hexdigest()

            if not hasattr(self, 'missions_db') or self.missions_db.empty:
                return None

            match = self.missions_db[self.missions_db['semantic_fingerprint'] == fingerprint]

            if not match.empty:
                record = match.iloc[-1]
                plan_str = record.get('flight_plan')
                if plan_str:
                    try:
                        return json.loads(plan_str)
                    except:
                        return None
            return None
        except Exception as e:
            logger.error(f"任务级查找失败: {e}")
            return None

    def save_mission_execution(self, instruction: str, full_flight_plan: List[str]) -> None:
        """
        [Phase 10 New] 存储完整任务记录。
        """
        try:
            fingerprint = hashlib.md5(instruction.lower().strip().encode('utf-8')).hexdigest()

            new_record = {
                'mission_id': f"mis_{fingerprint[:8]}_{int(datetime.now().timestamp())}",
                'instruction': instruction,
                'semantic_fingerprint': fingerprint,
                'flight_plan': json.dumps(full_flight_plan, ensure_ascii=False),
                'created_at': datetime.now().isoformat(),
                'success_rate': 1.0,
                'usage_count': 1
            }

            new_df = pd.DataFrame([new_record])

            if not hasattr(self, 'missions_db') or self.missions_db is None:
                self.missions_db = new_df
            else:
                self.missions_db = pd.concat([self.missions_db, new_df], ignore_index=True)

            save_path = './data/memory/missions/missions_database_enhanced.csv'
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            self.missions_db.to_csv(save_path, index=False)

            logger.info(f"💾 [Mission Saved] 任务级记忆已保存")

        except Exception as e:
            logger.error(f"任务存储失败: {e}")