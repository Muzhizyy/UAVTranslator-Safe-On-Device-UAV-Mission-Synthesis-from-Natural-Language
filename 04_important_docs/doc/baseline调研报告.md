#
**可以**。其“IR + 规划器 + 反馈修正”的框架与 UAV-MemTune 非常匹配。

**需做的改动（适配点）**
1. 中间表示替换为你的 **Mission IR**。  
2. 语法/语义检查替换为 `validator` 输出（结构化错误）。  
3. 规划器替换为：`Mission IR → grounded_plan → compile → commands`。  
4. 反馈 loop 限制迭代次数（建议 2~4 次）。  
5. 输出统一为 GUIDED/WAIT。

**可测指标**
- MSR / TCR / Violation  
 - LLM calls 增量  
 - 修正次数 vs 成功率

**预期强弱点**
 - **强**：复杂约束、长指令更稳。  
 - **弱**：多轮调用成本高。

**依赖风险**
 - 原 repo 依赖 OpenAI API + Gurobi；需替换为本地 LLM 接口。

---

# 报告 2：ISR-LLM（ICRA 2024）

**开源与入口**
 - 仓库：`ma-labo/ISR-LLM`  
 - 路径：`UAV-MemTune/baseline/ISR-LLM`  
 - 入口：`main.py`

**方法详解**
 - 包含 Translator / Planner / Validator 三模块。  
 - 多种模式：无翻译、无反馈、自反馈、外部验证反馈。  
 - 通过迭代 refinement，提升计划有效性。

**能否作为 baseline**
**可以**。与 AutoTAMP 类似，但更强调验证器驱动的 refinement。

**需做的改动**
1. Translator 输出替换为 Mission IR。  
2. Planner 替换为 IR→grounded_plan→commands。  
3. Validator 替换为你的 `validator`（输出结构化错误）。  
4. 反馈语句改成 “定位到步骤/目标”的短提示，避免噪声。

**可测指标**
 - MSR / TCR / Violation  
 - refine 次数 vs 成功率  
 - LLM calls / latency

**预期强弱点**
 - **强**：对结构性错误修正效果明显。  
 - **弱**：依赖 prompt 质量，多轮调用成本高。

---

# 报告 3：LLM‑PDDL‑Agent 风格（ICRA 2024）

**开源情况**
 - 未找到明确“LLM‑PDDL‑Agent”官方仓库。  
 - 可行替代：`llm4pddl`（LLM+PDDL 规划参考实现）。

**替代参考仓库**
 - `Learning-and-Intelligent-Systems/llm4pddl`  
 - 路径：`UAV-MemTune/baseline/llm4pddl`

**方法详解（风格要点）**
 - LLM 将语言转为 PDDL problem/domain。  
 - 经典 planner 求解 plan。  
 - plan 再转为低层执行序列。

**能否作为 baseline**
**可以**（采用简化 PDDL domain 版本）。

**需做的改动**
1. 设计轻量 PDDL domain：  
   - action: `visit(obj)` / `wait(t)` / `return_home`  
   - goal: 覆盖 required_visits  
2. LLM 负责 NL→PDDL problem。  
3. PDDL plan → 你的 grounded + compiler → GUIDED/WAIT。  
4. 几何约束（NFZ/ALT）留给你的 motion 层处理。

**可测指标**
 - MSR / TCR  
 - Violation  
 - DR（若 shortest_path）

**预期强弱点**
 - **强**：for-each / repeat 等结构性任务很稳。  
 - **弱**：需要额外 PDDL domain 与编译器。

---

# 报告 4：LLMFP（ICLR 2025）

**开源与入口**
 - 仓库：`yih301/LLMFP`  
 - 路径：`UAV-MemTune/baseline/LLMFP`  
 - 入口：`pipelines/combinatorial/test_*.py`

**方法详解**
 - LLM 将任务形式化为优化问题（变量/约束/目标）。  
 - 使用 Z3/OR-Tools 求解最优解。  
 - 输出结构化解（可再映射到执行序列）。

**能否作为 baseline**
**可以，并且非常适合 shortest_path 子集**。

**需做的改动**
1. LLM 输出受限 JSON：`targets / order_constraints / objective`。  
2. 构造 cost 矩阵（考虑 detour 与 NFZ）。  
3. OR-Tools 求访问顺序。  
4. 编译为 GUIDED/WAIT。

**可测指标**
 - DR / OPL / Suboptimal  
 - Violation  
 - 求解器耗时

**预期强弱点**
 - **强**：路径效率很高，结果稳定。  
 - **弱**：LLM 需稳定输出结构化 JSON。

---

# 报告 5：LLM‑Planner（ICCV 2023）

**开源与入口**
 - 仓库：`OSU-NLP-Group/LLM-Planner`  
 - 路径：`UAV-MemTune/baseline/LLM-Planner`  
 - 入口：`hlp/hlp_planner.py`（高层规划），`e2e/`（端到端）

**方法详解**
 - kNN 检索相似任务示例。  
 - 将示例放入 prompt，约束 LLM 输出到可执行分布。  
 - 可输出高层 plan，再由控制器执行。

**能否作为 baseline**
**可以**。尤其适合作为检索增强类 baseline。

**需做的改动**
1. 用你的 SFT 数据建立 kNN 检索库（instruction embedding）。  
2. Prompt 中加入 K 个示例：  
   `instruction + constraints + catalog → commands`  
3. 输出直接为 GUIDED/WAIT。  
4. 失败可用 validator + repair 1 次。

**可测指标**
 - MSR / TCR / Violation  
 - LLM calls / latency  
 - 与 Flat‑RAG / Hier‑Memory 对比

**预期强弱点**
 - **强**：不需训练、实现快、格式稳定。  
 - **弱**：长指令/嵌套结构仍易错。

---

# 报告 6：MapGPT（ACL 2024）

**开源与入口**
 - 仓库：`chen-judge/MapGPT`（ACL 2024）  
 - 路径：`UAV-MemTune/baseline/MapGPT-chen-judge`  
 - 入口：`vln/main_gpt.py`, `scripts/gpt4o.sh`

**方法详解**
 - 构建地图/拓扑图（节点与关系）。  
 - LLM 在图上进行全局规划或逐步选择。  
 - 结合 path planning 算法完成导航。

**能否作为 baseline**
**可以**。UAV 俯视图天然适合“节点+拓扑”表达。

**需做的改动**
1. 构建拓扑图：节点=object instances + home。  
2. 边属性：直线距离/是否穿越 NFZ/detour 距离估计。  
3. LLM 输出访问序列或下一节点策略。  
4. 路径规划器生成 GUIDED/WAIT。

**可测指标**
 - DR / OPL / Violation  
 - MSR / TCR  
 - LLM calls

**预期强弱点**
 - **强**：全局规划能力强，适合复杂地图。  
 - **弱**：需要构建图与代价估计，工程量中等。

---

# 报告 7：Reflexion（NeurIPS 2023）

**开源与入口**
 - 仓库：`noahshinn/reflexion`  
 - 路径：`UAV-MemTune/baseline/reflexion`  
 - 入口：`alfworld_runs/run_reflexion.sh`（思路可迁移）

**方法详解**
 - 执行失败后生成“反思”文本。  
 - 反思写入 prompt，下一次规划时显式引用。  
 - 可多次迭代，形成 verbal RL。

**能否作为 baseline**
**可以**。适合作为“文本记忆”对照 baseline。

**需做的改动**
1. 生成 commands → validator 检查。  
2. 失败时用错误类型生成反思（可模板化或由 LLM 生成）。  
3. 将反思注入 prompt，最多再尝试 1~2 次。  
4. 可选：跨任务累积反思做 memory baseline。

**可测指标**
 - MSR / TCR / Violation  
 - Reflexion 次数与收益  
 - LLM calls 增量

**预期强弱点**
 - **强**：实现简单，能提升合规率。  
 - **弱**：记忆是纯文本，不可组合复用。

---

## 8. 总结与推荐优先级

**优先级 1（最高含金量 + 适配最稳）**
1. AutoTAMP  
2. ISR‑LLM  
3. LLMFP

**优先级 2（检索/地图类对照）**
4. LLM‑Planner  
5. MapGPT

**优先级 3（低成本记忆对照）**
6. Reflexion

下一步若进入实现阶段，可先打通 AutoTAMP / ISR‑LLM / LLMFP 适配器，再补齐检索与反思类 baseline。
