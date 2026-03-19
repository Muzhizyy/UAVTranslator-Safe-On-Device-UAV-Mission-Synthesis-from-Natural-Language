# Baseline 改造方案与目标（继任者说明书）

> 用途：给继任者一份“可以直接照着落地”的 baseline 改造说明书。  
> 说明：本文件是**“改造方案 + 目标 + 交付/验收”**的完整版本，配合 `doc/baseline实现详细计划.md` 使用。  
> 前提：全部 baseline 都必须遵守统一 I/O、统一 validator、统一公平性约束。

---

## 0. 项目与基准任务约束（必须先读）

### 0.1 统一输入（所有 baseline 强制一致）
- `user_instruction`：自然语言任务描述  
- `constraints_context`：  
  - 高度范围 `altitude_m: {min,max}`  
  - 禁飞区 `avoid_zones: polygon[]`  
  - 是否最短路 `optimize_for: none|shortest_path`  
- `object_catalog / grounded targets`：对象类别 + 精确坐标 `center_xy`（必须用原值，不允许 rounding）  
- `image_path` 可选（仅 UAV-VLA 类可能使用）

### 0.2 统一输出（必须满足）
- 只能输出 **JSON list[str]**  
  - 形如 `["GUIDED X Y ALT", "WAIT T", ...]`  
  - 禁止 `TAKEOFF/LAND/RTL/ARM`  
- 解析失败：返回 `[]` 且 `parse_ok=False`  
- `ALT` 默认 100，并按约束 clamp  
- 任何 baseline 产出的最终 commands 都必须过同一套 `validator`

### 0.3 统一公平性约束
- 不允许走 HTTP/POST（仅本地函数调用）  
- JSON 修复最多 1 次  
- 多次调用 LLM 的 baseline（AutoTAMP/Reflexion/MapGPT 等）统一限制最大迭代 `N<=3`  
- 全部 logs/errors/artifacts 用英文  
- 评测指标统一：MSR/TCR/Violation/DR/LLM Calls/Latency 等

---

## 1. 统一落地接口（继任者必须遵守）

> 详细结构见 `doc/baseline实现详细计划.md`，这里只给关键约束。

- **MissionInput**：评测脚本构造的统一输入对象  
- **BaselineResult**：每个 baseline 统一输出结构  
- **ChatLLM**：本地 Qwen 统一接口（只调用 `chat()`）  
- **MemoryState**：只给 session 评测使用（L1/L2/Writeback）

---

## 2. Baseline 清单（必须全部覆盖）

### 2.1 外部论文/系统 Baseline
- **UAV-VLA**（已在 `baselline/UAV-VLA`）  
- **UAV-VLPA\***（已在 `baselline/UAV-VLPA`）  
- **AutoTAMP-style**（ICRA 2024）  
- **ISR-LLM / LLM-PDDL-Agent**（ICRA 2024）  
- **LLMFP**（ICLR 2025）  
- **LLM-Planner**（ICCV 2023）  
- **MapGPT**（ACL 2024）  
- **Reflexion**（NeurIPS 2023）

### 2.2 内部实现 Baseline（必须落地）
- **LLM-Direct**  
- **LLM-CoT-Direct**  
- **Flat-RAG-Direct**  
- **LLM-Direct-Guarded**  
- **LLM+Tool-TSP**  
- **Oracle-Compiler**

### 2.3 Ours 相关消融（用于消融表）
- `ours_base_nomem`、`ours_sft_nomem`、`ours_sft_safety_nomem`、`ours_full_nomem`、`ours_full_mem`、`ours_full_mem_flat`

---

## 3. 每个 Baseline 的改造方案与目标（逐项详细说明）

> 以下结构统一为：**目标** → **适配策略** → **改造步骤** → **评测要点** → **验收标准**

---

### 3.1 UAV-VLA（外部系统）

**目标**  
验证“端到端 VLM 直接生成”在 UAV 俯视图任务中的强弱点，对比我们的结构化 IR 与记忆方法。

**适配策略**  
- 输入：优先 `image_path` + `instruction`，无图时退化为 `object_inventory`  
- 输出：将其动作序列映射为 `GUIDED/WAIT`，不允许额外原语  
- 禁止调用外部 API，全部替换为本地 Qwen-VL/Qwen

**改造步骤**  
1. 定位 UAV-VLA 主入口脚本，封装为 `run_uav_vla(mi, llm)`  
2. 设计 **视觉适配器**：  
   - 若存在图像 → 使用 Qwen-VL 生成 “对象清单+坐标+访问顺序”  
   - 若无图像 → 直接用 `object_inventory` 作为输入  
3. 设计 **动作映射器**：  
   - 若原输出是 waypoint list → 逐个转 `GUIDED X Y ALT`  
   - 若原输出是文本 → 按正则抽取坐标/等待时间  
4. 输出统一进入 validator；失败不强行修补（仅允许 JSON 修复 1 次）

**评测要点**  
MSR/TCR/Violation + LLM Calls/Latency，重点关注安全违规与长指令失败。

**验收标准**  
- 能在 test_s/test_l/test_c 全集跑完  
- 输出严格 JSON list 且不含 forbidden tokens  
- 评测脚本无异常中断

---

### 3.2 UAV-VLPA\*（外部系统）

**目标**  
作为“经典规划增强”强 baseline，对比我们在安全/效率上的系统优势。

**适配策略**  
- LLM 负责解析目标集合  
- 经典规划（TSP/A*/绕飞）负责顺序与路径  
- 输出统一编译为 `GUIDED/WAIT`

**改造步骤**  
1. 找到 UAV-VLPA 的入口与规划模块  
2. 统一输入结构：用 `object_inventory + constraints + instruction`  
3. 复用项目内 deterministic planner（若已有）  
4. 输出通过 `compile_grounded_to_commands` 统一格式  
5. 记录路径效率指标（DR/OPL）

**评测要点**  
路径效率强，但语言结构理解可能弱；对 shortest_path 子集最关键。

**验收标准**  
- shortest_path 子集 DR 明显优于 LLM-Direct  
- 违规率低于 LLM-Direct

---

### 3.3 AutoTAMP-style（ICRA 2024）

**目标**  
验证“LLM→结构化 IR→规划反馈迭代”能显著提升长/复杂指令的合规率。

**适配策略**  
把 AutoTAMP 的中间表示替换成 **Mission IR**，用 validator 反馈替代规划器错误信息。

**改造步骤**  
1. LLM 生成 Mission IR（系统 prompt 使用 `PROMPT_PLANNER_IR_V2`）  
2. `build_grounded_plan` → `compile_grounded_to_commands`  
3. validator 若失败 → 生成 **结构化错误反馈**（含错误类型+出错步骤索引）  
4. 将反馈拼入 LLM prompt 重写 IR（最多 2~3 次）  
5. 最终 commands 返回

**评测要点**  
重点看 test_l/test_c 的成功率提升与违规下降。

**验收标准**  
- 失败反馈可定位到步骤  
- 迭代次数严格受控  
- 相比 LLM-Direct 有稳定提升

---

### 3.4 ISR-LLM / LLM-PDDL-Agent（ICRA 2024）

**目标**  
用“PDDL 规划 + 自我精炼”证明结构化符号规划在任务覆盖上的优势。

**适配策略**  
- PDDL 仅表达 **访问顺序/重复/覆盖**  
- 几何层（NFZ/最短路）继续用现有 motion layer  
- LLM 生成 PDDL problem，planner 解 plan，最后编译为 commands

**改造步骤**  
1. 使用 `doc/uav_pddl_domain.pddl` + `uav_pddl_problem_template.pddl`  
2. LLM 输出 problem 实例（对象、初始、目标）  
3. 调用 planner（pyperplan 或 fast-downward）求解  
4. 规划结果转为 `visit(obj)` 序列  
5. 每个 visit 调 `compile_grounded_to_commands` 生成 GUIDED  
6. validator 报错 → 反馈给 LLM 重写 problem（最多 2 次）

**评测要点**  
结构性任务（repeat/for-each）成功率高，可能牺牲效率。

**验收标准**  
- PDDL 生成稳定、planner 无崩溃  
- 输出 commands 100% 可解析

---

### 3.5 LLMFP（ICLR 2025）

**目标**  
在 shortest_path 子集上构建“形式化优化求解”强基线，强化 DR 指标。

**适配策略**  
让 LLM 输出 **受限 JSON 形式化**（不是任意代码），用 OR-Tools/CP-SAT 求解访问顺序。

**改造步骤**  
1. LLM 输出 JSON：  
   - `targets`、`order_constraints`、`objective`  
2. 构建 cost matrix：  
   - 直线距离  
   - 若穿越 NFZ，则用 `compute_detour_if_needed` 得到代价  
3. OR-Tools Routing/CP-SAT 求解访问序  
4. 调 `compile_grounded_to_commands` 输出  
5. 验证 + 统计 DR

**评测要点**  
DR/OPL 表现强，语义解析可能弱于 LLM-Planner。

**验收标准**  
- shortest_path 子集 DR 接近 1  
- 违规率不高于 UAV-VLPA\*

---

### 3.6 LLM-Planner（ICCV 2023）

**目标**  
构建检索增强 baseline，评估“few-shot + 结构化输出”对任务生成的提升。

**适配策略**  
用本地 dataset 作为检索库，KNN 检索 top-K 示例，拼入 prompt。

**改造步骤**  
1. 用训练集构建 embedding 索引（SBERT 或本地 embedding）  
2. 检索 top-K 示例 `(instruction, constraints, object_inventory -> commands)`  
3. prompt 拼接示例 + 当前输入  
4. 输出 commands → JSON 修复 1 次  
5. 通过 validator

**评测要点**  
格式稳定性提升，但对复杂约束/长指令可能仍不稳。

**验收标准**  
- JSON parse 失败率明显下降  
- 与 LLM-Direct 相比成功率提升

---

### 3.7 MapGPT（ACL 2024）

**目标**  
验证“拓扑图 + LLM 全局规划”在 UAV 俯视图任务上的可行性。

**适配策略**  
将 UAV 俯视图转成图结构，LLM 选择访问序或下一节点。

**改造步骤**  
1. 构建图：  
   - 节点：object instances + home  
   - 边：kNN 或可见性边  
   - 边特征：直线距离 / 是否穿越 NFZ / detour 估计  
2. LLM 输出访问序列或逐步 next-node  
3. 按序调用 `compile_grounded_to_commands`  
4. validator 检查，必要时迭代 1~2 次

**评测要点**  
对多目标路径规划更强；对语义指令解析可能依赖 prompt 质量。

**验收标准**  
- 可输出完整访问序  
- 能覆盖 required targets

---

### 3.8 Reflexion（NeurIPS 2023）

**目标**  
通过“错误反思记忆”提升合规性与成功率，作为 memory 对比基线。

**适配策略**  
让 LLM 在失败后生成反思文本，下一次生成时显式引用。

**改造步骤**  
1. 直接生成 commands  
2. validator 失败 → 生成 structured reflection（或模板）  
3. 将 reflection + failure report 插入下一次 prompt  
4. 最多 2 次迭代  
5. 可跨样本累计 reflection（形成全局反思记忆）

**评测要点**  
关注违规下降与 success 提升；calls/latency 可能增加。

**验收标准**  
- 反思内容可对齐错误类型  
- 相比 LLM-Direct，违规率下降

---

### 3.9 LLM-Direct（内部基线）

**目标**  
作为最弱 baseline，用于衡量改造提升幅度。

**适配策略**  
单次 LLM 直接输出 commands，严格 JSON list。

**改造步骤**  
1. Prompt = `PROMPT_DIRECT_COMMANDS_V2`  
2. 输出解析，失败修复 1 次  
3. validator 评估

**验收标准**  
100% 有输出、不中断；作为下限参照。

---

### 3.10 LLM-CoT-Direct（内部基线）

**目标**  
验证 CoT 是否改善输出稳定性。

**适配策略**  
与 LLM-Direct 相同，只换 prompt。

**验收标准**  
与 LLM-Direct 结果可对比。

---

### 3.11 Flat-RAG-Direct（内部基线）

**目标**  
验证朴素检索对格式与局部策略的帮助。

**适配策略**  
构建检索索引，few-shot 提示，输出 commands。

**改造步骤**  
1. 建索引（训练集样本 + teacher commands）  
2. top-K 检索  
3. few-shot 拼接  
4. 解析 + validator

**验收标准**  
JSON 错误率明显降低，且有可控 latency。

---

### 3.12 LLM-Direct-Guarded（内部基线）

**目标**  
评估“规则 guard”对违规修复的效果。

**适配策略**  
先生成，再用 deterministic guard 修补。

**改造步骤**  
1. 运行 LLM-Direct  
2. guard：JSON 修复 / ALT clamp / NFZ detour  
3. 不做 missing_target 修复  
4. validator 统计

**验收标准**  
违规率下降，但成功率不显著上升。

---

### 3.13 LLM+Tool-TSP（内部基线）

**目标**  
评估“LLM 负责语义 + 工具求解路径”的混合方案。

**适配策略**  
LLM 产生 IR 或目标集合，工具完成顺序与路径。

**改造步骤**  
1. LLM 输出 IR / targets  
2. deterministic TSP/shortest_path 选择访问顺序  
3. `compile_grounded_to_commands` 输出  
4. validator 评估

**验收标准**  
DR 明显优于 LLM-Direct，违规率低。

---

### 3.14 Oracle-Compiler（内部上界）

**目标**  
给出理论上限，用于 sanity check。

**适配策略**  
直接使用 `oracle_grounded_plan` 编译。

**验收标准**  
解析 100% 成功，违规接近 0（除非数据有噪声）。

---

## 4. 统一交付与验收清单（继任者必须完成）

1. 所有 baseline 注册到 `baselines/registry.py`  
2. 每个 baseline 必须返回完整 `BaselineResult`  
3. 在 `test_s/test_l/test_c` 全量跑通（无崩溃）  
4. 输出统一为 JSON list[str]  
5. Session 测试：memory 基线能跑、hit rate 可统计  
6. 生成对比表格：成功率 / 违规率 / DR / calls / latency  
7. 生成失败分析：最常见 3 类错误

---

## 5. 关键风险与补救

- **JSON 格式崩溃**：强制 1 次修复，超过即判失败  
- **坐标精度错误**：禁止 rounding，直接用 `center_xy`  
- **多次调用不公平**：迭代次数写死在配置  
- **detour 逻辑不一致**：必须复用 `utils/dataset_collector_v2_fixed.py`  
- **外部 baseline 输出不兼容**：用适配器转为 GUIDED/WAIT

---

## 6. 继任者落地路线图（推荐顺序）

1. 先实现 **内部基线**（LLM-Direct/CoT/Flat-RAG/Guarded/Tool/Oracle）  
2. 再接入 **UAV-VLA / UAV-VLPA\***  
3. 最后实现 **AutoTAMP / ISR-LLM / LLMFP / MapGPT / Reflexion**  
4. 每实现 1 个 baseline，就跑一次小规模测试，避免后期堆积 bug

---

## 7. 结语（给继任者）

这份文档的目的不是“复述论文”，而是保证你接手后可以**按步骤落地、按指标验收**。  
如果你只能保留一份文档，请保留这份 `baseline总结.md`，它是完整改造蓝图。
