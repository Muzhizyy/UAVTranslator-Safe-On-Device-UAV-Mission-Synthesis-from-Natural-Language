# Baseline 实现详细计划（细化版）

> 目的：把 `baseline方法生成指导.md` 的规格进一步细化为可执行的实现计划，供 Codex 直接按步骤落地。  
> 约束：本阶段不修改代码，只输出计划文档。

---

## 0. 目标与范围

### 0.1 目标
- 在 `UAV-MemTune` 内实现所有实验所需 baseline（A/B/C/D 类）。
- 所有 baseline 仅使用本地函数调用，禁止 HTTP/POST。
- 所有 baseline 输出一致的 `BaselineResult`，评测脚本只需统一入口调用。

### 0.2 范围与非目标
- 本计划只描述实现方案与落地顺序，不包含代码改动。
- 不改动外部方法源码，仅通过 wrapper 适配输入输出。
- 不新增无关功能（如 UI 或额外可视化）。

---

## 1. 统一接口与硬约束（全 baselines 必须遵守）

### 1.1 MissionInput（评测脚本构造）
```plain
MissionInput = {
  "scene_id": str,
  "mission_id": str,
  "turn_id": int | None,
  "instruction": str,
  "constraints": {
    "altitude_m": {"min": float|None, "max": float|None},
    "avoid_zones": [{"zone_id": str, "polygon": [[float,float], ...]}],
    "optimize_for": "none" | "shortest_path"
  },
  "object_inventory": [
     {
       "id": str, "category": str, "name": str|None,
       "dominant_color": str|None, "shape": str|None,
       "center_xy": [float,float],
       "bbox_px": [int,int,int,int] | None
     }, ...
  ],
  "image_path": str | None,
  "oracle_ir": dict | None,
  "oracle_grounded_plan": dict | None
}
```

### 1.2 BaselineResult（所有 baseline 返回）
```plain
BaselineResult = {
  "baseline_id": str,
  "scene_id": str,
  "mission_id": str,
  "turn_id": int|None,

  "commands": list[str],
  "parse_ok": bool,

  "artifacts": {
     "planner_ir": dict|None,
     "grounded_plan": dict|None,
     "memory_hits": dict|None,
     "raw_model_outputs": dict
  },

  "stats": {
     "llm_calls": int,
     "prompt_tokens": int,
     "completion_tokens": int,
     "latency_s": float
  },

  "errors": list[dict]
}
```

### 1.3 ChatLLM（统一本地模型接口）
```plain
class ChatLLM(Protocol):
    def chat(
        self,
        messages: list[dict],
        temperature: float,
        top_p: float,
        max_new_tokens: int,
        stop: list[str] | None = None,
        seed: int | None = None,
        adapter: str | None = None,
    ) -> dict:
        # returns {"text","prompt_tokens","completion_tokens","latency_s"}
```

### 1.4 MemoryState（用于 session 记忆评测）
```plain
class MemoryState(Protocol):
    def reset(self, session_id: str): ...
    def l1_retrieve(self, mi: MissionInput) -> dict: ...
    def l2_retrieve(self, nav_group: dict, mi: MissionInput, grounded: dict) -> dict: ...
    def writeback(self, mi: MissionInput, ir: dict, grounded: dict, commands: list[str]) -> None: ...
```

### 1.5 全局硬约束
- 输出必须是 `list[str]`；解析失败返回 `[]` 且 `parse_ok=False`。
- 仅允许 `GUIDED X Y ALT` / `WAIT T`。
- 坐标严格使用 `object_inventory.center_xy` 原值，禁止 rounding。
- 默认 `ALT=100`，并按约束 clamp。
- 禁用 `TAKEOFF/LAND/RTL/ARM`。
- `errors/artifacts` 使用英文文本，便于日志与分析统一。

---

## 2. Prompt 规范（统一来源）

### 2.1 直接复用
- `PROMPT_PLANNER_IR_V2`（Planner）
- `PROMPT_CODER_COMMANDS_V2`（Coder）

### 2.2 新增（必须提供完整文本）
**PROMPT_DIRECT_COMMANDS_V2**
```plain
Role: Drone Flight Control Expert.

Task:
Generate ATOMIC flight commands as a JSON list of strings.

Allowed commands ONLY:
- "GUIDED X Y ALT"
- "WAIT T"

Input will be a JSON object with:
- "user_instruction": natural language instruction
- "constraints": JSON with:
  - "altitude_m": {"min": number|null, "max": number|null}
  - "avoid_zones": list of {"zone_id": string, "polygon": [[x,y],...]}
  - "optimize_for": "none"|"shortest_path"
- "object_inventory": list of detected objects, each with:
  - "id", "category", "name" (optional), "dominant_color" (optional),
  - "center_xy": [X,Y] coordinates (use these in GUIDED commands)
  - "bbox_px" (optional)

Rules:
1) Infer which objects/points must be visited from the instruction.
2) Visit required targets by emitting "GUIDED X Y ALT" using the EXACT X/Y from object_inventory.center_xy (do NOT round).
3) Altitude:
   - Default ALT=100.
   - If constraints.altitude_m has both min and max, clamp ALT into [min, max].
4) No-fly zones:
   - Do NOT cross any polygon in constraints.avoid_zones.
   - If necessary, add extra GUIDED waypoints to detour around the zones.
5) If constraints.optimize_for == "shortest_path" OR the instruction asks to minimize travel distance:
   - Choose a visit order that approximately minimizes total travel distance.
6) Precision:
   - Copy X/Y EXACTLY. Do not round decimals.
7) Format:
   - Output JSON list ONLY. No markdown. No extra text.
8) Forbidden:
   - Do NOT output TAKEOFF, LAND, RTL, ARM.

Return JSON list of strings only.
```

**PROMPT_COT_DIRECT_COMMANDS_V2**
```plain
Role: Drone Flight Control Expert.

Task:
Generate ATOMIC flight commands as a JSON list of strings.

Allowed commands ONLY:
- "GUIDED X Y ALT"
- "WAIT T"

You MUST think step by step internally to avoid mistakes, but you MUST NOT output your reasoning.
Only output the final JSON list.

Input will be a JSON object with:
- "user_instruction"
- "constraints"
- "object_inventory"

Rules:
1) Infer required targets and constraints from the instruction and the input JSON.
2) Visit required targets using EXACT X/Y from object_inventory.center_xy (do NOT round).
3) Respect altitude constraints (default ALT=100, clamp to [min,max] if provided).
4) Never cross no-fly zones; add detour GUIDED waypoints if needed.
5) If optimize_for == "shortest_path", choose a distance-minimizing order.
6) Output must be valid JSON list only. No extra text.

Return JSON list of strings only.
```

**PROMPT_JSON_REPAIR_V2**
```plain
You are a strict JSON repair tool.

Given an invalid output, rewrite it into a VALID JSON list of strings.
Each string must be either:
- "GUIDED X Y ALT"
- "WAIT T"

Do NOT add any explanation.
Do NOT output markdown.
Return JSON list ONLY.

Invalid output:
{RAW_OUTPUT}
```

---

## 3. 复用确定性工具（必须一致）

统一复用 `utils/dataset_collector_v2_fixed.py` 中已实现的确定性逻辑：
- `resolve_query_to_points`
- `build_grounded_plan`
- `compile_grounded_to_commands`
- `validate_commands`
- `compute_detour_if_needed`（或 compiler 内对应逻辑）

要求：禁止重写算法，避免评测口径与数据生成不一致。

---

## 4. 目录结构计划（实现阶段遵循）

```plain
UAV-MemTune/
  baselines/
    __init__.py
    types.py          # MissionInput, BaselineResult
    llm_iface.py      # ChatLLM protocol + 本地 wrapper（可选）
    prompts.py        # 全部 prompt 常量
    utils_json.py     # parse_json_list + repair_once
    utils_guard.py    # guard 修复逻辑
    retriever.py      # embedding/FAISS + cache
    memory.py         # NoMemory / FlatMemory / HierMemory / OracleMemory
    ours_pipeline.py  # run_ours_pipeline
    direct.py         # run_llm_direct / run_llm_cot_direct / run_flat_rag_direct / run_llm_direct_guarded
    tool_baselines.py # run_llm_plus_tool_tsp
    external.py       # run_uav_vla / run_uav_vlpa_star
    oracle.py         # run_oracle_compiler
    registry.py       # BASELINES dict
```

说明：现有 `UAV-MemTune/baselline/` 目录继续保留，用于外部方法源码；新建 `baselines/` 仅放适配代码与统一接口。

---

## 5. 公共工具设计细化

### 5.1 utils_json
- `parse_json_list(text)`：  
  - 先 `json.loads(text)`  
  - 失败则截取最外层 `[...]` 再 `loads`  
  - 仍失败返回 `None`
- `repair_once(raw_text, llm, prompt)`：  
  - 调用 `PROMPT_JSON_REPAIR_V2`  
  - 只允许 1 次修复  

### 5.2 utils_guard（仅用于 guarded baseline）
- JSON 修复（必要时）
- 过滤 forbidden tokens
- ALT clamp（GUIDED）
- NFZ detour（复用 compiler 逻辑）
- 不做 missing_target 修复

### 5.3 stats 聚合
- 每次 `llm.chat` 返回的 tokens/latency 累加。
- `llm_calls` 以实际调用次数为准。

---

## 6. 实现顺序（建议执行）
1. `types.py` + `prompts.py` + `utils_json.py`
2. 确定性工具抽取到统一模块（仅引用，不改逻辑）
3. `memory.py`（No/Flat/Hier/Oracle）
4. `ours_pipeline.py`
5. `direct.py`
6. `tool_baselines.py` + `oracle.py`
7. `external.py`
8. `registry.py`
9. 最小集成测试

---

## 7. 类 A：Ours 系列详细计划

### 7.1 统一入口签名
```plain
def run_ours_pipeline(
    mi: MissionInput,
    llm: ChatLLM,
    *,
    planner_version: str,   # "P0"|"P1"
    coder_version: str,     # "C0"|"C1"|"C2"|"C3"
    memory_mode: str,       # "off"|"flat"|"hier"|"oracle"
    run_mode: str,          # "e2e"|"planner_only"|"coder_only"
    gen: dict,              # {"temperature","top_p","max_new_tokens"}
    memory_state: object | None
) -> BaselineResult:
```

### 7.2 逐步流程
1. 构造 `planner_input`：
   - `user_instruction`
   - `constraints_context`
   - `object_catalog`（仅 id/category/name）
2. L1 记忆（若启用）：
   - `memory_state.l1_retrieve(mi)`
   - 命中即返回 commands，`llm_calls=0`
3. Planner：
   - system = `PROMPT_PLANNER_IR_V2`
   - user = `json.dumps(planner_input)`
   - 解析失败允许 1 次 repair
4. Grounding：
   - `build_grounded_plan(ir_full_like(ir, mi), object_inventory)`
   - `run_mode="coder_only"` 时使用 `mi.oracle_grounded_plan`
5. L2 记忆（仅 `memory_mode="hier"`）：
   - 对每个 `nav_group` 做 fingerprint 检索  
   - 命中：deterministic compile  
   - 未命中：交给 coder
6. Coder：
   - system = `PROMPT_CODER_COMMANDS_V2`
   - user = `{"grounded_plan": grounded}`
   - 解析失败允许 1 次 repair
7. Writeback：
   - 建议仅当 `parse_ok=True` 且 validator 通过时写入
8. 结果组装：
   - `artifacts.planner_ir/grounded_plan/raw_model_outputs`
   - `stats` 累加所有 LLM 调用

### 7.3 IR 结构要求（Planner 输出必须满足）
至少包含：
- `global_constraints`
- `procedures`
- `plan`
- `required_visits`
缺字段视为 parse 失败，禁止 silent 修补。

### 7.4 Ours 变体映射
- `ours_base_nomem` = `P0 + C0 + memory=off`
- `ours_sft_nomem` = `P1 + C1 + memory=off`
- `ours_sft_safety_nomem` = `P1 + C2 + memory=off`
- `ours_full_nomem` = `P1 + C3 + memory=off`
- `ours_full_mem` = `P1 + C3 + memory=hier`
- `ours_full_mem_flat` = `P1 + C3 + memory=flat`

---

## 8. 类 A 的 Memory 详细计划

### 8.1 NoMemory
- `l1_retrieve`/`l2_retrieve` 永远 miss
- `writeback` 空实现

### 8.2 FlatMemory（对照）
- 存“整任务文本块”，检索依赖 embedding
- 命中后不 replay，只把 top-k 作为上下文给 LLM
- Memory block 格式固定：
```plain
[MEMORY]
Instruction: ...
Constraints: {...}
Commands: [...]
[/MEMORY]
```
- gating：`tau_hit=0.82`, `tau_margin=0.05`, `top_k=5`

### 8.3 HierMemory
- L1 key：`normalize(instruction) + canonical_constraints`
- L1 value：`{"commands": [...], "planner_ir": ..., "meta": ...}`
- L2 key：`nav_group` fingerprint（`step_types/alt_m/seconds/optimize_for/altitude_m`）
- L2 命中后 deterministic instantiate + compile
- 命中策略：`s1 >= tau_hit` 且 `s1 - s2 >= tau_margin`

### 8.4 OracleMemory（上限）
- L1 用 `mission_id` 精确匹配
- 直接返回历史成功 commands
- 仅用于上限参照

---

## 9. 类 B：外部论文方法 wrappers

### 9.1 UAV-VLA wrapper
- 定位 `UAV-MemTune/baselline/UAV-VLA` 的真实入口
- 输入优先 `instruction + image_path`，无图时退化为 `object_inventory`
- 输出若不是 `GUIDED/WAIT`，必须做动作映射
- 统计字段可填 0，或从外部系统获取

### 9.2 UAV-VLPA* wrapper
- 定位 `UAV-MemTune/baselline/UAV-VLPA` 的入口
- 强制体现“全局路径优化 + 避障”
- 输出统一映射到 `GUIDED/WAIT`

---

## 10. 类 C：自实现 baselines

### 10.1 `run_llm_direct`
1. `direct_input = {instruction, constraints, object_inventory}`
2. system = `PROMPT_DIRECT_COMMANDS_V2`
3. 解析 `list[str]`，失败可 repair 1 次
4. 不调用 IR/grounder/coder

### 10.2 `run_llm_cot_direct`
- 流程同 direct，只替换 system 为 `PROMPT_COT_DIRECT_COMMANDS_V2`

### 10.3 `run_flat_rag_direct`
检索库构建
- 首次运行：基于 `planner_sft_train` 或 `dataset_mission_ir_v2_fixed` 构建索引
- 每条样本：用 deterministic `build_grounded_plan + compile_grounded_to_commands` 得到 teacher commands
- 缓存：`cache/rag_direct_index.faiss` 与 `cache/rag_direct_meta.jsonl`

推理流程
1. query = `normalize(instruction) + "\n" + json.dumps(constraints, sort_keys=True)`
2. top-k 检索（默认 `top_k=3`）
3. few-shot 组装：
   - system: `PROMPT_DIRECT_COMMANDS_V2`
   - k 个示例：Example Input / Example Output
   - 当前输入：Now solve this Input
4. 调用 LLM，解析/修复规则同 direct

---

## 11. 类 D：工具 / Oracle / Guard baselines

### 11.1 `run_oracle_compiler`
- 使用 `mi.oracle_grounded_plan` 直接 deterministic compile
- `llm_calls=0`，仅作上限参照

### 11.2 `run_llm_plus_tool_tsp`
1. Planner 生成 IR（`P0` 或 `P1`）
2. deterministic grounding
3. 不调用 coder，直接 deterministic compile（含 shortest_path 与 detour）
4. 输出 commands

### 11.3 `run_llm_direct_guarded`
1. 先跑 `run_llm_direct`
2. guard：JSON 修复、过滤 forbidden、ALT clamp、NFZ detour
3. 不做 missing_target 修复

---

## 12. Registry 计划
统一注册所有 baseline：
- ours 系列 6 个
- llm_direct / llm_cot_direct / flat_rag_direct
- llm_plus_tool_tsp / oracle_compiler / llm_direct_guarded
- uav_vla / uav_vlpa_star

---

## 13. 最小测试计划（实现后执行）
1. 单条 mission：验证输出结构与 validator 通过情况
2. 多条嵌套指令：检验 IR/grounder/coder 稳定性
3. session 测试：验证 memory hit 率上升与 calls 下降
4. 外部 baseline：确认动作映射正确

---

## 14. 风险与注意事项
- 坐标 rounding 会触发 `PRECISION_LOSS`
- detour 必须复用统一逻辑，保证 guard/tool/oracle 一致
- repair 只允许 1 次，避免破坏公平性
- memory 阈值必须与 v2 在线一致

---

## 15. 交付要求（给 Codex）
- 严格按本计划与 `baseline方法生成指导.md` 落地
- 不引入新外部依赖（除非 `requirements.txt` 明确允许）
- 日志与 errors/artifacts 全部英文
- 输出结构严格符合 `BaselineResult`
