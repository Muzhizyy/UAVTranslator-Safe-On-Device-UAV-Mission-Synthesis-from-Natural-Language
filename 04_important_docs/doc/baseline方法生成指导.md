现在我需要实现实验设计中涉及到的需要自己实现的baseline方法，我需要你详细的实现描述一下这些baseline方法如何实现，我要用你的回答来指导Codex来实现这些基线方法。我把设计到的baseline分成如下几类：

（首先我要说明一下就是你之前给我的测评代码中的调用其他方法采用的调用方式时通过POST请求，由于我是在本地部署这几种方法，所以不要通过网络了，直接通过调用其他代码中的入口函数来实现。）

第一类：我们的方法以及我们的方法的变种，对于这类方法，由于我现在只实现了正常全流程方法，没有实现基于全流程的方法的去掉一部分或者替换智能体，所以需要你来指导codex实现这些方法，通过测评代码调用函数时传入不同的参数，然后基于参数来调整我们的方法变成变种。

第二类：其他论文中的方法，对于这类方法你只需要调整它作为一个可调用的入口函数就可以，规定清楚函数的定义和参数，来指导codex实现。

第三类：就是一些需要实现的方法，比如CoT之类的，对于这类方法你需要指导智能体来实现具体的方法，并且也要作为一个可调用的函数供测评代码调用。

还有需要补充的类别你也需要实现

对上述所有的你都要事无巨细，准确无误的指导智能体来实现，对于关键环节比如prompt之类的你要认真设计过后直接交给智能体，不能让它自己设计，我要的结果是我把你的回答交给智能体，让它根据你的指导实现后，我就直接可以成功运行测评代码完成实验<font style="color:rgb(36, 41, 47);">（要详细思考，仔细分析，多多参考，这个工作和你的回答对我非常重要）</font>

<font style="color:rgb(36, 41, 47);"></font>

<font style="color:rgb(36, 41, 47);">回答：</font>下面给你一份**“可直接交给 Codex 实现”的 baseline 实现规格书**。我会把你实验设计里涉及的 baseline 分成**可复用的统一接口 + 各 baseline 的精确定义/参数/内部流程 + 必须使用的 prompt（英文、可复制）**。  
你只要让 Codex **严格按本文档实现**，然后在测评脚本里用函数调用（不走 POST），就能跑完整实验。

---

## <font style="color:rgb(36, 41, 47);">0. 你要先统一：所有 baseline 都必须长得一样</font>
### <font style="color:rgb(36, 41, 47);">0.1 统一输入 MissionInput（</font>**测评脚本构造**<font style="color:rgb(36, 41, 47);">）</font>
<font style="color:rgb(36, 41, 47);">所有 baseline 统一接收同一种输入，避免每个 baseline “自说自话”。</font>

<font style="color:rgb(36, 41, 47);">建议定义（dataclass 或 TypedDict）：</font>

```plain
MissionInput = {
  "scene_id": str,
  "mission_id": str,        # e.g., "{scene}__M012"
  "turn_id": int | None,    # session eval 用; 单 mission eval 可 None
  "instruction": str,

  # 来自 dataset_mission_ir_v2_fixed.ir_full.global_constraints
  "constraints": {
    "altitude_m": {"min": float|None, "max": float|None},
    "avoid_zones": [{"zone_id": str, "polygon": [[float,float], ...]}],
    "optimize_for": "none" | "shortest_path"
  },

  # 来自 dataset_inventory_v2_fixed.output (objs)
  "object_inventory": [
     {
       "id": str, "category": str, "name": str|None,
       "dominant_color": str|None,
       "shape": str|None,
       "center_xy": [float,float],
       "bbox_px": [int,int,int,int] | None
     }, ...
  ],

  # 可选：给外部论文方法（UAV-VLA）用
  "image_path": str | None,

  # 可选：在“oracle baseline / 分析”中使用（非公平 baseline）
  "oracle_ir": dict | None,
  "oracle_grounded_plan": dict | None
}
```

<font style="color:rgb(36, 41, 47);">你现在的数据集能给出上述所有字段：</font>

+ `<font style="color:rgb(36, 41, 47);">constraints</font>`<font style="color:rgb(36, 41, 47);"> 来自 IR 里的 </font>`<font style="color:rgb(36, 41, 47);">global_constraints</font>`
+ `<font style="color:rgb(36, 41, 47);">object_inventory</font>`<font style="color:rgb(36, 41, 47);"> 来自 inventory 数据集 </font>`<font style="color:rgb(36, 41, 47);">center_xy/bbox_px/dominant_color</font>`<font style="color:rgb(36, 41, 47);"> 等</font>
+ <font style="color:rgb(36, 41, 47);">grounded_plan/compile/validator 逻辑你已经在 </font>`<font style="color:rgb(36, 41, 47);">dataset_collector_v2_fixed.py</font>`<font style="color:rgb(36, 41, 47);"> 里有完整可复用实现。</font>

---

### <font style="color:rgb(36, 41, 47);">0.2 统一输出 BaselineResult（</font>**测评脚本消费**<font style="color:rgb(36, 41, 47);">）</font>
```plain
BaselineResult = {
  "baseline_id": str,                 # e.g. "ours_full_mem"
  "scene_id": str,
  "mission_id": str,
  "turn_id": int|None,

  "commands": list[str],              # 必须是 list[str]，每个字符串是 "GUIDED X Y ALT" 或 "WAIT T"
  "parse_ok": bool,                   # 是否成功从模型输出解析出 list[str]

  "artifacts": {                      # 中间产物，用于 debug/论文图表
     "planner_ir": dict|None,
     "grounded_plan": dict|None,
     "memory_hits": dict|None,        # L1/L2 命中信息
     "raw_model_outputs": dict,       # 保存 planner_raw/coder_raw/direct_raw
  },

  "stats": {                          # 用于论文指标
     "llm_calls": int,
     "prompt_tokens": int,
     "completion_tokens": int,
     "latency_s": float
  },

  "errors": list[dict]                # 任何异常以结构化形式记录
}
```

<font style="color:rgb(36, 41, 47);">强烈建议 baseline 内部所有日志都用英文（你要求的），但 BaselineResult 里的 </font>`<font style="color:rgb(36, 41, 47);">errors</font>`<font style="color:rgb(36, 41, 47);">/</font>`<font style="color:rgb(36, 41, 47);">artifacts</font>`<font style="color:rgb(36, 41, 47);"> 也要是英文描述，方便溯源。</font>

---

## <font style="color:rgb(36, 41, 47);">1. 统一“本地调用”模型接口（避免 baseline 自己管 GPU/加载/LoRA）</font>
<font style="color:rgb(36, 41, 47);">你希望 2–8 多卡推理自适应，这是测评脚本层面做并行；baseline 层只需要一个统一的 LLM 调用接口即可。</font>

### <font style="color:rgb(36, 41, 47);">1.1 定义 ChatLLM 接口（baseline 只依赖它）</font>
```plain
class ChatLLM(Protocol):
    def chat(
        self,
        messages: list[dict],  # [{"role":"system|user|assistant", "content": str}, ...]
        temperature: float,
        top_p: float,
        max_new_tokens: int,
        stop: list[str] | None = None,
        seed: int | None = None,
        adapter: str | None = None,    # 关键：指定 LoRA adapter 名称 or path
    ) -> dict:
        """
        returns:
        {
          "text": str,
          "prompt_tokens": int,
          "completion_tokens": int,
          "latency_s": float
        }
        """
```

### <font style="color:rgb(36, 41, 47);">1.2 你“共享一个 Qwen7B 基模 + 两个 LoRA”的实现建议</font>
<font style="color:rgb(36, 41, 47);">你提到 planner/coder 都基于 </font>`<font style="color:rgb(36, 41, 47);">qwen-instruct7b</font>`<font style="color:rgb(36, 41, 47);">，共用基模省显存。实现要点：</font>

+ `<font style="color:rgb(36, 41, 47);">ModelPool</font>`<font style="color:rgb(36, 41, 47);"> 内部只加载一次 base model</font>
+ <font style="color:rgb(36, 41, 47);">通过 PEFT 的 </font>`<font style="color:rgb(36, 41, 47);">load_adapter()</font>`<font style="color:rgb(36, 41, 47);"> 加载多个 LoRA</font>
+ <font style="color:rgb(36, 41, 47);">每次调用用 </font>`<font style="color:rgb(36, 41, 47);">set_adapter(adapter_name)</font>`<font style="color:rgb(36, 41, 47);"> 切换（planner/coder 不同 adapter）</font>
+ <font style="color:rgb(36, 41, 47);">如果你担心并发冲突：</font>**每个 GPU 进程一个 ModelPool**<font style="color:rgb(36, 41, 47);">（测评脚本层面做多进程并行），进程内串行即可。</font>

<font style="color:rgb(36, 41, 47);">baseline 实现阶段不需要你把多 GPU 写死在 baseline 里；baseline 只负责“给 messages -> 得到 text”。</font>

---

## <font style="color:rgb(36, 41, 47);">2. 复用你已有的确定性组件（强烈建议直接 import）</font>
<font style="color:rgb(36, 41, 47);">这些函数你已经在 </font>`<font style="color:rgb(36, 41, 47);">dataset_collector_v2_fixed.py</font>`<font style="color:rgb(36, 41, 47);"> 里写得很完整了，baseline 要求“准确无误”，所以不要重新发明轮子：</font>

<font style="color:rgb(36, 41, 47);">必复用（建议抽到 </font>`<font style="color:rgb(36, 41, 47);">uav_tools/</font>`<font style="color:rgb(36, 41, 47);"> 模块，避免循环 import）：</font>

+ `<font style="color:rgb(36, 41, 47);">resolve_query_to_points(query, objs)</font>`
+ `<font style="color:rgb(36, 41, 47);">build_grounded_plan(ir_full, objs)</font>`<font style="color:rgb(36, 41, 47);">（你脚本里存在）</font>
+ `<font style="color:rgb(36, 41, 47);">compile_grounded_to_commands(grounded)</font>`
+ `<font style="color:rgb(36, 41, 47);">validate_commands(cmds, altitude_range, avoid_zones, forbidden_tokens, expected_targets, optimize_for)</font>`

<font style="color:rgb(36, 41, 47);">这些是你数据生成闭环的“定义”，测评必须复用同一套逻辑，否则指标会不一致。</font>

---

## <font style="color:rgb(36, 41, 47);">3. 需要实现的 baseline 列表（按你的实验框架覆盖）</font>
<font style="color:rgb(36, 41, 47);">我把 baseline 分成 4 类（其中 1–3 对应你说的三类；第 4 类是你漏掉但实验需要的“工具/Oracle/规则”类）。</font>

### <font style="color:rgb(36, 41, 47);">3.1 类 A：我们的系统及变种（你最需要 Codex 实现的部分）</font>
<font style="color:rgb(36, 41, 47);">你现在只有 “正常全流程”。你要把它改造成</font>**可参数化的 pipeline**<font style="color:rgb(36, 41, 47);">，用参数组合出所有变种：</font>

| <font style="color:rgb(36, 41, 47);">baseline_id</font> | <font style="color:rgb(36, 41, 47);">planner</font> | <font style="color:rgb(36, 41, 47);">coder</font> | <font style="color:rgb(36, 41, 47);">memory</font> | <font style="color:rgb(36, 41, 47);">说明</font> |
| --- | --- | --- | --- | --- |
| `<font style="color:rgb(36, 41, 47);">ours_base_nomem</font>` | <font style="color:rgb(36, 41, 47);">P0</font> | <font style="color:rgb(36, 41, 47);">C0</font> | <font style="color:rgb(36, 41, 47);">off</font> | <font style="color:rgb(36, 41, 47);">证明“分层架构本身”</font> |
| `<font style="color:rgb(36, 41, 47);">ours_sft_nomem</font>` | <font style="color:rgb(36, 41, 47);">P1</font> | <font style="color:rgb(36, 41, 47);">C1</font> | <font style="color:rgb(36, 41, 47);">off</font> | <font style="color:rgb(36, 41, 47);">只做 SFT</font> |
| `<font style="color:rgb(36, 41, 47);">ours_sft_safety_nomem</font>` | <font style="color:rgb(36, 41, 47);">P1</font> | <font style="color:rgb(36, 41, 47);">C2</font> | <font style="color:rgb(36, 41, 47);">off</font> | <font style="color:rgb(36, 41, 47);">+Safety DPO</font> |
| `<font style="color:rgb(36, 41, 47);">ours_full_nomem</font>` | <font style="color:rgb(36, 41, 47);">P1</font> | <font style="color:rgb(36, 41, 47);">C3</font> | <font style="color:rgb(36, 41, 47);">off</font> | <font style="color:rgb(36, 41, 47);">+Path DPO</font> |
| `<font style="color:rgb(36, 41, 47);">ours_full_mem</font>` | <font style="color:rgb(36, 41, 47);">P1</font> | <font style="color:rgb(36, 41, 47);">C3</font> | <font style="color:rgb(36, 41, 47);">hier</font> | <font style="color:rgb(36, 41, 47);">启用分层记忆（L1/L2）</font> |
| `<font style="color:rgb(36, 41, 47);">ours_full_mem_flat</font>` | <font style="color:rgb(36, 41, 47);">P1</font> | <font style="color:rgb(36, 41, 47);">C3</font> | <font style="color:rgb(36, 41, 47);">flat</font> | <font style="color:rgb(36, 41, 47);">Flat-RAG memory 对照</font> |


<font style="color:rgb(36, 41, 47);">P0/C0 表示 </font>**不挂 LoRA**<font style="color:rgb(36, 41, 47);">（adapter=None）；P1/C1/C2/C3 表示挂对应 LoRA adapter。  
</font><font style="color:rgb(36, 41, 47);">你测评脚本调用时传 </font>`<font style="color:rgb(36, 41, 47);">planner="P1" coder="C3" memory="hier"</font>`<font style="color:rgb(36, 41, 47);"> 这种参数即可。</font>

#### <font style="color:rgb(36, 41, 47);">A.1 你必须实现一个统一入口（本地函数调用）</font>
```plain
def run_ours_pipeline(
    mi: MissionInput,
    llm: ChatLLM,
    *,
    planner_version: str,        # "P0"|"P1"
    coder_version: str,          # "C0"|"C1"|"C2"|"C3"
    memory_mode: str,            # "off"|"flat"|"hier"|"oracle"
    run_mode: str,               # "e2e"|"planner_only"|"coder_only"
    gen: dict,                   # {"temperature":..., "top_p":..., "max_new_tokens":...}
    memory_state: object | None, # session eval 时传入可变 state
) -> BaselineResult:
    ...
```

<font style="color:rgb(36, 41, 47);">你后续系统端口就按这个函数签名实现即可，测评代码只需要 import 后调用。</font>

---

### <font style="color:rgb(36, 41, 47);">3.2 类 B：外部论文方法（只做“可调用入口函数包装”）</font>
<font style="color:rgb(36, 41, 47);">你说“只需要调整它作为一个可调用入口”，所以我给你标准包装签名。Codex 的任务是：找到你本地实现的真正入口，然后套一层 wrapper 保证输入/输出格式一致。</font>

#### <font style="color:rgb(36, 41, 47);">B.1 UAV-VLA wrapper</font>
```plain
def run_uav_vla(
    mi: MissionInput,
    *,
    uav_vla_system: object,   # 你本地加载的 UAV-VLA pipeline 对象/模块
    gen: dict
) -> BaselineResult:
    """
    Requirements:
    - Input: mi.instruction + mi.image_path (preferred) or mi.object_inventory (fallback)
    - Output: list[str] commands (GUIDED/WAIT only)
    """
```

#### <font style="color:rgb(36, 41, 47);">B.2 UAV-VLPA* wrapper</font>
```plain
def run_uav_vlpa_star(
    mi: MissionInput,
    *,
    uav_vlpa_system: object,
    gen: dict
) -> BaselineResult:
    """
    Requirements:
    - Must apply global route optimization (TSP-like) + obstacle avoidance (A*-like)
    - Output: list[str] commands
    """
```

<font style="color:rgb(36, 41, 47);">如果你本地 repo 里 UAV-VLA / UAV-VLPA* 的输出不是 GUIDED/WAIT，而是它们自己的动作格式，你需要在 wrapper 里做</font>**动作映射**<font style="color:rgb(36, 41, 47);">（mapping）到 </font>`<font style="color:rgb(36, 41, 47);">GUIDED X Y ALT</font>`<font style="color:rgb(36, 41, 47);"> / </font>`<font style="color:rgb(36, 41, 47);">WAIT T</font>`<font style="color:rgb(36, 41, 47);">。</font>

---

### <font style="color:rgb(36, 41, 47);">3.3 类 C：需要你自己实现的方法（CoT / Flat-RAG direct 等）</font>
<font style="color:rgb(36, 41, 47);">你列的这些都属于“我们 repo 里通常没有现成实现”的 baseline：</font>

+ `<font style="color:rgb(36, 41, 47);">llm_direct</font>`<font style="color:rgb(36, 41, 47);">：单模型 direct commands（无 IR）</font>
+ `<font style="color:rgb(36, 41, 47);">llm_cot_direct</font>`<font style="color:rgb(36, 41, 47);">：单模型 + CoT（但输出必须纯 JSON）</font>
+ `<font style="color:rgb(36, 41, 47);">flat_rag_direct</font>`<font style="color:rgb(36, 41, 47);">：instruction embedding 检索 few-shot，再 direct 生成 commands</font>

<font style="color:rgb(36, 41, 47);">这些要你实现成可调用函数，测评脚本直接调。</font>

---

### <font style="color:rgb(36, 41, 47);">3.4 类 D：你没写但实验里很有用的 baseline（建议补齐）</font>
<font style="color:rgb(36, 41, 47);">这些 baseline 能显著提高实验解释力，而且实现成本低：</font>

+ `<font style="color:rgb(36, 41, 47);">oracle_compiler</font>`<font style="color:rgb(36, 41, 47);">：</font>**确定性 compile 上限**<font style="color:rgb(36, 41, 47);">（用 grounded_plan → compile_grounded_to_commands）</font>
+ `<font style="color:rgb(36, 41, 47);">llm_plus_tool_tsp</font>`<font style="color:rgb(36, 41, 47);">：LLM 只负责“理解/抽取 targets”，路径优化/避障由工具做（是 UAV‑VLPA* 思路的可复现版本）</font>
+ `<font style="color:rgb(36, 41, 47);">llm_direct_guarded</font>`<font style="color:rgb(36, 41, 47);">：LLM direct → 再走一次 “static guard”（格式修复/禁用指令过滤/高度 clamp/禁飞区 detour）</font>

<font style="color:rgb(36, 41, 47);">这些 baseline 能帮你把“模型能力”和“确定性工程兜底能力”分开解释。</font>

---

# <font style="color:rgb(36, 41, 47);">4. 必须给 Codex 的：所有 prompt（英文、不可让它自己编）</font>
<font style="color:rgb(36, 41, 47);">下面我给出你需要的 prompt 字符串（</font>**直接复制进 **`**prompts.py**`<font style="color:rgb(36, 41, 47);">）。  
</font><font style="color:rgb(36, 41, 47);">其中 Planner/Coder 的 prompt 你数据集已经定义了（建议原封不动使用）：</font>

---

## <font style="color:rgb(36, 41, 47);">4.1 Planner prompt（直接用你数据集里的）</font>
<font style="color:rgb(36, 41, 47);">来自 </font>`<font style="color:rgb(36, 41, 47);">dataset_collector_v2_fixed.py</font>`<font style="color:rgb(36, 41, 47);"> 的 </font>`<font style="color:rgb(36, 41, 47);">PROMPT_PLANNER_IR_V2</font>`<font style="color:rgb(36, 41, 47);">（SFT 方式：system=instruction, user=input-json）：</font>

<font style="color:rgb(36, 41, 47);">Codex 实现时：把这个作为 </font>`<font style="color:rgb(36, 41, 47);">system</font>`<font style="color:rgb(36, 41, 47);"> message，user message 传入 </font>`<font style="color:rgb(36, 41, 47);">planner_input_json</font>`<font style="color:rgb(36, 41, 47);">（见下面 A.2）。</font>

---

## <font style="color:rgb(36, 41, 47);">4.2 Coder prompt（直接用你数据集里的）</font>
<font style="color:rgb(36, 41, 47);">来自 </font>`<font style="color:rgb(36, 41, 47);">dataset_collector_v2_fixed.py</font>`<font style="color:rgb(36, 41, 47);"> 的 </font>`<font style="color:rgb(36, 41, 47);">PROMPT_CODER_COMMANDS_V2</font>`<font style="color:rgb(36, 41, 47);">：</font>

<font style="color:rgb(36, 41, 47);">同样：system=prompt，user=</font>`<font style="color:rgb(36, 41, 47);">{"grounded_plan": grounded_plan}</font>`<font style="color:rgb(36, 41, 47);">。</font>

---

## <font style="color:rgb(36, 41, 47);">4.3 Direct baseline prompt（你需要新增）</font>
<font style="color:rgb(36, 41, 47);">新建 </font>`<font style="color:rgb(36, 41, 47);">PROMPT_DIRECT_COMMANDS_V2</font>`<font style="color:rgb(36, 41, 47);">（</font>**严格 JSON，仅 GUIDED/WAIT**<font style="color:rgb(36, 41, 47);">）：</font>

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

---

## <font style="color:rgb(36, 41, 47);">4.4 CoT direct prompt（你需要新增）</font>
`<font style="color:rgb(36, 41, 47);">PROMPT_COT_DIRECT_COMMANDS_V2</font>`<font style="color:rgb(36, 41, 47);">（在 direct 的基础上加“内隐思考”约束）：</font>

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

---

## <font style="color:rgb(36, 41, 47);">4.5 JSON 修复 prompt（推荐所有 LLM baseline 共用）</font>
<font style="color:rgb(36, 41, 47);">模型有时会输出多余文本或非 JSON，你需要一个统一 repair（建议最多 1 次 repair，避免改变 baseline 公平性）。</font>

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

# <font style="color:rgb(36, 41, 47);">5. 类 A：我们的系统变种——必须怎么实现（可直接让 Codex 按步骤写）</font>
<font style="color:rgb(36, 41, 47);">下面是最关键部分：</font>**你要把“ours”写成可配置 pipeline**<font style="color:rgb(36, 41, 47);">，并通过参数组合出所有变种。</font>

---

## <font style="color:rgb(36, 41, 47);">5.1 你要拆出 5 个模块（全部可替换）</font>
<font style="color:rgb(36, 41, 47);">在 </font>`<font style="color:rgb(36, 41, 47);">ours_pipeline.py</font>`<font style="color:rgb(36, 41, 47);"> 中实现：</font>

1. **L1 Memory (optional)**<font style="color:rgb(36, 41, 47);">：instruction embedding 检索 → 直接复用整任务 commands</font>
2. **Planner (LLM)**<font style="color:rgb(36, 41, 47);">：用 </font>`<font style="color:rgb(36, 41, 47);">PROMPT_PLANNER_IR_V2</font>`<font style="color:rgb(36, 41, 47);"> 输出 IR</font>
3. **Grounder (deterministic)**<font style="color:rgb(36, 41, 47);">：</font>`<font style="color:rgb(36, 41, 47);">build_grounded_plan(ir, objs)</font>`
4. **L2 Memory (optional)**<font style="color:rgb(36, 41, 47);">：按 subtask/procedure fingerprint 检索模板 → 命中则不调用 coder</font>
5. **Coder (LLM or deterministic compiler)**<font style="color:rgb(36, 41, 47);">：用 </font>`<font style="color:rgb(36, 41, 47);">PROMPT_CODER_COMMANDS_V2</font>`<font style="color:rgb(36, 41, 47);"> 输出 commands</font>
6. **Static Validator / Guard (deterministic, optional)**<font style="color:rgb(36, 41, 47);">：格式修复 + clamp + detour（建议只用于 </font>`<font style="color:rgb(36, 41, 47);">llm_direct_guarded</font>`<font style="color:rgb(36, 41, 47);">，ours 不强制）</font>

<font style="color:rgb(36, 41, 47);">这和你在线 v2 流程一致。</font>

---

## <font style="color:rgb(36, 41, 47);">5.2 我们方法统一流程（伪代码级别到可实现）</font>
```plain
def run_ours_pipeline(...):
    t0 = now()
    stats = init_stats()

    # ---------- Step 0: Build common context JSON ----------
    planner_input = {
        "user_instruction": mi["instruction"],
        "constraints_context": mi["constraints"],
        "object_catalog": [
           {"id": o["id"], "category": o["category"], "name": o.get("name")}
           for o in mi["object_inventory"]
        ]
    }

    # ---------- Step 1: L1 Task-level reuse (optional) ----------
    if memory_mode in ("flat","hier","oracle") and memory_state is not None:
        l1 = memory_state.l1_retrieve(mi)   # returns hit + candidate commands
        if l1.hit:
            cmds = l1.commands
            # optionally validate here (but do NOT modify commands, only record)
            return build_result(commands=cmds, llm_calls=0, ...)

    # ---------- Step 2: Planner ----------
    ir = None
    if run_mode in ("e2e","planner_only"):
        ir = call_planner(llm, planner_input, planner_version, gen)
        # ir must be dict; if not parseable -> repair once -> else mark parse_ok False

        if run_mode == "planner_only":
            return result with artifacts.planner_ir=ir

    # ---------- Step 3: Grounding (deterministic) ----------
    grounded = build_grounded_plan(ir_full_like(ir, mi), mi["object_inventory"])
    # 注意：build_grounded_plan 可能需要 ir_full 结构（含 procedures/plan/required_visits 等），
    # 你的 planner 输出就是 ir_core: {mission_intent,global_constraints,procedures,plan,required_visits}，
    # 所以可以直接用。

    if run_mode == "coder_only":
        # coder_only: mi.oracle_grounded_plan should be provided by evaluator
        grounded = mi["oracle_grounded_plan"]

    # ---------- Step 4: L2 retrieval + gating (optional) ----------
    # 这里推荐“对每个 nav_group / 对每个 plan item”做 fingerprint。
    # 命中就 deterministic compile 该 group；miss 才调用 coder LLM。
    if memory_mode in ("hier","oracle") and memory_state is not None:
        parts = []
        for group in grounded["nav_groups"]:
            h = memory_state.l2_retrieve(group, mi, grounded)
            if h.hit:
                parts.append(("HIT", compile_one_group(group, grounded)))
            else:
                parts.append(("MISS", None))

        if any(tag=="MISS" for tag,_ in parts):
            # ---------- Step 5: Coder LLM only for misses ----------
            # 为简单起见：你可以把“miss groups”组成一个 grounded_plan_sub，然后让 coder 只输出这部分命令
            miss_plan = grounded_plan_from_miss_groups(grounded, miss_groups)
            cmds_miss = call_coder(llm, miss_plan, coder_version, gen)
            # 然后把 hit 的命令与 miss 的命令按原始 group 顺序 merge
            cmds = merge_hit_miss(parts, cmds_miss)
        else:
            cmds = concat_hit_parts(parts) + ["WAIT 2"]
    else:
        # ---------- Step 5b: No L2 memory -> full coder LLM ----------
        cmds = call_coder(llm, grounded, coder_version, gen)

    # ---------- Step 6: writeback (optional) ----------
    if memory_mode in ("flat","hier") and memory_state is not None:
        memory_state.writeback(mi, ir, grounded, cmds)

    return build_result(cmds, stats, artifacts, latency=now()-t0)
```

**关键实现约束：**

+ `<font style="color:rgb(36, 41, 47);">planner_version/coder_version</font>`<font style="color:rgb(36, 41, 47);"> 决定 adapter：</font>
    - `<font style="color:rgb(36, 41, 47);">"P0"</font>`<font style="color:rgb(36, 41, 47);"> / </font>`<font style="color:rgb(36, 41, 47);">"C0"</font>`<font style="color:rgb(36, 41, 47);">：</font>`<font style="color:rgb(36, 41, 47);">adapter=None</font>`
    - `<font style="color:rgb(36, 41, 47);">"P1"</font>`<font style="color:rgb(36, 41, 47);">：planner LoRA adapter path/name</font>
    - `<font style="color:rgb(36, 41, 47);">"C1"</font>`<font style="color:rgb(36, 41, 47);">：coder SFT adapter</font>
    - `<font style="color:rgb(36, 41, 47);">"C2"</font>`<font style="color:rgb(36, 41, 47);">：coder SFT+SafetyDPO adapter</font>
    - `<font style="color:rgb(36, 41, 47);">"C3"</font>`<font style="color:rgb(36, 41, 47);">：coder SFT+SafetyDPO+PathDPO adapter</font>
+ `<font style="color:rgb(36, 41, 47);">build_grounded_plan</font>`<font style="color:rgb(36, 41, 47);"> 和 </font>`<font style="color:rgb(36, 41, 47);">compile_grounded_to_commands</font>`<font style="color:rgb(36, 41, 47);"> 必须复用你数据生成那套（否则指标不一致）。</font>

---

## <font style="color:rgb(36, 41, 47);">5.3 “ours 的变种”如何通过参数组合得到（测评脚本传参即可）</font>
| <font style="color:rgb(36, 41, 47);">变种</font> | <font style="color:rgb(36, 41, 47);">参数</font> |
| --- | --- |
| <font style="color:rgb(36, 41, 47);">Ours-Base</font> | `<font style="color:rgb(36, 41, 47);">planner_version="P0", coder_version="C0", memory_mode="off"</font>` |
| <font style="color:rgb(36, 41, 47);">Ours-SFT</font> | `<font style="color:rgb(36, 41, 47);">planner_version="P1", coder_version="C1", memory_mode="off"</font>` |
| <font style="color:rgb(36, 41, 47);">Ours-SFT+SafetyDPO</font> | `<font style="color:rgb(36, 41, 47);">planner_version="P1", coder_version="C2", memory_mode="off"</font>` |
| <font style="color:rgb(36, 41, 47);">Ours-Full</font> | `<font style="color:rgb(36, 41, 47);">planner_version="P1", coder_version="C3", memory_mode="off"</font>` |
| <font style="color:rgb(36, 41, 47);">Ours-Full+Memory</font> | `<font style="color:rgb(36, 41, 47);">planner_version="P1", coder_version="C3", memory_mode="hier"</font>` |
| <font style="color:rgb(36, 41, 47);">Flat-RAG Memory (对照)</font> | `<font style="color:rgb(36, 41, 47);">planner_version="P1", coder_version="C3", memory_mode="flat"</font>` |


---

# <font style="color:rgb(36, 41, 47);">6. 类 C：CoT / LLM-only / Flat-RAG direct baseline ——如何实现（含精确流程）</font>
---

## <font style="color:rgb(36, 41, 47);">6.1 LLM-only (direct) baseline</font>
### <font style="color:rgb(36, 41, 47);">函数签名</font>
```plain
def run_llm_direct(
    mi: MissionInput,
    llm: ChatLLM,
    *,
    model_version: str,     # 建议用 "C0" 或 "C1"（单模型 baseline）
    gen: dict,
    repair_json_once: bool = True,
) -> BaselineResult:
```

### <font style="color:rgb(36, 41, 47);">内部流程</font>
1. <font style="color:rgb(36, 41, 47);">构造 direct 输入 JSON：</font>

```plain
direct_input = {
  "user_instruction": mi["instruction"],
  "constraints": mi["constraints"],
  "object_inventory": mi["object_inventory"]
}
```

1. <font style="color:rgb(36, 41, 47);">LLM 调用（system=</font>`<font style="color:rgb(36, 41, 47);">PROMPT_DIRECT_COMMANDS_V2</font>`<font style="color:rgb(36, 41, 47);">, user=</font>`<font style="color:rgb(36, 41, 47);">json.dumps(direct_input)</font>`<font style="color:rgb(36, 41, 47);">）</font>
2. <font style="color:rgb(36, 41, 47);">解析输出为 </font>`<font style="color:rgb(36, 41, 47);">list[str]</font>`<font style="color:rgb(36, 41, 47);">：</font>
+ `<font style="color:rgb(36, 41, 47);">json.loads(text)</font>`
+ <font style="color:rgb(36, 41, 47);">如果失败：提取最外层 </font>`<font style="color:rgb(36, 41, 47);">[...]</font>`<font style="color:rgb(36, 41, 47);"> 再 loads</font>
+ <font style="color:rgb(36, 41, 47);">如果仍失败且 </font>`<font style="color:rgb(36, 41, 47);">repair_json_once=True</font>`<font style="color:rgb(36, 41, 47);">：调用一次 JSON repair prompt，把 raw_output 丢进去</font>
1. <font style="color:rgb(36, 41, 47);">输出 BaselineResult</font>

<font style="color:rgb(36, 41, 47);">该 baseline 的控制变量是：</font>**无 IR、无 Grounder、无分工架构**<font style="color:rgb(36, 41, 47);">，所以不要调用 </font>`<font style="color:rgb(36, 41, 47);">build_grounded_plan</font>`<font style="color:rgb(36, 41, 47);">。</font>

---

## <font style="color:rgb(36, 41, 47);">6.2 LLM-CoT (direct) baseline</font>
### <font style="color:rgb(36, 41, 47);">函数签名</font>
```plain
def run_llm_cot_direct(mi, llm, *, model_version, gen, repair_json_once=True) -> BaselineResult:
```

### <font style="color:rgb(36, 41, 47);">内部流程</font>
<font style="color:rgb(36, 41, 47);">与 direct 完全相同，唯一变化是 system prompt 改为 </font>`<font style="color:rgb(36, 41, 47);">PROMPT_COT_DIRECT_COMMANDS_V2</font>`<font style="color:rgb(36, 41, 47);">。</font>

<font style="color:rgb(36, 41, 47);">你评估的意义：证明“强制 CoT 并不足以替代结构化 IR/确定性 grounding”。</font>

---

## <font style="color:rgb(36, 41, 47);">6.3 Flat-RAG (direct) baseline（instruction embedding 检索 few-shot）</font>
<font style="color:rgb(36, 41, 47);">这个 baseline 你必须实现两个部件：</font>

1. <font style="color:rgb(36, 41, 47);">一个可复用的 </font>`<font style="color:rgb(36, 41, 47);">Retriever</font>`<font style="color:rgb(36, 41, 47);">（embedding + top-k）</font>
2. <font style="color:rgb(36, 41, 47);">一个 few-shot prompt 渲染器（把 top-k 样本拼进 messages）</font>

### <font style="color:rgb(36, 41, 47);">6.3.1 Retriever 你必须这样实现（避免中间人工步骤）</font>
+ <font style="color:rgb(36, 41, 47);">第一次运行时：</font>
    - <font style="color:rgb(36, 41, 47);">从你训练 split 自动构建索引文件，例如：</font>
        * `<font style="color:rgb(36, 41, 47);">cache/rag_direct_index.faiss</font>`
        * `<font style="color:rgb(36, 41, 47);">cache/rag_direct_meta.jsonl</font>`
+ <font style="color:rgb(36, 41, 47);">后续运行：</font>
    - <font style="color:rgb(36, 41, 47);">若 cache 存在则直接 load，</font>**不需要人工预处理**

### <font style="color:rgb(36, 41, 47);">6.3.2 用什么作为检索库？</font>
<font style="color:rgb(36, 41, 47);">你现在没有“instruction->commands”的原生训练集，所以</font>**要自动合成**<font style="color:rgb(36, 41, 47);">：</font>

+ <font style="color:rgb(36, 41, 47);">从 </font>`<font style="color:rgb(36, 41, 47);">planner_sft_train</font>`<font style="color:rgb(36, 41, 47);"> 或 </font>`<font style="color:rgb(36, 41, 47);">dataset_mission_ir_v2_fixed</font>`<font style="color:rgb(36, 41, 47);"> 取 </font>`<font style="color:rgb(36, 41, 47);">instruction_text + constraints + inventory</font>`
+ <font style="color:rgb(36, 41, 47);">用 </font>**确定性**`<font style="color:rgb(36, 41, 47);">build_grounded_plan + compile_grounded_to_commands</font>`<font style="color:rgb(36, 41, 47);"> 得到 teacher commands（注意：这是 baseline 的检索库构建，不是推理时作弊）</font>

<font style="color:rgb(36, 41, 47);">这样能保证：</font>

+ <font style="color:rgb(36, 41, 47);">retrieval 的例子是稳定的、格式正确的</font>
+ <font style="color:rgb(36, 41, 47);">不引入额外 LLM 噪声</font>

### <font style="color:rgb(36, 41, 47);">6.3.3 检索 query 文本（必须固定）</font>
```plain
query_text = normalize(mi["instruction"]) + "\n" + json.dumps(mi["constraints"], sort_keys=True)
```

<font style="color:rgb(36, 41, 47);">normalize 建议：lower + 去多余空白 + 数字标准化（可选）。</font>

### <font style="color:rgb(36, 41, 47);">6.3.4 few-shot messages 渲染（推荐消息序列）</font>
<font style="color:rgb(36, 41, 47);">messages =</font>

1. <font style="color:rgb(36, 41, 47);">system: </font>`<font style="color:rgb(36, 41, 47);">PROMPT_DIRECT_COMMANDS_V2</font>`
2. <font style="color:rgb(36, 41, 47);">(k 次) user: </font>`<font style="color:rgb(36, 41, 47);">"Example Input:\n{...}"</font>`<font style="color:rgb(36, 41, 47);">  
</font><font style="color:rgb(36, 41, 47);">assistant: </font>`<font style="color:rgb(36, 41, 47);">"[...]"</font>`<font style="color:rgb(36, 41, 47);">（必须是 JSON list）</font>
3. <font style="color:rgb(36, 41, 47);">user: </font>`<font style="color:rgb(36, 41, 47);">"Now solve this Input:\n{direct_input_json}"</font>`

### <font style="color:rgb(36, 41, 47);">6.3.5 函数签名</font>
```plain
def run_flat_rag_direct(
    mi: MissionInput,
    llm: ChatLLM,
    retriever: object,
    *,
    model_version: str,
    gen: dict,
    top_k: int = 3,
    tau_hit: float = 0.0,   # direct rag 一般不设阈值，直接取 top_k
    repair_json_once: bool = True
) -> BaselineResult:
```

---

# <font style="color:rgb(36, 41, 47);">7. 类 A 的 Memory baseline ——你必须怎么实现（hier vs flat vs oracle）</font>
<font style="color:rgb(36, 41, 47);">你的 memory 消融指标里有命中率、calls/tokens/latency、turn 曲线。要做到这些，memory 必须是</font>**有 state**<font style="color:rgb(36, 41, 47);">的（随 session 逐步写入）。</font>

## <font style="color:rgb(36, 41, 47);">7.1 统一 MemoryState 接口（Codex 必须实现）</font>
```plain
class MemoryState(Protocol):
    def reset(self, session_id: str): ...
    def l1_retrieve(self, mi: MissionInput) -> dict: ...
    def l2_retrieve(self, nav_group: dict, mi: MissionInput, grounded: dict) -> dict: ...
    def writeback(self, mi: MissionInput, ir: dict, grounded: dict, commands: list[str]) -> None: ...
```

---

## <font style="color:rgb(36, 41, 47);">7.2 No-Memory（最简单）</font>
+ `<font style="color:rgb(36, 41, 47);">l1_retrieve</font>`<font style="color:rgb(36, 41, 47);"> 永远 miss</font>
+ `<font style="color:rgb(36, 41, 47);">l2_retrieve</font>`<font style="color:rgb(36, 41, 47);"> 永远 miss</font>
+ `<font style="color:rgb(36, 41, 47);">writeback</font>`<font style="color:rgb(36, 41, 47);"> 空操作</font>

---

## <font style="color:rgb(36, 41, 47);">7.3 Flat-RAG Memory（你的对照）</font>
### <font style="color:rgb(36, 41, 47);">设计原则</font>
+ <font style="color:rgb(36, 41, 47);">存“整任务文本块”，检索靠 embedding</font>
+ <font style="color:rgb(36, 41, 47);">命中后</font>**不直接 replay**<font style="color:rgb(36, 41, 47);">（否则它会非常强且不符合 “flat rag” 的典型设定）</font>
+ <font style="color:rgb(36, 41, 47);">命中后：把 top-k 记忆块作为 few-shot/上下文，仍然调用 LLM 生成（可减少 tokens？不一定，但能体现 interference）</font>

### <font style="color:rgb(36, 41, 47);">记忆块格式（必须固定，便于 debug）</font>
```plain
[MEMORY]
Instruction: ...
Constraints: {...}
Commands: [...]
[/MEMORY]
```

### <font style="color:rgb(36, 41, 47);">gating（可选，但推荐和你在线流程一致）</font>
<font style="color:rgb(36, 41, 47);">使用你 v2 建议阈值（L2 用，你也可用于 L1）：</font>`<font style="color:rgb(36, 41, 47);">τ_hit=0.82</font>`<font style="color:rgb(36, 41, 47);">, </font>`<font style="color:rgb(36, 41, 47);">τ_margin=0.05</font>`<font style="color:rgb(36, 41, 47);">, </font>`<font style="color:rgb(36, 41, 47);">top_k=5</font>`<font style="color:rgb(36, 41, 47);">。</font>

---

## <font style="color:rgb(36, 41, 47);">7.4 Ours-HierMemory（你要展示优势的）</font>
**核心：L1 可以“整任务复用”；L2 可以“子任务/过程复用”从而跳过 coder。**<font style="color:rgb(36, 41, 47);">  
</font><font style="color:rgb(36, 41, 47);">这个你在线流程里明确写了。</font>

### <font style="color:rgb(36, 41, 47);">7.4.1 L1 Key（任务级）</font>
+ <font style="color:rgb(36, 41, 47);">key_text = normalize(instruction) + canonical_constraints</font>
+ <font style="color:rgb(36, 41, 47);">value = </font>`<font style="color:rgb(36, 41, 47);">{ "commands": [...], "planner_ir": ..., "meta": ... }</font>`
+ <font style="color:rgb(36, 41, 47);">命中策略：如果 s1>=τ_hit 且 s1-s2>=τ_margin 则 hit</font>

### <font style="color:rgb(36, 41, 47);">7.4.2 L2 Key（subtask/procedure 级）</font>
<font style="color:rgb(36, 41, 47);">对 grounded_plan 里的每个 </font>`<font style="color:rgb(36, 41, 47);">nav_group</font>`<font style="color:rgb(36, 41, 47);"> 做 fingerprint：</font>

```plain
fingerprint = {
  "group_point": group.get("point"),  # 可选
  "step_types": [st["type"] for st in group["steps"]],
  "alts": [st.get("alt_m") for st in group["steps"] if st["type"]=="GUIDED"],
  "waits": [st.get("seconds") for st in group["steps"] if st["type"]=="WAIT"],
  "optimize_for": grounded.get("optimize_for","none"),
  "altitude_m": grounded.get("altitude_m",{})
}
fingerprint_text = json.dumps(fingerprint, sort_keys=True)
```

+ <font style="color:rgb(36, 41, 47);">value：存“该 nav_group 的 procedure template 信息”，最简单做法是存 </font>`<font style="color:rgb(36, 41, 47);">group["steps"]</font>`<font style="color:rgb(36, 41, 47);"> 的类型结构（不含坐标）+ 默认 wait/alt；命中后你用 deterministic instantiate/compile 生成命令即可（从而跳过 coder）</font>

### <font style="color:rgb(36, 41, 47);">7.4.3 HierMemory 在 ours pipeline 里如何用</font>
+ <font style="color:rgb(36, 41, 47);">L1 命中：直接返回 commands（llm_calls=0）</font>
+ <font style="color:rgb(36, 41, 47);">L2 命中：对 hit 的 groups deterministic compile（llm_calls 不增加）</font>
+ <font style="color:rgb(36, 41, 47);">L2 miss：只对 miss 部分调用 coder（llm_calls 增加 1）</font>

<font style="color:rgb(36, 41, 47);">这样你就能在 session 中看到 </font>**calls/tokens/latency**<font style="color:rgb(36, 41, 47);"> 随 turn 显著下降（你想要的“越用越好”）。</font>

---

## <font style="color:rgb(36, 41, 47);">7.5 Oracle Retrieval（上限）</font>
+ <font style="color:rgb(36, 41, 47);">L1：用 </font>`<font style="color:rgb(36, 41, 47);">mission_id</font>`<font style="color:rgb(36, 41, 47);"> 精确 match（100% 命中）</font>
+ <font style="color:rgb(36, 41, 47);">直接返回上次成功的 commands</font>
+ <font style="color:rgb(36, 41, 47);">用于论文讨论“检索上限 vs 可实现检索”</font>

---

# <font style="color:rgb(36, 41, 47);">8. 类 D：工具/Oracle/Guard baseline（建议补齐，且实现很稳）</font>
---

## <font style="color:rgb(36, 41, 47);">8.1 Oracle Compiler baseline（上限参照，极稳）</font>
<font style="color:rgb(36, 41, 47);">这个 baseline 用来在 coder 消融中当上限（你也提到可选 Oracle Compiler）。</font>

### <font style="color:rgb(36, 41, 47);">签名</font>
```plain
def run_oracle_compiler(mi: MissionInput) -> BaselineResult:
    grounded = mi["oracle_grounded_plan"]  # evaluator 提供（由真实 IR + inventory 生成）
    cmds = compile_grounded_to_commands(grounded)  # 你已有
    return BaselineResult(commands=cmds, llm_calls=0, ...)
```

<font style="color:rgb(36, 41, 47);">注意：这个 baseline </font>**不是公平方法**<font style="color:rgb(36, 41, 47);">，只作为上限参照（论文写清楚即可）。</font>

---

## <font style="color:rgb(36, 41, 47);">8.2 LLM + Tool (TSP/Detour) baseline（强烈建议）</font>
<font style="color:rgb(36, 41, 47);">它等价于“语义理解靠 LLM，路径优化/避障靠经典规划”，非常贴近 UAV‑VLPA* 的贡献点。</font>

### <font style="color:rgb(36, 41, 47);">签名</font>
```plain
def run_llm_plus_tool_tsp(
    mi: MissionInput,
    llm: ChatLLM,
    *,
    planner_version: str,   # 用 P0 或 P1
    gen: dict
) -> BaselineResult:
```

### <font style="color:rgb(36, 41, 47);">实现流程（固定）</font>
1. <font style="color:rgb(36, 41, 47);">用 Planner 生成 IR（P0 或 P1）</font>
2. <font style="color:rgb(36, 41, 47);">deterministic grounding：</font>`<font style="color:rgb(36, 41, 47);">build_grounded_plan</font>`
3. **不调用 coder LLM**<font style="color:rgb(36, 41, 47);">，直接用 deterministic compiler：</font>
    - <font style="color:rgb(36, 41, 47);">compiler 内部已包含 shortest path 的 ordering（Held-Karp / greedy）</font>
    - <font style="color:rgb(36, 41, 47);">已包含 detour around NFZ rectangles</font>
4. <font style="color:rgb(36, 41, 47);">输出 commands</font>

<font style="color:rgb(36, 41, 47);">这样 baseline 的意义非常清晰：</font>

+ <font style="color:rgb(36, 41, 47);">如果它已经很强，说明</font>**路径优化主要靠工具即可**<font style="color:rgb(36, 41, 47);">；</font>
+ <font style="color:rgb(36, 41, 47);">如果 ours(C3) 仍更好，说明</font>**模型对约束与格式的内化 + 端到端鲁棒性**<font style="color:rgb(36, 41, 47);">有价值。</font>

---

## <font style="color:rgb(36, 41, 47);">8.3 LLM direct guarded baseline</font>
<font style="color:rgb(36, 41, 47);">意义：证明</font>**仅靠后处理 guard**<font style="color:rgb(36, 41, 47);">不足以达到你的 tuned 系统（尤其是 missing_target / 语义理解）。</font>

### <font style="color:rgb(36, 41, 47);">签名</font>
```plain
def run_llm_direct_guarded(mi, llm, *, model_version, gen) -> BaselineResult:
```

### <font style="color:rgb(36, 41, 47);">Guard 必须做这几件事（确定性，不引入额外 LLM）</font>
1. **JSON 修复**<font style="color:rgb(36, 41, 47);">（若解析失败：尽量提取 </font>`<font style="color:rgb(36, 41, 47);">[...]</font>`<font style="color:rgb(36, 41, 47);">；必要时调用 repair prompt 1 次）</font>
2. **过滤 forbidden tokens**<font style="color:rgb(36, 41, 47);">：删除任何包含 TAKEOFF/LAND/RTL/ARM 的命令（如果删空，返回空）</font>
3. **高度 clamp**<font style="color:rgb(36, 41, 47);">：对 GUIDED 的 ALT clamp 到 [min,max]</font>
4. **NFZ detour**<font style="color:rgb(36, 41, 47);">：对相邻 GUIDED 段，如果穿越 NFZ rect，则插入 detour 点（调用你已有 </font>`<font style="color:rgb(36, 41, 47);">compute_detour_if_needed</font>`<font style="color:rgb(36, 41, 47);"> 逻辑在 compiler 里已经实现；你可以复用或直接用 compiler 重建）</font>
5. **不做 missing_target 修复**<font style="color:rgb(36, 41, 47);">（避免用 oracle 信息作弊）</font>

<font style="color:rgb(36, 41, 47);">这个 baseline 的实现非常稳，也非常容易解释：它是“工程兜底”，不是“任务理解”。</font>

---

# <font style="color:rgb(36, 41, 47);">9. 最后给 Codex 的“落地文件结构”建议（避免实现走偏）</font>
<font style="color:rgb(36, 41, 47);">建议按下面结构实现（测评脚本只需 import </font>`<font style="color:rgb(36, 41, 47);">baselines.registry</font>`<font style="color:rgb(36, 41, 47);">）：</font>

```plain
baselines/
  __init__.py
  types.py          # MissionInput, BaselineResult
  prompts.py        # 全部 prompt 常量（上面给的）
  llm_iface.py      # ChatLLM protocol + 你本地 QwenPool wrapper（可选）
  utils_json.py     # parse_json_list, repair_once
  utils_guard.py    # guard 修复逻辑
  retriever.py      # FAISS/embedding 构建 + cache
  memory.py         # NoMemory/FlatMemory/HierMemory/OracleMemory
  ours_pipeline.py  # run_ours_pipeline
  direct.py         # run_llm_direct/run_llm_cot_direct/run_flat_rag_direct/run_llm_direct_guarded
  tool_baselines.py # run_llm_plus_tool_tsp
  external.py       # run_uav_vla/run_uav_vlpa_star wrappers
  oracle.py         # run_oracle_compiler
  registry.py       # BASELINES: dict[str, callable]
```

`<font style="color:rgb(36, 41, 47);">registry.py</font>`<font style="color:rgb(36, 41, 47);"> 里做统一分发：</font>

```plain
BASELINES = {
  "ours_base_nomem": lambda mi, ctx: run_ours_pipeline(mi, ctx.llm, planner_version="P0", coder_version="C0", memory_mode="off", ...),
  ...
  "llm_direct": run_llm_direct,
  "llm_cot_direct": run_llm_cot_direct,
  "flat_rag_direct": run_flat_rag_direct,
  "llm_plus_tool_tsp": run_llm_plus_tool_tsp,
  "oracle_compiler": run_oracle_compiler,
  "uav_vla": run_uav_vla,
  "uav_vlpa_star": run_uav_vlpa_star,
}
```

---

# <font style="color:rgb(36, 41, 47);">10. 你关心的“绝对不能出错”的点（我替你把坑提前堵上）</font>
1. **所有 baseline 输出必须是 **`**list[str]**`
    - <font style="color:rgb(36, 41, 47);">即使模型输出字符串，也必须 parse 成 list</font>
    - <font style="color:rgb(36, 41, 47);">parse 失败：返回 </font>`<font style="color:rgb(36, 41, 47);">[]</font>`<font style="color:rgb(36, 41, 47);"> + </font>`<font style="color:rgb(36, 41, 47);">parse_ok=False</font>`<font style="color:rgb(36, 41, 47);">（不要返回原始文本）</font>
2. **命令词表必须严格**<font style="color:rgb(36, 41, 47);">：只允许 </font>`<font style="color:rgb(36, 41, 47);">GUIDED</font>`<font style="color:rgb(36, 41, 47);"> 与 </font>`<font style="color:rgb(36, 41, 47);">WAIT</font>`
    - <font style="color:rgb(36, 41, 47);">你数据集的 coder prompt和 validator 都是这个定义</font>
3. **坐标精度**<font style="color:rgb(36, 41, 47);">：禁止 round</font>
    - <font style="color:rgb(36, 41, 47);">coder prompt明确要求 “Copy X/Y EXACTLY”</font>
    - <font style="color:rgb(36, 41, 47);">validator 也会测 </font>`<font style="color:rgb(36, 41, 47);">PRECISION_LOSS</font>`
4. **avoid_zones detour**<font style="color:rgb(36, 41, 47);">：建议统一走你 compiler 的 </font>`<font style="color:rgb(36, 41, 47);">compute_detour_if_needed</font>`
    - <font style="color:rgb(36, 41, 47);">这样 guard / tool baseline / oracle compiler 都一致</font>
5. **Memory 的命中阈值**<font style="color:rgb(36, 41, 47);">：推荐沿用你在线 v2 的 τ_hit/τ_margin/top_k</font>
    - <font style="color:rgb(36, 41, 47);">否则论文解释会割裂（“离线/在线不一致”）</font>

---

<font style="color:rgb(36, 41, 47);">如果你愿意，我可以在下一条消息里把上面每个 baseline 的 </font>**“最小可运行伪代码”**<font style="color:rgb(36, 41, 47);"> 进一步展开成更接近实际 Python 文件的形式（每个函数包含具体字段名、返回 BaselineResult 的模板、以及推荐的 error handling）。但即使你现在就把这份规格交给 Codex，也已经足够把所有 baseline 一次性实现并能被测评脚本调用。</font>

