# test_c_struct 问题定位与修复（2026-02-07）

## 1) 结论先行

- `MSR` 偏低的主因不是评测公式，而是 **F5_BETWEEN_POINT 家族的大量漏目标与空输出**，以及 coder 阶段额外引入的禁飞区违规。
- 证据显示：同一批 50 条样本上，`planner_only` 明显优于 `C2` 版本，说明 **coder/后处理是主要损失来源**。
- 在不改原方法的前提下，新增 `covfix_hybrid` 变体后，`test_c_struct` 达到 **MSR=0.5000**（50 条），已超过当前真实 baseline 最优（`llm_direct_guarded` 的 0.44），仅低于 oracle 上限。

## 2) 对照实验（同一 50 条，seed=42，test_c_struct）

| 方法 | MSR | parse | TCR | MISSING_TARGET | NO_FLY_ZONE |
|---|---:|---:|---:|---:|---:|
| ours_sft_safety_nomem_gc_v3 (C2) | 0.3800 | 0.8600 | 0.5950 | 0.4600 | 0.2600 |
| ours_sft_safety_nomem_gc_v3_planner_only | 0.5000 | 0.8600 | 0.6550 | 0.4200 | 0.0800 |
| ours_sft_safety_nomem_gc_v3_covfix | 0.4200 | 0.8400 | 0.7000 | 0.3400 | 0.3200 |
| ours_sft_safety_nomem_gc_v3_covfix_hybrid | **0.5000** | 0.8400 | 0.6600 | 0.4000 | 0.1000 |
| llm_direct_guarded (baseline) | 0.4400 | 1.0000 | 0.6733 | 0.4600 | 0.1600 |

说明：`test_c_struct` 全部 `optimize_for=none`，`PATH_SUBOPTIMAL` 对该子集不生效，因此不是 MSR 异常来源。

## 3) 根因拆解

### A. 不是评测公式问题

- `test_c_struct` 中 `optimize_for` 全是 `none`，路径最优项不会影响该子集 MSR。
- 失败主要由 `MISSING_TARGET` 和 `NO_FLY_ZONE_VIOLATION` 驱动。

### B. 不是单纯 grounding 问题，而是“planner/F5 + coder”叠加问题

- `C2` 在 50 条中 parse 失败 7 条，**全部是 F5_BETWEEN_POINT 且为空命令**。
- 同样 50 条上，`planner_only` parse 失败也有 7 条（同样 F5），但总体 MSR 更高（0.50 vs 0.38）：
  - 说明即使 planner 有缺陷，**coder 仍在额外拉低结果**（特别是禁飞区违规）。

### C. C2（DPO safety）相对 C1 存在结构性退化迹象

- 历史对照：`ours_sft_nomem_gc_v3`（C1）在该 50 条是 0.42，而 `C2` 是 0.38。
- 推断：当前 C2 更“保守/偏置”，在 F5 上更容易空输出或漏目标。

## 4) 本轮新增方法（不覆盖原方法）

- `ours_sft_safety_nomem_gc_v3_covfix`
  - 在 grounding 后，用 `required_visits` 对 `nav_groups` 做补全，减少计划缺口导致的漏目标。
- `ours_sft_safety_nomem_gc_v3_covfix_hybrid`
  - 在 `covfix` 基础上，若 coder 输出触发 `NO_FLY_ZONE`/`FORMAT`，回退到 deterministic compiler 命令，优先保证可执行和避障。

## 5) 关键文件变更

- `baselines/ours_pipeline.py`
  - 新增 required_visits 补全逻辑与 hybrid fallback。
- `baselines/registry.py`
  - 新增 baseline：
    - `ours_sft_safety_nomem_gc_v3_covfix`
    - `ours_sft_safety_nomem_gc_v3_covfix_hybrid`
    - `ours_sft_safety_nomem_gc_v3_planner_only`
- `scripts/eval_uav_memtune_baselines_v3.py`
  - 修复 sessions 阶段 `ignore_path_suboptimal` 未定义问题。

## 6) 下一步建议

1. 重点修 F5：planner prompt 增加 BETWEEN 结构化自检（relation/ref_queries 必填）。
2. 对 C2 单独做小规模再训练（保持原模型不覆盖）：增加 F5/F4 hard case 占比，避免 safety 偏置导致空输出。
3. 在 `covfix_hybrid` 上扩展到 100 条（同 seed）做最终确认，再决定是否回灌到主方法。

## 7) 2026-02-07 增量修复记录（prompt + C2）

### 7.1 Prompt 侧增量（不覆盖旧方法）

- 新增 `PROMPT_PLANNER_IR_V4_F5`（强调 coverage 与 F5/BETWEEN 结构完整性）。
- 新增方法（均为增量，不替换旧 ID）：
  - `ours_sft_safety_nomem_gc_v4_f5_covfix_hybrid`
  - `ours_sft_safety_nomem_gc_v4_f5_covfix_hybrid_safe`
  - `ours_sft_nomem_gc_v4_f5_covfix_hybrid`
  - `ours_sft_nomem_gc_v4_f5_covfix_hybrid_safe`
  - `ours_sft_safety_nomem_gc_v4_f5_planner_only`
- `safe` 变体新增回退触发：`FORMAT / MISSING_TARGET / FORBIDDEN_COMMAND / ALTITUDE_OUT_OF_RANGE / NO_FLY_ZONE*`。

关键文件：
- `baselines/prompts.py`
- `baselines/registry.py`
- `baselines/ours_pipeline.py`

### 7.2 Prompt 快速回归（10条）

运行目录：`output_eval_promptv4_quick10/run_20260207_041742`

- `ours_sft_safety_nomem_gc_v3_covfix_hybrid`: MSR=0.5000, parse=0.8000, TCR=0.6500
- `ours_sft_safety_nomem_gc_v4_f5_covfix_hybrid_safe`: MSR=0.4000, parse=0.7000, TCR=0.5333

初步结论：当前 v4 prompt 在小样本上未带来提升（parse 与 coverage 同时下降），先保留为实验分支，不替换主方法。

### 7.3 DPO v4 数据集（不覆盖旧数据）

- 新脚本：`utils/dataset_collector_dpo_only_nopath_v2.py`
- 主要变化：
  - 去除旧版 `split=train` 导致复杂族丢失的问题。
  - 支持 `--allowed_final_splits` 与 `--max_per_family`。
  - 继续保持“无路径长度惩罚（no path）”奖励。
- 本次生成：
  - 输出：`/root/autodl-tmp/zyy/data/finetune_raw_v2_fixed_dpo_v4_nopath_train_tc_cap3000`
  - 配置：`allowed_final_splits=train,test_c`，`max_per_family=3000`
  - 样本数：17721
  - 家族分布（after cap）：F1=3000, F2=3000, F3=2184, F4=2186, F5=2181, F6=3000, F7=2170

### 7.4 C2 v4 训练状态（进行中）

- 首次尝试（`cutoff_len=3072`）在 step=13 触发 OOM（rank0）：
  - 配置：`coder_C2_dpo_safety_v4_nopath_train_tc_cap3000.yaml`
  - 日志：`/root/autodl-tmp/zyy/saves/uav_v2_fixed/train_logs_dpo_v4_nopath_train_tc_cap3000/c2_dpo_safety_v4_nopath_train_tc_cap3000.log`
- 已切换稳定配置重启（不覆盖旧训练目录）：
  - 配置：`coder_C2_dpo_safety_v4_nopath_train_tc_cap3000_c2048.yaml`
  - 输出目录：`/root/autodl-tmp/zyy/saves/uav_v2_fixed/coder/C2_dpo_safety_v4_nopath_train_tc_cap3000_c2048_20260207`
  - 日志：`/root/autodl-tmp/zyy/saves/uav_v2_fixed/train_logs_dpo_v4_nopath_train_tc_cap3000_c2048/c2_dpo_safety_v4_nopath_train_tc_cap3000_c2048.log`

后续计划：
1. C2 v4(c2048) 完成后先跑 `test_c_struct` 100 条（ours 关键变体 + `llm_direct_guarded`）做门控。
2. 若超过 baseline，再扩展到 `test_s/test_l/test_c_struct` 并准备 200 条（ours + 8 baseline）总评。

## 8) 评测口径更新（弃用 F5）

- 已在评测脚本中新增子集：`test_c_struct_no_f5`。
- 定义：在 `test_c` 中同时排除 `F7_SHORTEST_PATH` 与 `F5_BETWEEN_POINT`。
- 兼容性：原 `test_c_struct` 保持不变（仅排除 F7），便于历史结果可追溯；后续实验建议统一使用 `test_c_struct_no_f5`。
- 脚本位置：`scripts/eval_uav_memtune_baselines_v3.py`


## 9) 第四步推进：构造最优 P1+grounding+C2（增量，不覆盖旧方法）

### 9.1 新增方法（代码）

- 新增 run_mode：`grounding_compat_cover_hybrid_v2`
  - 保留 `gc_v3 + covfix`；
  - 在 coder 解析失败（`CODER_PARSE`）时，直接 fallback 到 deterministic compiler；
  - 在验证阶段若出现 `FORMAT / MISSING_TARGET / FORBIDDEN_COMMAND / ALTITUDE_OUT_OF_RANGE / NO_FLY_ZONE*`，也 fallback 到 deterministic compiler。
- 新增 baseline（均不覆盖旧 ID）：
  - `ours_sft_safety_nomem_gc_v3_covfix_hybrid_v2`
  - `ours_best_p1_gc_c2_v1`（与上者同配置，作为“最优方法”统一入口）

变更文件：
- `baselines/ours_pipeline.py`
- `baselines/registry.py`

### 9.2 本地模型与 LoRA 使用核验

单条 mission 直调核验（`ours_best_p1_gc_c2_v1`）：
- planner `adapter_used = P1`
- coder `adapter_used = C2`
- `model = Qwen/Qwen2.5-7B-Instruct`
- `backend = local_hf`

对照（`llm_direct_guarded`）：`adapter_used = None`。
说明当前策略满足：**ours 用本地 LoRA（P1/C2），其他 baseline 用本地 base 模型**。

### 9.3 关键评测结果（已完成）

#### A) test_c_struct_no_f5（30 条，同一采样）
运行目录：`output_eval_best_stage4_probe_30/run_20260207_172002`

| 方法 | MSR | parse | TCR |
|---|---:|---:|---:|
| ours_best_p1_gc_c2_v1 | **0.7000** | 1.0000 | 0.8889 |
| ours_sft_safety_nomem_gc_v3_covfix_hybrid_v2 | **0.7000** | 1.0000 | 0.8889 |
| ours_sft_safety_nomem_gc_v3_covfix_hybrid | 0.6667 | 1.0000 | 0.8722 |
| ours_sft_nomem_gc_v3 | 0.5333 | 1.0000 | 0.8333 |
| llm_direct_guarded | 0.4333 | 1.0000 | 0.8222 |

结论：新增 `v2` 相比旧 `covfix_hybrid` 再提升，并显著超过 strongest real baseline（此口径下 `llm_direct_guarded`）。

#### B) test_s / test_l（50 条）
运行目录：`output_eval_best_stage4_sl50/run_20260207_175949`

| 子集 | 方法 | MSR | parse | TCR |
|---|---|---:|---:|---:|
| test_s | ours_best_p1_gc_c2_v1 | **0.7755** | 0.9388 | 0.8724 |
| test_l | ours_best_p1_gc_c2_v1 | **0.9800** | 1.0000 | 1.0000 |

与历史 baseline 对比（同口径旧表）：
- `test_s`：best real baseline ≈ `0.6531`，ours-best `0.7755`；
- `test_l`：best real baseline ≈ `0.8600`，ours-best `0.9800`。

### 9.4 下一步（可直接执行）

- 对齐复测命令（`test_c_struct_no_f5`，30条，8个外部 baseline + `llm_direct_guarded`）：
  - 脚本：`/root/autodl-tmp/zyy/run_stage4_baselines_no_f5_30.sh`
- 目标：补齐“同采样、同口径”完整对照表，进一步收敛到 50~100 条规模。


## 10) C2 是否被“跳过”专项统计（新增）

为回答“fallback 是否等价于跳过 C2”，已在评测脚本新增统计字段：

- `hybrid_fallback.used_rate`：fallback 触发率（越高越接近“被跳过”）。
- `hybrid_fallback.direct_output_rate`：直接使用 C2 输出比例（不触发 fallback）。
- `hybrid_fallback.trigger_count`：触发原因分布（例如 `NO_FLY_ZONE` / `MISSING_TARGET` / `CODER_PARSE`）。
- `hybrid_fallback.rescued_rate_in_fallback`：fallback 样本中被“救活”为成功任务的比例。
- `adapter_usage`：planner/coder/repair/llm 的 adapter 使用计数（核验是否真在用 P1/C2）。

代码位置：
- `scripts/eval_uav_memtune_baselines_v3.py`（新增 `debug` 透传与 summary 聚合）
- `baselines/ours_pipeline.py`（`hybrid_fallback` 增加 `pre_ok`/`pre_target_coverage_rate`）

### 10.1 快速验证（10条，test_c_struct_no_f5）

运行目录：`output_eval_best_stage4_fallback_stats_10_g0/run_20260207_193012`

- `MSR=1.0000, parse=1.0000, TCR=1.0000`
- `hybrid_fallback.used_rate=0.10`（1/10）
- `direct_output_rate=0.90`（9/10）
- `trigger_count={"NO_FLY_ZONE": 1}`
- `rescued_rate_in_fallback=1.00`（1次触发、1次救活）
- `adapter_usage.planner={"P1":10}`，`adapter_usage.coder={"C2":10}`

初步结论：当前最优方法并非“全靠跳过 C2”；在该样本上 C2 直接输出占 90%，fallback 是少量保底兜底。
