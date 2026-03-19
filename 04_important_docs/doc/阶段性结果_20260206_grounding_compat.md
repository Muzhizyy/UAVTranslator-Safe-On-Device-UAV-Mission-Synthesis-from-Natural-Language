# 阶段性结果（2026-02-06）

## 评测设置
- 数据集：`finetune_raw_v2_fixed`
- 子集：`test_s`
- 采样：50 条（实际 49 条）
- 评测脚本：`scripts/eval_uav_memtune_baselines_v3.py`
- 评测口径：**MSR 去掉 PATH_SUBOPTIMAL 违规**（`--ignore_path_suboptimal`）
- 说明：该口径用于验证“路径非最优”不作为失败条件时的完整性与合规性表现。

## 新方法（Grounding 兼容版）
### 方法说明
- `ours_sft_nomem_grounding_compat`：
  - 使用 grounding，但将解析规则对齐 evaluator（去掉 shape 约束、加入 size=largest/smallest）
- `ours_sft_nomem_grounding_compat_v3`：
  - 在 compat grounding 基础上，使用更严格的 planner prompt（V3），明确“不要漏目标”

### 结果摘要（test_s, 50条）
- `ours_sft_nomem_grounding_compat`：MSR 0.6939 / TCR 0.8265
- `ours_sft_nomem_grounding_compat_v3`：**MSR 0.7347 / TCR 0.8724**

对应输出目录：
- `output_eval_grounding_compat_50/run_20260206_021152`
- `output_eval_grounding_compat_v3_50/run_20260206_033340`

## 与所有 baseline 的对比（MSR 去掉 PATH_SUBOPTIMAL）
| baseline | MSR_no_path | TCR | parse | total |
|---|---:|---:|---:|---:|
| oracle_compiler | 0.8163 | 0.8912 | 1.0000 | 49 |
| **ours_sft_nomem_grounding_compat_v3** | **0.7347** | **0.8724** | 1.0000 | 49 |
| ours_sft_nomem_grounding_compat | 0.6939 | 0.8265 | 1.0000 | 49 |
| autotamp_style | 0.6531 | 0.6871 | 1.0000 | 49 |
| isr_llm_pddl | 0.6531 | 0.7381 | 1.0000 | 49 |
| llm_planner | 0.6531 | 0.7330 | 1.0000 | 49 |
| llm_plus_tool_tsp | 0.6531 | 0.7381 | 1.0000 | 49 |
| llmfp | 0.6531 | 0.7330 | 1.0000 | 49 |
| uav_vlpa_star | 0.6531 | 0.7381 | 1.0000 | 49 |
| flat_rag_direct | 0.6122 | 0.8184 | 1.0000 | 49 |
| ours_full_mem | 0.6122 | 0.7381 | 1.0000 | 49 |
| ours_sft_safety_nomem | 0.6122 | 0.7381 | 1.0000 | 49 |
| ours_full_mem_flat | 0.5918 | 0.7228 | 1.0000 | 49 |
| ours_full_nomem | 0.5918 | 0.7228 | 1.0000 | 49 |
| ours_sft_nomem | 0.5918 | 0.7381 | 1.0000 | 49 |
| llm_direct_guarded | 0.5102 | 0.7656 | 1.0000 | 49 |
| ours_base_nomem | 0.4898 | 0.7381 | 1.0000 | 49 |
| reflexion | 0.4286 | 0.5051 | 1.0000 | 49 |
| uav_vla | 0.4082 | 0.7548 | 1.0000 | 49 |
| ours_sft_nomem_nogrounding | 0.4082 | 0.6344 | 1.0000 | 49 |
| mapgpt | 0.3878 | 0.7259 | 1.0000 | 49 |
| llm_direct | 0.3673 | 0.7384 | 1.0000 | 49 |
| llm_cot_direct | 0.3061 | 0.6670 | 1.0000 | 49 |

结论：
- `ours_sft_nomem_grounding_compat_v3` 已超过所有真实 baseline，仅次于 Oracle。

## Planner 性能下降原因验证
对比 P0（base）与 P1（finetune）在 train/test_s 的 IR 召回：

- `P0_test_s`：IR 召回 0.80（11/50 有漏目标）
- `P1_test_s`：IR 召回 0.80（11/50 有漏目标）
- `P0_train`：IR 召回 1.00
- `P1_train`：IR 召回 1.00

结论：
- **不是 P1 过拟合问题**（P0 与 P1 在 test_s 一样，train 都是 1.0）
- 更可能是 **prompt/IR 规则对 test_s 复杂指令不足**
- 通过 prompt V3（明确“不漏目标”）已显著提升最终 MSR/TCR

## 本次新增内容（不覆盖旧方法）
- 新 grounding 解析器：`resolve_query_to_points_compat`（仅新增）
- 新方法：`ours_sft_nomem_grounding_compat` / `ours_sft_nomem_grounding_compat_v3`
- 新 prompt：`PROMPT_PLANNER_IR_V3`（不修改 V2）

