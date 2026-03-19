# 图表数据（test_s / test_l）

说明：仅包含用于柱状图的 baseline（Ours + 8 个外部基线）。

## test_s

| baseline | MSR_no_path | TCR | parse |
|---|---:|---:|---:|
| ours_sft_safety_nomem_gc_v3 | 0.7347 | 0.8622 | 1.0000 |
| autotamp_style | 0.6531 | 0.6871 | 1.0000 |
| isr_llm_pddl | 0.6531 | 0.7381 | 1.0000 |
| llmfp | 0.6531 | 0.7330 | 1.0000 |
| llm_planner | 0.6531 | 0.7330 | 1.0000 |
| mapgpt | 0.3878 | 0.7259 | 1.0000 |
| reflexion | 0.4286 | 0.5051 | 1.0000 |
| uav_vla | 0.4082 | 0.7707 | 1.0000 |
| uav_vlpa_star | 0.6531 | 0.7330 | 1.0000 |

## test_l

| baseline | MSR_no_path | TCR | parse |
|---|---:|---:|---:|
| ours_sft_safety_nomem_gc_v3 | 0.9400 | 0.9800 | 1.0000 |
| autotamp_style | 0.8600 | 0.8900 | 1.0000 |
| isr_llm_pddl | 0.8600 | 0.9100 | 1.0000 |
| llmfp | 0.8600 | 0.9100 | 1.0000 |
| llm_planner | 0.8600 | 0.9100 | 1.0000 |
| mapgpt | 0.6200 | 0.8100 | 1.0000 |
| reflexion | 0.5400 | 0.5600 | 1.0000 |
| uav_vla | 0.5800 | 0.7800 | 1.0000 |
| uav_vlpa_star | 0.8600 | 0.9100 | 1.0000 |
