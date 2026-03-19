# main2_mobicom_polished (11) 一致性核验（2026-02-13）

## 1) 方法章节：与当前项目实现的主要偏差

### A. 任务家族与生成逻辑（高优先级）

1. 论文写“五个家族 F1-F5”（`doc/main2_mobicom_polished (11).tex:314`），但当前数据生成脚本仍是七家族配置：
   - `utils/dataset_collector_v2_fixed.py:83`
   - `utils/dataset_collector_v2_fixed.py:84`

2. 论文中 F2 写“2--5 目标”（`doc/main2_mobicom_polished (11).tex:334`），而代码是：
   - simple 任务取 2 或 3，complex 任务取 3 或 4（`utils/dataset_collector_v2_fixed.py:960`）

3. 论文中 F3 写“编辑高度/停留/NFZ 等约束”（`doc/main2_mobicom_polished (11).tex:335`），但当前对应实现是同一目标执行两次（`F6_EDIT_ALT`），并非该描述：
   - `utils/dataset_collector_v2_fixed.py:1034`

### B. 切分规则（高优先级）

4. 论文写“两轴切分，Test-S > Test-C > Train”（`doc/main2_mobicom_polished (11).tex:413`-`doc/main2_mobicom_polished (11).tex:424`），
   但代码是三轴（scene/compositional/language）并且优先级为 `test_s > test_c > test_l > train`：
   - `utils/dataset_collector_v2_fixed.py:793`
   - `utils/dataset_collector_v2_fixed.py:799`
   - `utils/dataset_collector_v2_fixed.py:804`
   - `utils/dataset_collector_v2_fixed.py:1592`

### C. L2 机制描述（高优先级）

5. 论文写 L2 部分命中后会把片段“注入 Coder context”（`doc/main2_mobicom_polished (11).tex:636`-`doc/main2_mobicom_polished (11).tex:639`），
   当前实现并没有该路径：L2 仅在“全部命中且校验通过”时直接返回，否则走常规 Coder。
   - `baselines/ours_pipeline.py:414`
   - `baselines/ours_pipeline.py:429`

### D. Object quality gate 描述（中优先级）

6. 论文写了“坐标越界 clamp”和“按类别推断 optional 字段”（`doc/main2_mobicom_polished (11).tex:307`-`doc/main2_mobicom_polished (11).tex:309`），
   当前 `validate_and_fix_objects` 主要是跳过缺失中心点、填默认值，并未见 image-bounds clamp 逻辑：
   - `utils/dataset_collector_v2_fixed.py:813`

## 2) 实验章节：口径与数值一致性

### A. 主结果表与样本规模

- 论文写 Test-S(simple) 为 396 条（`doc/main2_mobicom_polished (11).tex:742`、`doc/main2_mobicom_polished (11).tex:770`），
  但表中 MSR/TCR 数值（如 Ours `0.940/0.985`，`doc/main2_mobicom_polished (11).tex:777`）对应的是“过滤后 Simple=364”的重算口径，而不是 396。

### B. Ablation 数值混口径

- `doc/main2_mobicom_polished (11).tex:889`-`doc/main2_mobicom_polished (11).tex:893` 的多项 Test-S 数值与当前“合并后口径”的重算结果不一致（例如 Planner-Only、No DPO/no mem）。

### C. 温度表与主结果口径不一致

- 温度表（`doc/main2_mobicom_polished (11).tex:936`-`doc/main2_mobicom_polished (11).tex:940`）采用的是 99(simple)+50(complex)=149 的温度扫参口径；
  与主结果表“过滤后 Simple=364”的口径不一致。

## 3) 已重绘图（按“Test-S 合并 + 过滤两类任务”的统一口径）

已更新以下图文件：

- `doc/figures/bar_msr_comparison.pdf`
- `doc/figures/bar_ablation.pdf`
- `doc/figures/line_temperature.pdf`

绘图脚本：

- `scripts/plot_mobicom_v11_simple_complex_figures_20260213.py`

说明：
- 三张图均由现有 `results.jsonl` 离线重算得到，不启动新实验。
- 若论文继续使用当前表格数值，需要同步修表，避免“图表口径不一致”。
