# Baseline 缺失资源清单（Qwen 替代 + 去 GPU/许可证 + 可用现有数据集替代）

> 说明：已假设 **VLM/LLM 均由本项目 Qwen 替代**，且**不再计入 GPU 与许可证**；  
> 若某 baseline 的缺失数据集可直接用本项目数据替代，则不再列入“缺失”。  
> 表中仅保留**仍然缺失且无法用当前项目数据集替代**的资源。

---

## 缺失资源表（精简版）

| Baseline | 仍缺资源（非模型/非 GPU/非许可证/非可替代数据集） | 备注 |
| --- | --- | --- |
| **AutoTAMP** (`baseline/AutoTAMP`) | **Gurobi 优化器软件** | 若保留其原始 TAMP 求解流程则需要；若改为你现有 deterministic compiler 可不需要 |
| **LLM‑PDDL 风格** (`baseline/llm4pddl`) | **pyperplan 子模块** + **UAV 任务的 PDDL domain/problem 定义** | 需要补齐子模块与 UAV 版 PDDL 描述 |
| **LLMFP** (`baseline/LLMFP`) | **Z3 / OR‑Tools 求解器**（至少一种） +（可选）**VAL** | LLMFP 依赖形式化求解器，不可用数据集替代 |

---

## 说明
- **未出现在表中的 baseline**：在“Qwen 替代模型 + 不计 GPU/许可证 + 可用现有数据集替代”的前提下，不再缺额外资源。  
- 若你希望按“原论文代码原样复现”，则仍需其原始仿真环境与数据集（但此处已按你要求移除）。
