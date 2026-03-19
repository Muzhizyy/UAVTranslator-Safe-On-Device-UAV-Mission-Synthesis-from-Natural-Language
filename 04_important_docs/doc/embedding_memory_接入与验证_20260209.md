# Embedding Memory 接入与验证（2026-02-09）

## 1. 代码改动（增量，不覆盖旧实现）

- 新增独立 Embedding 编码器（HF 本地模型，均值池化 + L2 normalize）
  - `baselines/memory.py:64`
- 新增 embedding memory 形态：
  - `FlatEmbeddingMemory`：`baselines/memory.py:405`
  - `HierEmbeddingMemory`：`baselines/memory.py:525`
- 新增 Dense 检索器（带 TF-IDF 兜底），并加入：
  - 批量向量化 `add_many`（减少 L2 写回开销）`baselines/memory.py:317`
  - key 去重更新（避免重复 key 导致判定失效）`baselines/memory.py:329`
- 调整 embedding 层级命中判定（解决向量空间高相似下 margin 过严问题）
  - `MEM_EMBED_TAU_MARGIN` + near-perfect top1 shortcut
  - `baselines/memory.py:534`
- 注册新 baseline 与 memory builder：
  - `ours_best_p1_gc_c2_v1_tcheck_flat_embed`、`ours_best_p1_gc_c2_v1_tcheck_hier_embed`
  - `baselines/registry.py:386`, `baselines/registry.py:397`
  - `MEMORY_BUILDERS` 增加 `flat_embed/hier_embed`
  - `baselines/registry.py:447`
- 评测脚本会按 baseline id 自动选 embedding memory builder：
  - `scripts/eval_uav_memtune_baselines_v3.py:1004`

## 2. 运行参数（当前环境）

- 当前环境无法直连 HuggingFace 公网，因此默认采用本地可用模型：
  - `MEM_EMBED_MODEL=Qwen/Qwen2.5-7B-Instruct`
- 推荐环境变量：
  - `HF_HOME=/root/autodl-tmp/zyy/hf_cache`
  - `TRANSFORMERS_CACHE=/root/autodl-tmp/zyy/hf_cache/transformers`
  - `MEM_EMBED_DEVICE=cpu`

## 3. 功能验证结果

### 3.1 FlatEmbeddingMemory 冒烟测试

- 测试结论：写回后可命中、返回 memory context。
- 结果：
  - 写回前：`hit=False`
  - 写回后：`hit=True`，`score=0.8675`

### 3.2 与现有 sessions 评测代码兼容性（同一代码路径）

- 使用 `worker_sessions` 原生流程做验证（非改写评测主逻辑），baseline id 使用 `hier_embed` 触发新 builder。
- mini 数据集路径：
  - `tmp/memory_embed_mini_dataset_f4`
- 输出路径：
  - `output_eval_memory_embed_stub_sessions/run_stub_f4_20260209/sessions/unit_hier_embed/sessions.rank00.jsonl`
- 结果（F4 依赖类组合指令，3 turns）：
  - `turn_ok=3/3`
  - `l1_hit_turns=2/3`
  - `l2_hit_count_sum=4`
  - `l2_total_sum=6`

说明：该结果表明在组合/依赖型（F4）场景下，多层记忆（L1 + L2）均可在 sessions 评测链路中被触发并正常工作。

### 3.3 另一组 mini 验证（multi-target）

- 输出路径：
  - `output_eval_memory_embed_stub_sessions/run_stub_mini_20260209_v3/sessions/unit_hier_embed/sessions.rank00.jsonl`
- 结果（3 turns）：
  - `turn_ok=3/3`
  - `l1_hit_turns=2/3`
  - `l2_hit_count_sum=6`
  - `l2_total_sum=9`

## 4. 结论

- 已完成“独立 embedding memory”增量接入（保留旧 TF-IDF 路径不变）。
- 已确认可适配当前评测代码中的 memory 会话链路（`worker_sessions` + `pick_mem_builder`）。
- 已用组合类指令（F4）验证多层记忆机制可触发且输出有效。

