# #!/usr/bin/env bash
# set -euo pipefail

# # =========================
# # User-configurable (env overridable)
# # =========================
# DATASET_DIR="${DATASET_DIR:-./data/finetune_raw_v2_fixed}"
# SAVE_ROOT="${SAVE_ROOT:-./saves/uav_v2_fixed}"
# CONFIG_DIR="${CONFIG_DIR:-./configs/uav_v2_fixed_auto}"

# PLANNER_BASE_MODEL="${PLANNER_BASE_MODEL:-Qwen/Qwen2.5-7B-Instruct}"
# CODER_BASE_MODEL="${CODER_BASE_MODEL:-Qwen/Qwen2.5-Coder-7B-Instruct}"

# TARGET_GBS_SFT="${TARGET_GBS_SFT:-64}"
# TARGET_GBS_DPO="${TARGET_GBS_DPO:-32}"

# CUT_LEN="${CUT_LEN:-4096}"
# WARMUP_RATIO="${WARMUP_RATIO:-0.05}"

# # =========================
# # HuggingFace mirror and cache settings
# # =========================
# # Default to hf-mirror.com for users in China
# export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"

# # Cache directory: ./hf_cache with hub and transformers subdirectories
# HF_CACHE_ROOT="${HF_CACHE_ROOT:-./hf_cache}"
# mkdir -p "${HF_CACHE_ROOT}/hub" "${HF_CACHE_ROOT}/transformers"

# export HF_HOME="${HF_CACHE_ROOT}"
# export HF_HUB_CACHE="${HF_CACHE_ROOT}/hub"
# export TRANSFORMERS_CACHE="${HF_CACHE_ROOT}/transformers"
# export HUGGINGFACE_HUB_CACHE="${HF_CACHE_ROOT}/hub"

# # =========================
# # Detect GPUs and bf16 support
# # =========================
# read -r NGPUS MIN_MEM_GB BF16_OK <<EOF
# $(python - <<'PY'
# import torch
# if not torch.cuda.is_available():
#     print("0 0 0")
#     raise SystemExit(0)

# n = torch.cuda.device_count()
# mems = [int(torch.cuda.get_device_properties(i).total_memory / 1024**3) for i in range(n)]
# min_mem = min(mems) if mems else 0
# bf16 = 1 if torch.cuda.is_bf16_supported() else 0
# print(n, min_mem, bf16)
# PY
# )
# EOF

# if [[ "${NGPUS}" -lt 1 ]]; then
#   echo "[FATAL] No CUDA GPUs detected. Abort."
#   exit 1
# fi

# # Respect CUDA_VISIBLE_DEVICES (torch already respects it).
# # Clamp to 8 GPUs as requested.
# if [[ "${NGPUS}" -gt 8 ]]; then
#   echo "[WARN] ${NGPUS} GPUs detected. This pipeline will use the first 8 visible GPUs."
#   export NPROC_PER_NODE=8
# else
#   export NPROC_PER_NODE="${NGPUS}"
# fi

# # LlamaFactory distributed training:
# # - It can auto launch torchrun if multiple GPUs are visible.
# # - FORCE_TORCHRUN can force torchrun behavior.
# export FORCE_TORCHRUN=1

# # =========================
# # Auto-select per-device batch and LoRA rank by min GPU memory
# # =========================
# if [[ "${MIN_MEM_GB}" -ge 48 ]]; then
#   BS_SFT=4; BS_DPO=2; LORA_RANK=32
# elif [[ "${MIN_MEM_GB}" -ge 32 ]]; then
#   BS_SFT=2; BS_DPO=1; LORA_RANK=32
# elif [[ "${MIN_MEM_GB}" -ge 24 ]]; then
#   BS_SFT=1; BS_DPO=1; LORA_RANK=16
# else
#   BS_SFT=1; BS_DPO=1; LORA_RANK=16
#   # Optional fallback: smaller context length for low-memory GPUs
#   CUT_LEN="${CUT_LEN_SMALL:-3072}"
# fi

# LORA_ALPHA=$((LORA_RANK * 2))

# EBS_SFT=$((BS_SFT * NPROC_PER_NODE))
# EBS_DPO=$((BS_DPO * NPROC_PER_NODE))
# GAS_SFT=$(( (TARGET_GBS_SFT + EBS_SFT - 1) / EBS_SFT ))
# GAS_DPO=$(( (TARGET_GBS_DPO + EBS_DPO - 1) / EBS_DPO ))

# if [[ "${BF16_OK}" -eq 1 ]]; then
#   AMP_BF16="true"; AMP_FP16="false"
# else
#   AMP_BF16="false"; AMP_FP16="true"
# fi

# # =========================
# # Print plan summary (English only)
# # =========================
# echo "============================================================"
# echo "UAV Fine-tuning Pipeline (v2_fixed)"
# echo "============================================================"
# echo "Dataset dir      : ${DATASET_DIR}"
# echo "Save root        : ${SAVE_ROOT}"
# echo "Config dir       : ${CONFIG_DIR}"
# echo "HF Endpoint      : ${HF_ENDPOINT}"
# echo "HF Cache         : ${HF_CACHE_ROOT}"
# echo "Visible GPUs     : ${NGPUS} (using ${NPROC_PER_NODE})"
# echo "Min GPU memory   : ${MIN_MEM_GB} GB"
# echo "Precision        : bf16=${AMP_BF16}, fp16=${AMP_FP16}"
# echo "LoRA             : rank=${LORA_RANK}, alpha=${LORA_ALPHA}, dropout=0.05"
# echo "SFT batches      : per_device_bs=${BS_SFT}, grad_acc=${GAS_SFT}, target_gbs=${TARGET_GBS_SFT}"
# echo "DPO batches      : per_device_bs=${BS_DPO}, grad_acc=${GAS_DPO}, target_gbs=${TARGET_GBS_DPO}"
# echo "Cutoff length    : ${CUT_LEN}"
# echo "============================================================"

# # =========================
# # Step 0: Prepare train-only DPO datasets + patch dataset_info.json
# # =========================
# echo ""
# echo "============================================================"
# echo "[0/4] Preparing train-only DPO datasets and patching dataset_info.json"
# echo "============================================================"

# python - <<'PY'
# import os, json, sys

# dataset_dir = os.environ.get("DATASET_DIR", "./data/finetune_raw_v2_fixed")
# info_path = os.path.join(dataset_dir, "dataset_info.json")
# coder_train_path = os.path.join(dataset_dir, "splits", "coder_sft_train.json")

# def fatal(msg: str):
#     print(f"[FATAL] {msg}")
#     sys.exit(1)

# if not os.path.exists(info_path):
#     fatal(f"dataset_info.json not found: {info_path}")
# if not os.path.exists(coder_train_path):
#     fatal(f"coder_sft_train.json not found: {coder_train_path}")

# with open(coder_train_path, "r", encoding="utf-8") as f:
#     coder_train = json.load(f)

# train_mids = set()
# for r in coder_train:
#     mid = (r.get("meta", {}) or {}).get("mission_id") or r.get("mission_id")
#     if mid is not None:
#         train_mids.add(mid)

# print(f"[INFO] Train missions (from coder_sft_train): {len(train_mids)}")

# def filter_dpo(src_rel: str, dst_rel: str):
#     src_path = os.path.join(dataset_dir, src_rel)
#     dst_path = os.path.join(dataset_dir, dst_rel)

#     if not os.path.exists(src_path):
#         fatal(f"Missing source DPO file: {src_path}")

#     # Skip regeneration if already exists and non-trivial size
#     if os.path.exists(dst_path) and os.path.getsize(dst_path) > 1024:
#         with open(dst_path, "r", encoding="utf-8") as f:
#             data = json.load(f)
#         print(f"[INFO] Found existing {dst_rel}: {len(data)} records (skip).")
#         return

#     with open(src_path, "r", encoding="utf-8") as f:
#         data = json.load(f)

#     out = []
#     for r in data:
#         mid = (r.get("meta", {}) or {}).get("mission_id") or r.get("mission_id")
#         if mid in train_mids:
#             out.append(r)

#     os.makedirs(os.path.dirname(dst_path), exist_ok=True)
#     with open(dst_path, "w", encoding="utf-8") as f:
#         json.dump(out, f, ensure_ascii=False, indent=2)

#     print(f"[INFO] Filtered {src_rel} -> {dst_rel}: {len(data)} -> {len(out)}")

# filter_dpo(
#     "rl_safety_dpo/dataset_rl_safety_dpo_v2_fixed.json",
#     "rl_safety_dpo/dataset_rl_safety_dpo_v2_fixed_train.json",
# )
# filter_dpo(
#     "rl_path_dpo/dataset_rl_path_dpo_v2_fixed.json",
#     "rl_path_dpo/dataset_rl_path_dpo_v2_fixed_train.json",
# )

# with open(info_path, "r", encoding="utf-8") as f:
#     info = json.load(f)

# def ensure_entry(key: str, entry: dict) -> bool:
#     if key in info:
#         return False
#     info[key] = entry
#     return True

# changed = False

# changed |= ensure_entry(
#     "uav_coder_dpo_safety_v2_fixed_train",
#     {
#         "file_name": "rl_safety_dpo/dataset_rl_safety_dpo_v2_fixed_train.json",
#         "ranking": True,
#         "columns": {
#             "prompt": "instruction",
#             "query": "input",
#             "chosen": "chosen",
#             "rejected": "rejected"
#         }
#     }
# )

# changed |= ensure_entry(
#     "uav_coder_dpo_path_v2_fixed_train",
#     {
#         "file_name": "rl_path_dpo/dataset_rl_path_dpo_v2_fixed_train.json",
#         "ranking": True,
#         "columns": {
#             "prompt": "instruction",
#             "query": "input",
#             "chosen": "chosen",
#             "rejected": "rejected"
#         }
#     }
# )

# if changed:
#     with open(info_path, "w", encoding="utf-8") as f:
#         json.dump(info, f, ensure_ascii=False, indent=2)
#     print("[INFO] dataset_info.json updated with train-only DPO entries.")
# else:
#     print("[INFO] dataset_info.json already has train-only DPO entries (no change).")
# PY

# # =========================
# # Generate YAML configs (no manual editing needed)
# # =========================
# mkdir -p "${CONFIG_DIR}"
# mkdir -p "${SAVE_ROOT}/planner" "${SAVE_ROOT}/coder"

# # ---- Planner P1 SFT ----
# cat > "${CONFIG_DIR}/planner_P1_sft.yaml" <<EOF
# model_name_or_path: ${PLANNER_BASE_MODEL}

# stage: sft
# do_train: true
# finetuning_type: lora
# lora_target: all
# lora_rank: ${LORA_RANK}
# lora_alpha: ${LORA_ALPHA}
# lora_dropout: 0.05
# quantization_bit: 4

# dataset: uav_planner_sft_v2_fixed_train
# dataset_dir: ${DATASET_DIR}
# template: qwen
# cutoff_len: ${CUT_LEN}
# overwrite_cache: true
# preprocessing_num_workers: 16

# output_dir: ${SAVE_ROOT}/planner/P1_sft_lora
# logging_steps: 10
# save_steps: 500
# plot_loss: true
# overwrite_output_dir: true

# per_device_train_batch_size: ${BS_SFT}
# gradient_accumulation_steps: ${GAS_SFT}
# learning_rate: 1.0e-4
# num_train_epochs: 3.0
# lr_scheduler_type: cosine
# warmup_ratio: ${WARMUP_RATIO}
# bf16: ${AMP_BF16}
# fp16: ${AMP_FP16}

# val_size: 0.02
# per_device_eval_batch_size: 1
# eval_strategy: steps
# eval_steps: 500
# EOF

# # ---- Coder C1 SFT ----
# cat > "${CONFIG_DIR}/coder_C1_sft.yaml" <<EOF
# model_name_or_path: ${CODER_BASE_MODEL}

# stage: sft
# do_train: true
# finetuning_type: lora
# lora_target: all
# lora_rank: ${LORA_RANK}
# lora_alpha: ${LORA_ALPHA}
# lora_dropout: 0.05
# quantization_bit: 4

# dataset: uav_coder_sft_v2_fixed_train
# dataset_dir: ${DATASET_DIR}
# template: qwen
# cutoff_len: ${CUT_LEN}
# overwrite_cache: true
# preprocessing_num_workers: 16

# output_dir: ${SAVE_ROOT}/coder/C1_sft_lora
# logging_steps: 10
# save_steps: 500
# plot_loss: true
# overwrite_output_dir: true

# per_device_train_batch_size: ${BS_SFT}
# gradient_accumulation_steps: ${GAS_SFT}
# learning_rate: 1.0e-4
# num_train_epochs: 3.0
# lr_scheduler_type: cosine
# warmup_ratio: ${WARMUP_RATIO}
# bf16: ${AMP_BF16}
# fp16: ${AMP_FP16}

# val_size: 0.05
# per_device_eval_batch_size: 1
# eval_strategy: steps
# eval_steps: 200
# EOF

# # ---- Coder C2 Safety DPO (from C1) ----
# cat > "${CONFIG_DIR}/coder_C2_dpo_safety.yaml" <<EOF
# model_name_or_path: ${CODER_BASE_MODEL}
# adapter_name_or_path: ${SAVE_ROOT}/coder/C1_sft_lora

# stage: dpo
# do_train: true
# finetuning_type: lora
# lora_target: all
# lora_rank: ${LORA_RANK}
# lora_alpha: ${LORA_ALPHA}
# lora_dropout: 0.05
# quantization_bit: 4

# pref_beta: 0.1
# pref_loss: sigmoid
# pref_ftx: 0.05

# dataset: uav_coder_dpo_safety_v2_fixed_train
# dataset_dir: ${DATASET_DIR}
# template: qwen
# cutoff_len: ${CUT_LEN}
# overwrite_cache: true
# preprocessing_num_workers: 16

# output_dir: ${SAVE_ROOT}/coder/C2_dpo_safety
# logging_steps: 10
# save_steps: 500
# plot_loss: true
# overwrite_output_dir: true

# per_device_train_batch_size: ${BS_DPO}
# gradient_accumulation_steps: ${GAS_DPO}
# learning_rate: 1.0e-5
# num_train_epochs: 1.0
# lr_scheduler_type: cosine
# warmup_ratio: ${WARMUP_RATIO}
# bf16: ${AMP_BF16}
# fp16: ${AMP_FP16}

# val_size: 0.05
# per_device_eval_batch_size: 1
# eval_strategy: steps
# eval_steps: 200
# EOF

# # ---- Coder C3 Path DPO (from C2) ----
# cat > "${CONFIG_DIR}/coder_C3_dpo_path.yaml" <<EOF
# model_name_or_path: ${CODER_BASE_MODEL}
# adapter_name_or_path: ${SAVE_ROOT}/coder/C2_dpo_safety

# stage: dpo
# do_train: true
# finetuning_type: lora
# lora_target: all
# lora_rank: ${LORA_RANK}
# lora_alpha: ${LORA_ALPHA}
# lora_dropout: 0.05
# quantization_bit: 4

# pref_beta: 0.05
# pref_loss: sigmoid
# pref_ftx: 0.05

# dataset: uav_coder_dpo_path_v2_fixed_train
# dataset_dir: ${DATASET_DIR}
# template: qwen
# cutoff_len: ${CUT_LEN}
# overwrite_cache: true
# preprocessing_num_workers: 16

# output_dir: ${SAVE_ROOT}/coder/C3_dpo_path
# logging_steps: 10
# save_steps: 500
# plot_loss: true
# overwrite_output_dir: true

# per_device_train_batch_size: ${BS_DPO}
# gradient_accumulation_steps: ${GAS_DPO}
# learning_rate: 1.0e-5
# num_train_epochs: 1.0
# lr_scheduler_type: cosine
# warmup_ratio: ${WARMUP_RATIO}
# bf16: ${AMP_BF16}
# fp16: ${AMP_FP16}

# val_size: 0.05
# per_device_eval_batch_size: 1
# eval_strategy: steps
# eval_steps: 200
# EOF

# # =========================
# # Train all stages sequentially
# # =========================
# run_stage () {
#   local TITLE="$1"
#   local CFG="$2"
#   local OUT="$3"

#   echo ""
#   echo "============================================================"
#   echo "${TITLE}"
#   echo "Config : ${CFG}"
#   echo "Output : ${OUT}"
#   echo "============================================================"
#   llamafactory-cli train "${CFG}"
# }

# run_stage "[1/4] Planner SFT (P1)" "${CONFIG_DIR}/planner_P1_sft.yaml" "${SAVE_ROOT}/planner/P1_sft_lora"
# run_stage "[2/4] Coder SFT (C1)"   "${CONFIG_DIR}/coder_C1_sft.yaml"    "${SAVE_ROOT}/coder/C1_sft_lora"
# run_stage "[3/4] Safety DPO (C2)"  "${CONFIG_DIR}/coder_C2_dpo_safety.yaml" "${SAVE_ROOT}/coder/C2_dpo_safety"
# run_stage "[4/4] Path DPO (C3)"    "${CONFIG_DIR}/coder_C3_dpo_path.yaml"  "${SAVE_ROOT}/coder/C3_dpo_path"

# echo ""
# echo "============================================================"
# echo "[DONE] All models are trained."
# echo "Planner P1 : ${SAVE_ROOT}/planner/P1_sft_lora"
# echo "Coder C1   : ${SAVE_ROOT}/coder/C1_sft_lora"
# echo "Coder C2   : ${SAVE_ROOT}/coder/C2_dpo_safety"
# echo "Coder C3   : ${SAVE_ROOT}/coder/C3_dpo_path"
# echo "============================================================"









#!/usr/bin/env bash
set -euo pipefail

# =========================
# 用户配置区 (环境变量可覆盖)
# =========================
DATASET_DIR="${DATASET_DIR:-./data/finetune_raw_v2_fixed}"
SAVE_ROOT="${SAVE_ROOT:-./saves/uav_v2_fixed}"
CONFIG_DIR="${CONFIG_DIR:-./configs/uav_v2_fixed_auto}"

# [修改点 2] Coder 基座模型改为 Qwen2.5-7B-Instruct (非 Coder 版本)
PLANNER_BASE_MODEL="${PLANNER_BASE_MODEL:-Qwen/Qwen2.5-7B-Instruct}"
CODER_BASE_MODEL="${CODER_BASE_MODEL:-Qwen/Qwen2.5-7B-Instruct}"

TARGET_GBS_SFT="${TARGET_GBS_SFT:-64}"
TARGET_GBS_DPO="${TARGET_GBS_DPO:-32}"

# [优化] 为了防止 DPO 爆显存，将默认长度设为 2048 (原 4096/3072)
CUT_LEN="${CUT_LEN:-2048}"
WARMUP_RATIO="${WARMUP_RATIO:-0.05}"

# =========================
# HuggingFace 镜像和缓存设置
# =========================
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"

HF_CACHE_ROOT="${HF_CACHE_ROOT:-./hf_cache}"
mkdir -p "${HF_CACHE_ROOT}/hub" "${HF_CACHE_ROOT}/transformers"

export HF_HOME="${HF_CACHE_ROOT}"
export HF_HUB_CACHE="${HF_CACHE_ROOT}/hub"
export TRANSFORMERS_CACHE="${HF_CACHE_ROOT}/transformers"
export HUGGINGFACE_HUB_CACHE="${HF_CACHE_ROOT}/hub"

# =========================
# 显卡检测
# =========================
read -r NGPUS MIN_MEM_GB BF16_OK <<EOF
$(python - <<'PY'
import torch
if not torch.cuda.is_available():
    print("0 0 0")
    raise SystemExit(0)

n = torch.cuda.device_count()
mems = [int(torch.cuda.get_device_properties(i).total_memory / 1024**3) for i in range(n)]
min_mem = min(mems) if mems else 0
bf16 = 1 if torch.cuda.is_bf16_supported() else 0
print(n, min_mem, bf16)
PY
)
EOF

if [[ "${NGPUS}" -lt 1 ]]; then
  echo "[FATAL] No CUDA GPUs detected. Abort."
  exit 1
fi

if [[ "${NGPUS}" -gt 8 ]]; then
  export NPROC_PER_NODE=8
else
  export NPROC_PER_NODE="${NGPUS}"
fi

export FORCE_TORCHRUN=1

# =========================
# 自动选择 Batch Size 和 LoRA Rank
# =========================
if [[ "${MIN_MEM_GB}" -ge 48 ]]; then
  BS_SFT=4; BS_DPO=2; LORA_RANK=32
elif [[ "${MIN_MEM_GB}" -ge 32 ]]; then
  BS_SFT=2; BS_DPO=1; LORA_RANK=32
elif [[ "${MIN_MEM_GB}" -ge 24 ]]; then
  # 4090 (24G) 配置
  BS_SFT=1; BS_DPO=1; LORA_RANK=16
else
  BS_SFT=1; BS_DPO=1; LORA_RANK=8
  CUT_LEN=1024 # 显存极小时进一步降低
fi

LORA_ALPHA=$((LORA_RANK * 2))

EBS_SFT=$((BS_SFT * NPROC_PER_NODE))
EBS_DPO=$((BS_DPO * NPROC_PER_NODE))
GAS_SFT=$(( (TARGET_GBS_SFT + EBS_SFT - 1) / EBS_SFT ))
GAS_DPO=$(( (TARGET_GBS_DPO + EBS_DPO - 1) / EBS_DPO ))

if [[ "${BF16_OK}" -eq 1 ]]; then
  AMP_BF16="true"; AMP_FP16="false"
else
  AMP_BF16="false"; AMP_FP16="true"
fi

# =========================
# 打印配置摘要
# =========================
echo "============================================================"
echo "UAV Fine-tuning Pipeline (Modified)"
echo "============================================================"
echo "Dataset dir      : ${DATASET_DIR}"
echo "Save root        : ${SAVE_ROOT}"
echo "Coder Base       : ${CODER_BASE_MODEL}"
echo "Visible GPUs     : ${NGPUS} (using ${NPROC_PER_NODE})"
echo "Precision        : bf16=${AMP_BF16}"
echo "Cutoff length    : ${CUT_LEN}"
echo "DPO Filtering    : DISABLED (All data used)"
echo "============================================================"

# =========================
# Step 0: 准备 DPO 数据 (已修改为不过滤)
# =========================
echo ""
echo "============================================================"
echo "[0/4] Preparing DPO datasets (NO FILTERING)"
echo "============================================================"

python - <<'PY'
import os, json, sys

dataset_dir = os.environ.get("DATASET_DIR", "./data/finetune_raw_v2_fixed")
info_path = os.path.join(dataset_dir, "dataset_info.json")

def fatal(msg: str):
    print(f"[FATAL] {msg}")
    sys.exit(1)

if not os.path.exists(info_path):
    fatal(f"dataset_info.json not found: {info_path}")

# [修改点 1] 修改过滤逻辑：直接复制所有数据，不过滤 ID
def filter_dpo(src_rel: str, dst_rel: str):
    src_path = os.path.join(dataset_dir, src_rel)
    dst_path = os.path.join(dataset_dir, dst_rel)

    if not os.path.exists(src_path):
        fatal(f"Missing source DPO file: {src_path}")

    with open(src_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    # 不再进行 ID 匹配，直接使用全部数据
    out = data 

    os.makedirs(os.path.dirname(dst_path), exist_ok=True)
    with open(dst_path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    print(f"[INFO] Copied {src_rel} -> {dst_rel}: {len(data)} records (No filtering).")

filter_dpo(
    "rl_safety_dpo/dataset_rl_safety_dpo_v2_fixed.json",
    "rl_safety_dpo/dataset_rl_safety_dpo_v2_fixed_train.json",
)
filter_dpo(
    "rl_path_dpo/dataset_rl_path_dpo_v2_fixed.json",
    "rl_path_dpo/dataset_rl_path_dpo_v2_fixed_train.json",
)

# Patch dataset_info.json
with open(info_path, "r", encoding="utf-8") as f:
    info = json.load(f)

def ensure_entry(key: str, entry: dict) -> bool:
    if key in info: return False
    info[key] = entry
    return True

changed = False
changed |= ensure_entry(
    "uav_coder_dpo_safety_v2_fixed_train",
    {
        "file_name": "rl_safety_dpo/dataset_rl_safety_dpo_v2_fixed_train.json",
        "ranking": True,
        "columns": {"prompt": "instruction", "query": "input", "chosen": "chosen", "rejected": "rejected"}
    }
)
changed |= ensure_entry(
    "uav_coder_dpo_path_v2_fixed_train",
    {
        "file_name": "rl_path_dpo/dataset_rl_path_dpo_v2_fixed_train.json",
        "ranking": True,
        "columns": {"prompt": "instruction", "query": "input", "chosen": "chosen", "rejected": "rejected"}
    }
)

if changed:
    with open(info_path, "w", encoding="utf-8") as f:
        json.dump(info, f, ensure_ascii=False, indent=2)
    print("[INFO] dataset_info.json updated.")
else:
    print("[INFO] dataset_info.json already updated.")
PY

# =========================
# Generate YAML configs
# =========================
mkdir -p "${CONFIG_DIR}"
mkdir -p "${SAVE_ROOT}/planner" "${SAVE_ROOT}/coder"

# ---- Planner P1 SFT (Config kept for reference) ----
cat > "${CONFIG_DIR}/planner_P1_sft.yaml" <<EOF
model_name_or_path: ${PLANNER_BASE_MODEL}
stage: sft
do_train: true
finetuning_type: lora
lora_target: all
lora_rank: ${LORA_RANK}
lora_alpha: ${LORA_ALPHA}
lora_dropout: 0.05
quantization_bit: 4
dataset: uav_planner_sft_v2_fixed_train
dataset_dir: ${DATASET_DIR}
template: qwen
cutoff_len: ${CUT_LEN}
overwrite_cache: true
preprocessing_num_workers: 16
output_dir: ${SAVE_ROOT}/planner/P1_sft_lora
logging_steps: 10
save_steps: 500
plot_loss: true
overwrite_output_dir: true
per_device_train_batch_size: ${BS_SFT}
gradient_accumulation_steps: ${GAS_SFT}
learning_rate: 1.0e-4
num_train_epochs: 3.0
lr_scheduler_type: cosine
warmup_ratio: ${WARMUP_RATIO}
bf16: ${AMP_BF16}
fp16: ${AMP_FP16}
val_size: 0.02
per_device_eval_batch_size: 1
eval_strategy: steps
eval_steps: 500
EOF

# ---- Coder C1 SFT ----
cat > "${CONFIG_DIR}/coder_C1_sft.yaml" <<EOF
model_name_or_path: ${CODER_BASE_MODEL}
stage: sft
do_train: true
finetuning_type: lora
lora_target: all
lora_rank: ${LORA_RANK}
lora_alpha: ${LORA_ALPHA}
lora_dropout: 0.05
quantization_bit: 4
dataset: uav_coder_sft_v2_fixed_train
dataset_dir: ${DATASET_DIR}
template: qwen
cutoff_len: ${CUT_LEN}
overwrite_cache: true
preprocessing_num_workers: 16
output_dir: ${SAVE_ROOT}/coder/C1_sft_lora
logging_steps: 10
save_steps: 500
plot_loss: true
overwrite_output_dir: true
per_device_train_batch_size: ${BS_SFT}
gradient_accumulation_steps: ${GAS_SFT}
learning_rate: 1.0e-4
num_train_epochs: 3.0
lr_scheduler_type: cosine
warmup_ratio: ${WARMUP_RATIO}
bf16: ${AMP_BF16}
fp16: ${AMP_FP16}
val_size: 0.05
per_device_eval_batch_size: 1
eval_strategy: steps
eval_steps: 200
EOF

# ---- Coder C2 Safety DPO ----
cat > "${CONFIG_DIR}/coder_C2_dpo_safety.yaml" <<EOF
model_name_or_path: ${CODER_BASE_MODEL}
adapter_name_or_path: ${SAVE_ROOT}/coder/C1_sft_lora
stage: dpo
do_train: true
finetuning_type: lora
lora_target: all
lora_rank: ${LORA_RANK}
lora_alpha: ${LORA_ALPHA}
lora_dropout: 0.05
quantization_bit: 4
pref_beta: 0.1
pref_loss: sigmoid
pref_ftx: 0.05
dataset: uav_coder_dpo_safety_v2_fixed_train
dataset_dir: ${DATASET_DIR}
template: qwen
cutoff_len: ${CUT_LEN}
overwrite_cache: true
preprocessing_num_workers: 16
output_dir: ${SAVE_ROOT}/coder/C2_dpo_safety
logging_steps: 10
save_steps: 500
plot_loss: true
overwrite_output_dir: true
per_device_train_batch_size: ${BS_DPO}
gradient_accumulation_steps: ${GAS_DPO}
learning_rate: 1.0e-5
num_train_epochs: 1.0
lr_scheduler_type: cosine
warmup_ratio: ${WARMUP_RATIO}
bf16: ${AMP_BF16}
fp16: ${AMP_FP16}
val_size: 0.05
per_device_eval_batch_size: 1
eval_strategy: steps
eval_steps: 200
EOF

# ---- Coder C3 Path DPO ----
cat > "${CONFIG_DIR}/coder_C3_dpo_path.yaml" <<EOF
model_name_or_path: ${CODER_BASE_MODEL}
adapter_name_or_path: ${SAVE_ROOT}/coder/C2_dpo_safety
stage: dpo
do_train: true
finetuning_type: lora
lora_target: all
lora_rank: ${LORA_RANK}
lora_alpha: ${LORA_ALPHA}
lora_dropout: 0.05
quantization_bit: 4
pref_beta: 0.05
pref_loss: sigmoid
pref_ftx: 0.05
dataset: uav_coder_dpo_path_v2_fixed_train
dataset_dir: ${DATASET_DIR}
template: qwen
cutoff_len: ${CUT_LEN}
overwrite_cache: true
preprocessing_num_workers: 16
output_dir: ${SAVE_ROOT}/coder/C3_dpo_path
logging_steps: 10
save_steps: 500
plot_loss: true
overwrite_output_dir: true
per_device_train_batch_size: ${BS_DPO}
gradient_accumulation_steps: ${GAS_DPO}
learning_rate: 1.0e-5
num_train_epochs: 1.0
lr_scheduler_type: cosine
warmup_ratio: ${WARMUP_RATIO}
bf16: ${AMP_BF16}
fp16: ${AMP_FP16}
val_size: 0.05
per_device_eval_batch_size: 1
eval_strategy: steps
eval_steps: 200
EOF

# =========================
# Train Stages
# =========================
run_stage () {
  local TITLE="$1"
  local CFG="$2"
  local OUT="$3"

  echo ""
  echo "============================================================"
  echo "${TITLE}"
  echo "Config : ${CFG}"
  echo "Output : ${OUT}"
  echo "============================================================"
  llamafactory-cli train "${CFG}"
}

# [修改点 3] 注释掉第一阶段 (P1)，保留 Coder SFT (C1) 及后续 DPO
# run_stage "[1/4] Planner SFT (P1)" "${CONFIG_DIR}/planner_P1_sft.yaml" "${SAVE_ROOT}/planner/P1_sft_lora"

# 重新运行 C1 (因为更换了基座模型)
run_stage "[2/4] Coder SFT (C1)"   "${CONFIG_DIR}/coder_C1_sft.yaml"    "${SAVE_ROOT}/coder/C1_sft_lora"

# 运行 DPO 阶段
run_stage "[3/4] Safety DPO (C2)"  "${CONFIG_DIR}/coder_C2_dpo_safety.yaml" "${SAVE_ROOT}/coder/C2_dpo_safety"
run_stage "[4/4] Path DPO (C3)"    "${CONFIG_DIR}/coder_C3_dpo_path.yaml"   "${SAVE_ROOT}/coder/C3_dpo_path"

echo ""
echo "============================================================"
echo "[DONE] Coder pipelines (C1 -> C2 -> C3) finished."
echo "============================================================"