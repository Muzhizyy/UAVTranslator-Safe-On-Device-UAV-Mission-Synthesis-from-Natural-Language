#!/usr/bin/env bash
set -euo pipefail

source /root/miniconda3/etc/profile.d/conda.sh
CONDA_ENVS_PATH=/root/autodl-tmp/conda_envs conda activate uavmemtune

export HF_HOME=/root/autodl-tmp/zyy/hf_cache
export HUGGINGFACE_HUB_CACHE=/root/autodl-tmp/zyy/hf_cache/transformers
export TRANSFORMERS_CACHE=/root/autodl-tmp/zyy/hf_cache/transformers
export TRANSFORMERS_OFFLINE=1
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export PYTHONPATH=/root/LLaMA-Factory/src
export CUDA_VISIBLE_DEVICES=0,1,2

LOG_ROOT=/root/autodl-tmp/zyy/saves/uav_v2_fixed/train_logs_4096
mkdir -p "$LOG_ROOT"

python /root/autodl-tmp/zyy/run_llamafactory_train.py /root/autodl-tmp/zyy/configs/uav_v2_fixed_auto/coder_C1_sft.yaml > "$LOG_ROOT/c1_sft.log" 2>&1
python /root/autodl-tmp/zyy/run_llamafactory_train.py /root/autodl-tmp/zyy/configs/uav_v2_fixed_auto/coder_C2_dpo_safety.yaml > "$LOG_ROOT/c2_dpo_safety.log" 2>&1
