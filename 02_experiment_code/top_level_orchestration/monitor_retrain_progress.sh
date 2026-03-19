#!/usr/bin/env bash
set -euo pipefail

LOG_FILE=/root/autodl-tmp/zyy/retrain_progress_hourly.log

while true; do
  echo "==== $(date '+%F %T') ====" >> "$LOG_FILE"
  for name in P1 C1 C2 C3; do
    case "$name" in
      P1) path="/root/autodl-tmp/zyy/saves/uav_v2_fixed/planner/P1_sft_lora/trainer_log.jsonl";;
      C1) path="/root/autodl-tmp/zyy/saves/uav_v2_fixed/coder/C1_sft_lora/trainer_log.jsonl";;
      C2) path="/root/autodl-tmp/zyy/saves/uav_v2_fixed/coder/C2_dpo_safety/trainer_log.jsonl";;
      C3) path="/root/autodl-tmp/zyy/saves/uav_v2_fixed/coder/C3_dpo_path/trainer_log.jsonl";;
    esac
    if [ -s "$path" ]; then
      last=$(tail -n 1 "$path")
      echo "$name: $last" >> "$LOG_FILE"
    else
      echo "$name: no log yet" >> "$LOG_FILE"
    fi
  done

  if ls /root/autodl-tmp/zyy/UAV-MemTune/output_eval_after_retrain_4096/run_* >/dev/null 2>&1; then
    run_dir=$(ls -dt /root/autodl-tmp/zyy/UAV-MemTune/output_eval_after_retrain_4096/run_* | head -n 1)
    idx="$run_dir/index.json"
    if [ -f "$idx" ]; then
      echo "EVAL: index ready at $idx" >> "$LOG_FILE"
    else
      echo "EVAL: running, latest run_dir=$run_dir" >> "$LOG_FILE"
    fi
  else
    echo "EVAL: not started" >> "$LOG_FILE"
  fi

  echo "" >> "$LOG_FILE"
  sleep 3600
 done
