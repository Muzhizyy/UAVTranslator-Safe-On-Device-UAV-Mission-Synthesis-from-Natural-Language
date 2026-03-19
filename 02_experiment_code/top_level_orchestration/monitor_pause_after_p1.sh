#!/usr/bin/env bash
set -euo pipefail

LOG=/root/autodl-tmp/zyy/retrain_pause_after_p1.log
BUNDLE_DIR=/root/autodl-tmp/zyy/checkpoint_bundles
P1_DIR=/root/autodl-tmp/zyy/saves/uav_v2_fixed/planner/P1_sft_lora
P1_LOG=/root/autodl-tmp/zyy/saves/uav_v2_fixed/train_logs_4096/p1_sft.log
CFG=/root/autodl-tmp/zyy/configs/uav_v2_fixed_auto/planner_P1_sft.yaml
RUN_SCRIPT=/root/autodl-tmp/zyy/run_retrain_and_eval_4096.sh

mkdir -p "$BUNDLE_DIR"

echo "[$(date '+%F %T')] monitor started" >> "$LOG"

# wait for P1 processes to finish
while pgrep -f "planner_P1_sft.yaml" >/dev/null 2>&1; do
  sleep 300
  if [ -f "$P1_LOG" ]; then
    tail -n 1 "$P1_LOG" >> "$LOG" || true
  fi
  echo "[$(date '+%F %T')] P1 still running" >> "$LOG"
  echo "" >> "$LOG"
  
  # keep looping until P1 ends
  done

echo "[$(date '+%F %T')] P1 finished (no planner process detected)" >> "$LOG"

# stop sequential script before C1
if pgrep -f "run_retrain_and_eval_4096.sh" >/dev/null 2>&1; then
  pkill -f "run_retrain_and_eval_4096.sh" || true
  echo "[$(date '+%F %T')] stopped run_retrain_and_eval_4096.sh" >> "$LOG"
fi

# if C1/C2/C3 already started, stop them
for pattern in "coder_C1_sft.yaml" "coder_C2_dpo_safety.yaml" "coder_C3_dpo_path.yaml"; do
  if pgrep -f "$pattern" >/dev/null 2>&1; then
    pkill -f "$pattern" || true
    echo "[$(date '+%F %T')] stopped $pattern" >> "$LOG"
  fi
 done

# pack checkpoint
TS=$(date '+%Y%m%d_%H%M%S')
BUNDLE="$BUNDLE_DIR/P1_sft_lora_4096_$TS.tar.gz"
if [ -d "$P1_DIR" ]; then
  tar -czf "$BUNDLE" -C "$(dirname "$P1_DIR")" "$(basename "$P1_DIR")" "$CFG" "$P1_LOG" 2>>"$LOG" || tar -czf "$BUNDLE" -C "$(dirname "$P1_DIR")" "$(basename "$P1_DIR")" 2>>"$LOG"
  echo "[$(date '+%F %T')] bundled to $BUNDLE" >> "$LOG"
else
  echo "[$(date '+%F %T')] P1 dir not found: $P1_DIR" >> "$LOG"
fi

echo "[$(date '+%F %T')] monitor done" >> "$LOG"
