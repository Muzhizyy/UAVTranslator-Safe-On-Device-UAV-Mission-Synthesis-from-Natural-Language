#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="/root/autodl-tmp/zyy/UAV-MemTune"
OUT_ROOT="${PROJECT_ROOT}/output_eval_c2_v5_rerun_full_20260223_v2"
LOG_DIR="${OUT_ROOT}/logs"
MAIN_LOG="${LOG_DIR}/stage2_then_summary.log"
STAGE1_LOG="${LOG_DIR}/stage1_chain.log"
mkdir -p "${LOG_DIR}"

log() {
  echo "[$(date '+%F %T')] $*" | tee -a "${MAIN_LOG}"
}

log "watch-start: waiting stage1 to finish"
while true; do
  if [[ -f "${STAGE1_LOG}" ]] && grep -q "stage1-finished" "${STAGE1_LOG}"; then
    break
  fi
  sleep 60
done
log "detected stage1 finished; start stage2 params"

bash "${PROJECT_ROOT}/scripts/chain_c2_v5_rerun_stage2_params_20260223.sh" >> "${MAIN_LOG}" 2>&1
log "stage2 params finished; start summary update"

python "${PROJECT_ROOT}/scripts/summarize_c2_v5_rerun_and_update_total_20260223.py" >> "${MAIN_LOG}" 2>&1
log "summary update finished"
