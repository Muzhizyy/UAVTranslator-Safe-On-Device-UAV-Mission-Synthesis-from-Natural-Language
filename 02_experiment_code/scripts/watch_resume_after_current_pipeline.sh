#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="/root/autodl-tmp/zyy/UAV-MemTune"
PY_BIN="/root/autodl-tmp/conda_envs/uavmemtune/bin/python"
LOG_DIR="$PROJECT_ROOT/output_eval_paper_auto_20260208/logs"
mkdir -p "$LOG_DIR"

STAMP="$(date +%Y%m%d_%H%M%S)"
WATCH_LOG="$LOG_DIR/watch_resume_after_current_${STAMP}.log"
POST_PID_FILE="$LOG_DIR/run_paper_full_auto_postfix.pid"

watch_pid="${1:-}"
if [[ -z "$watch_pid" ]]; then
  watch_pid="$(pgrep -f "scripts/run_paper_full_auto.py" | head -n1 || true)"
fi

{
  echo "[$(date '+%F %T')] watcher started"
  if [[ -n "$watch_pid" ]]; then
    echo "[$(date '+%F %T')] waiting for current pipeline pid=$watch_pid"
    while kill -0 "$watch_pid" 2>/dev/null; do
      sleep 30
    done
    echo "[$(date '+%F %T')] detected pid=$watch_pid exited"
  else
    echo "[$(date '+%F %T')] no running pipeline pid found, start immediately"
  fi

  if pgrep -f "scripts/run_paper_full_auto.py" >/dev/null 2>&1; then
    echo "[$(date '+%F %T')] another pipeline is already running, skip relaunch"
    exit 0
  fi

  POST_LOG="$LOG_DIR/run_paper_full_auto_postfix_$(date +%Y%m%d_%H%M%S).log"
  echo "[$(date '+%F %T')] launching updated pipeline: $PY_BIN scripts/run_paper_full_auto.py --skip_current_wait"
  (
    cd "$PROJECT_ROOT"
    nohup "$PY_BIN" scripts/run_paper_full_auto.py --skip_current_wait > "$POST_LOG" 2>&1 &
    new_pid=$!
    echo "$new_pid" > "$POST_PID_FILE"
    echo "[$(date '+%F %T')] launched updated pipeline pid=$new_pid"
    echo "[$(date '+%F %T')] postfix log: $POST_LOG"
  )
} >> "$WATCH_LOG" 2>&1
