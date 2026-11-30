#!/usr/bin/env bash
# services/side_channel_core/scripts/gpu_reset.sh

# ──────────────────────────────
# gpu_reset.sh (make reset, after a run): frees the GPU memory a finished TraceFlow run may have left.
# No sudo: only the user's own TraceFlow trainer processes (python -m core.cli ..., the orchestrator
# scripts) that still hold a GPU context are stopped; every other process, of this user or another,
# is left alone. A driver that does not answer is reported for the machine's administrator.
# Side Channel Core
# ──────────────────────────────

set -euo pipefail

ME="$(id -u)"
TRAINER='(-m core\.cli (orchestrate|test|train)-cmd|orchestrator_auto_mlops\.sh|scripts/orchestrator\.sh)'

echo "[GPU-RESET] Checking visible GPUs..."
GPUS="$(nvidia-smi --query-gpu=index --format=csv,noheader 2>/dev/null || true)"
if [ -z "$GPUS" ]; then
    echo "[GPU-RESET] No GPU answers (nvidia-smi): the driver may be down. That needs the machine's administrator"
    echo "[GPU-RESET]   (nvidia-persistenced, or a reboot); TraceFlow does not do it."
    exit 0
fi
echo "[GPU-RESET] GPUs found. GPU ID/s: $GPUS"

# The GPU processes that are this user's TraceFlow trainers.
OWN=""
for PID in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | awk '{print $1}' | sort -u); do
    [ "$(ps -o uid= -p "$PID" 2>/dev/null | tr -d ' ')" = "$ME" ] || continue
    ps -o args= -p "$PID" 2>/dev/null | grep -Eq "$TRAINER" || continue
    OWN="$OWN $PID"
done

if [ -z "$OWN" ]; then
    echo "[GPU-RESET] No TraceFlow trainer of $(id -un) holds a GPU."
else
    for PID in $OWN; do
        echo "[GPU-RESET] Stopping PID $PID :: $(ps -o args= -p "$PID" 2>/dev/null || echo unknown)"
        kill -TERM "$PID" 2>/dev/null || true
    done
    sleep 2
    for PID in $OWN; do
        if kill -0 "$PID" 2>/dev/null; then
            echo "[GPU-RESET] Forcing PID $PID"
            kill -KILL "$PID" 2>/dev/null || true
        fi
    done
fi

if nvidia-smi >/dev/null 2>&1; then
    echo "[GPU-RESET] GPUs healthy."
else
    echo "[GPU-RESET] nvidia-smi fails after the cleanup: the machine's administrator may need to reboot it."
fi
echo "[GPU-RESET] Done."
