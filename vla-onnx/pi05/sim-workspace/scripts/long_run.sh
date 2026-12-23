#!/usr/bin/env bash
# Train on a finalized set:  long_run.sh DATASET EXP [extra train flags]
#   warm start:  --weight-loader.params-path /abs/checkpoints/CONFIG/EXP/STEP/params
#   env: CONFIG (pi05_excavator_rtc192), HELDOUT_DATASET (sim23_val), STEPS (10000)
# Curves: http://localhost:6006 on this machine (dashboard.sh stop ends it).
# Log: ~/pi05-sim/logs/train-EXP.log. Held-out loss per checkpoint: checkpoints/CONFIG/EXP-heldout.jsonl.
# Stop after the next checkpoint:  touch checkpoints/CONFIG/EXP-STOP     Stop now: tmux -L pi05 send-keys -t EXP C-c
set -euo pipefail
source ~/pi05-sim/env.sh; cd "$P/spark-projects/vla-onnx/pi05"; PY=third_party/openpi/.venv/bin/python
export KAIVURI_DATASET=$1 HELDOUT_DATASET=${HELDOUT_DATASET-sim23_val}; EXP=$2; shift 2
CONFIG=${CONFIG:-pi05_excavator_rtc192}; STEPS=${STEPS:-10000}
[[ -f assets/$CONFIG/$KAIVURI_DATASET/norm_stats.json ]] || $PY excavator/run.py norm-stats --config-name "$CONFIG"
"$P/scripts/dashboard.sh" start || true
$PY excavator/memguard.py --floor-gb 8 -- $PY excavator/run.py train "$CONFIG" --exp-name "$EXP" \
    --num-train-steps "$STEPS" --lr-schedule.decay-steps "$STEPS" --save-interval 1000 --keep-period 1000 \
    --log-interval 50 "$@" >> "$P/logs/train-$EXP.log" 2>&1
