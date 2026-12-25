#!/bin/bash
# finish.sh DATASET EXP STEP NAME: after training, checkpoint -> 5-step model -> robot. Refuses to run beside a training.
set -euo pipefail
source ~/pi05-sim/env.sh; cd ~/pi05-sim/spark-projects/vla-onnx/pi05
K=checkpoints/pi05_excavator_rtc192/$2/$3
if pgrep -f "excavator/run.py" >/dev/null; then echo "a training is still running"; exit 3; fi
[ -d "$K/params" ] || { echo "== convert $(date +%T)"; third_party/openpi/.venv/bin/python excavator/stream_save.py "$K"; }
echo "== export $(date +%T)"; ~/pi05-sim/scripts/export_run.sh "$1" "$2" "$3" "$4" --num-steps 5
echo "== send $(date +%T)"; ~/pi05-sim/scripts/send_model.sh "$4"
echo "== FINISHED $4 $(date +%T)"
