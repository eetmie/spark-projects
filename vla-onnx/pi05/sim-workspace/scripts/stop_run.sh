#!/usr/bin/env bash
# stop_run.sh EXP        end the training after its next checkpoint (every 1000 steps)
# stop_run.sh EXP now    end it at once; work since the last checkpoint is lost
C=${CONFIG:-pi05_excavator_rtc192}; D=~/pi05-sim/spark-projects/vla-onnx/pi05/checkpoints/$C
[[ -d $D/$1 ]] || { echo "no run $D/$1"; exit 1; }
if [[ ${2:-} == now ]]; then
    p=$(pgrep -f "^third_party/openpi/.venv/bin/python excavator/memguard.py .*--exp-name $1 ") && kill "$p" && echo "stopping $p"
else touch "$D/$1-STOP" && echo "will stop after the next checkpoint"; fi
