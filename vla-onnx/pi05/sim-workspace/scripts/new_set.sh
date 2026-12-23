#!/usr/bin/env bash
# Arrived episodes -> training set and held-out set:  new_set.sh RECORDING SHORT [EPISODES]
#   new_set.sh sand-mpm-2026-12-24 sim24      gives datasets/sim24 and datasets/sim24_val, with norm stats
# EPISODES: only the first so many (they arrive shuffled), when the transfer is not finished.
set -euo pipefail
source ~/pi05-sim/env.sh; X=$P/spark-projects/vla-onnx; V=$X/pi05/third_party/openpi/.venv/bin/python; I=$P/incoming/$1
f() { PYTHONPATH=$X/common "$V" -m vla_common.dataset.from_sim finalize "$@"; }
f "$I/val" --dst "$P/datasets/$2_val"
f "$I/train" --dst "$P/datasets/$2" ${3:+--episodes "$3"}
cd "$X/pi05"; KAIVURI_DATASET=$2 "$V" excavator/run.py norm-stats --config-name "${CONFIG:-pi05_excavator_rtc192}" 2>/dev/null
