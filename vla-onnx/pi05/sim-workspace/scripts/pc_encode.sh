#!/usr/bin/env bash
# Shrink a simulator recording to 224x168 H.264 and send it to spark2, episode by episode:
#   pc_encode.sh NAME [JOBS]     e.g. pc_encode.sh sand-mpm-2026-12-24 2
# Reads /data/datasets/NAME/lerobot and logs/frames/NAME. Run it again unchanged to continue after an interruption.
set -euo pipefail
NAME=$1 JOBS=${2:-2}
DATA=${DATA:-/data/datasets/$NAME/lerobot}
FRAMES=${FRAMES:-$HOME/IsaacLab/scripts/sim-scratchpad-next/logs/frames/$NAME}
HERE=$(cd "$(dirname "$0")" && pwd)
[[ -f $DATA/meta/info.json && -f $FRAMES/frames.json ]] || { echo "missing $DATA/meta/info.json or $FRAMES/frames.json" >&2; exit 1; }
ssh spark2 "mkdir -p pi05-sim/incoming/$NAME/train pi05-sim/incoming/$NAME/val"
mkdir -p "$HERE/work-$NAME"
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 PYTHONPATH=$HERE/vla nice -n 19 $HOME/IsaacLab/.venv/bin/python \
    -m vla_common.dataset.from_sim encode --dataset "$DATA" --frames "$FRAMES" --work "$HERE/work-$NAME" \
    --push "spark2:pi05-sim/incoming/$NAME" --sent "$HERE/sent-$NAME.json" --jobs "$JOBS"
