#!/usr/bin/env bash
# Checkpoint -> checked bundle:  export_run.sh DATASET EXP STEP BUNDLE_NAME [export.py flags, e.g. --num-steps 5]
# Result: ~/pi05-sim/bundles/BUNDLE_NAME (copy as it is). DATASET is the set the checkpoint was trained on.
set -euo pipefail
source ~/pi05-sim/env.sh; X=$P/spark-projects/vla-onnx; cd "$X/pi05"; PY=third_party/openpi/.venv/bin/python
export KAIVURI_DATASET=$1; CONFIG=${CONFIG:-pi05_excavator_rtc192}; K=checkpoints/$CONFIG/$2/$3; OUT=$P/bundles/$4; shift 4
"$X/kaivuriprokkis/export.sh" "$K" "$OUT" --config "$CONFIG" ${CONVERTED:+--converted "$CONVERTED"} -- --row-time "$@"
$PY excavator/check_export.py "$OUT" "$K" --config "$CONFIG" --steps | tee "$OUT.check.txt"
(cd "$OUT" && sha256sum --quiet -c MANIFEST.sha256 && echo "MANIFEST OK, $(du -sh . | cut -f1): $OUT")
