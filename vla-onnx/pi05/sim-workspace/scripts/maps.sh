#!/bin/bash
# Cabin camera + front height map in the arm camera's place: 4000 steps from sim24ends/999 (pi05-sim24-s9000). Log carry-maps.log.
source ~/pi05-sim/env.sh; K=$P/spark-projects/vla-onnx/pi05/checkpoints; L=$P/logs/carry-maps.log
echo "$(date '+%d.%m. %H:%M') sim24map: 4000 steps from sim24ends/999" >> $L
XLA_PYTHON_CLIENT_ALLOCATOR=bfc XLA_PYTHON_CLIENT_PREALLOCATE=true XLA_PYTHON_CLIENT_MEM_FRACTION=0.60 CONFIG=pi05_excavator_map192 \
  WHOLE_CHUNKS=1 STILL_SHARE=0.03 HELDOUT_DATASET=sim24map_val STEPS=4000 $P/scripts/long_run.sh sim24map sim24map \
  --weight-loader.params-path $K/pi05_excavator_rtc192/sim24ends/999/params --lr-schedule.warmup-steps 300 --lr-schedule.peak-lr 5e-5 \
  --save-interval 500 --keep-period 500 --seed 4242
echo "$(date '+%d.%m. %H:%M') sim24map ended with $?" >> $L
