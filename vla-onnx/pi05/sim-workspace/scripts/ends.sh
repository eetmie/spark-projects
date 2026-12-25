#!/bin/bash
# sim24 without the filled-in ends (excavator/whole_chunks.py): 1000 more steps from sim24c/5499. Log carry-ends.log.
source ~/pi05-sim/env.sh; K=$P/spark-projects/vla-onnx/pi05/checkpoints/pi05_excavator_rtc192; L=$P/logs/carry-ends.log
echo "$(date '+%d.%m. %H:%M') sim24ends: 1000 steps from sim24c/5499" >> $L
XLA_PYTHON_CLIENT_ALLOCATOR=bfc XLA_PYTHON_CLIENT_PREALLOCATE=true XLA_PYTHON_CLIENT_MEM_FRACTION=0.60 \
  WHOLE_CHUNKS=1 STILL_SHARE=0.03 HELDOUT_DATASET=sim24_val STEPS=1000 $P/scripts/long_run.sh sim24 sim24ends \
  --weight-loader.params-path $K/sim24c/5499/params --lr-schedule.warmup-steps 100 --lr-schedule.peak-lr 2e-5 \
  --save-interval 500 --keep-period 500 --seed 777
echo "$(date '+%d.%m. %H:%M') sim24ends ended with $?" >> $L
