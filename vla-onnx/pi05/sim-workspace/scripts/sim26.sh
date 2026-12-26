#!/bin/bash
# The long run on the varied set:  sim26.sh START [extra train flags]     START: checkpoint folder under pi05_excavator_rtc192, e.g.
#   sim26.sh sim24joints/2499 --model.joints-hidden 0.125
# 20000 steps, warm-up 300, rate 5e-5 falling to 5e-6, a checkpoint every 1000 steps. If it stops early, carry_on.sh goes on
# from the newest checkpoint with the same flags. Log carry-sim26.log.
source ~/pi05-sim/env.sh; K=$P/spark-projects/vla-onnx/pi05/checkpoints/pi05_excavator_rtc192; L=$P/logs/carry-sim26.log
START=$K/$1; shift; export WHOLE_CHUNKS=1 STILL_SHARE=0.03 HELDOUT_DATASET=sim26_val EXTRA="$*"
[[ -d $START/params ]] || { echo "no converted weights in $START"; exit 1; }
[[ -e $K/sim26 ]] && { echo "sim26 exists already, not touching it"; exit 1; }
say() { echo "$(date '+%d.%m. %H:%M') $*" >> "$L"; }
say "sim26: 20000 steps from $START, flags: $EXTRA"
XLA_PYTHON_CLIENT_ALLOCATOR=bfc XLA_PYTHON_CLIENT_PREALLOCATE=true XLA_PYTHON_CLIENT_MEM_FRACTION=0.60 STEPS=20000 \
  $P/scripts/long_run.sh sim26 sim26 --weight-loader.params-path $START/params --lr-schedule.warmup-steps 300 \
  --lr-schedule.peak-lr 5e-5 --save-interval 1000 --keep-period 1000 --seed 2612 $EXTRA
CODE=$?; LAST=$(ls $K/sim26 2>/dev/null | grep -E '^[0-9]+$' | sort -n | tail -1); say "sim26 ended with $CODE, newest checkpoint ${LAST:-none}"
[[ $CODE == 0 || -z $LAST ]] && exit $CODE
sleep 60; exec $P/scripts/carry_on.sh sim26 sim26 $LAST 20000
