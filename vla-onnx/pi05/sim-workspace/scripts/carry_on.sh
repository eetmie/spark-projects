#!/usr/bin/env bash
# Finish a training that stopped:  carry_on.sh DATASET EXP DONE TOTAL      e.g. carry_on.sh sim24 sim24 2000 8000
# Goes on from checkpoint EXP/DONE as EXPb; if that stops early, from its newest checkpoint as EXPc, and so on up to EXPh.
# Checkpoints hold no optimizer state, so every part starts with a 200-step warm-up to the rate the first plan
# (warm-up 500, cosine to TOTAL) has at that step, and another seed, so the pictures come in a new order.
# `stop_run.sh EXPb` (the running part) ends it after the next checkpoint; to end it at once, end its tmux session first.
# Env: HELDOUT_DATASET; EXTRA (more train flags); SAVE (steps between checkpoints); SRC (another checkpoint folder to start from, DONE is still its step in the first plan) and
# PARTS (letters not used yet), to take up a run whose parts b, c... exist already.
# Log: ~/pi05-sim/logs/carry-EXP.log; the last line names the final checkpoint.
source ~/pi05-sim/env.sh
SET=$1 EXP=$2 DONE=$3 TOTAL=$4; K=$P/spark-projects/vla-onnx/pi05/checkpoints/${CONFIG:-pi05_excavator_rtc192}
SRC=${SRC:-$K/$EXP/$DONE}; LOG=$P/logs/carry-$EXP.log; EMPTY=0
say() { echo "$(date '+%d.%m. %H:%M') $*" >> "$LOG"; }
for part in ${PARTS:-b c d e f g h}; do
    [[ -d $SRC/params_npy ]] && (cd "$P/spark-projects/vla-onnx/pi05" && third_party/openpi/.venv/bin/python excavator/stream_save.py "$SRC") >> "$LOG" 2>&1
    [[ -d $SRC/params ]] || { say "no weights in $SRC"; exit 1; }
    NEW=$EXP$part LEFT=$((TOTAL - DONE))
    [[ -e $K/$NEW ]] && { say "$NEW exists already, not touching it"; exit 1; }
    LR=$(python3 -c "import math; print('%.3g' % (5e-6 + 4.5e-5 * .5 * (1 + math.cos(math.pi * max($DONE - 500, 0) / ($TOTAL - 500)))))")
    say "$NEW: $LEFT steps from $SRC, rate $LR"
    # One block of GPU memory, reserved at the start. CUDA's async pool (spark_env.py) three times refused a step's 16 GB
    # with 26-59 GB free, after 530 to 3000 steps, and never recovered (24.12.2026).
    XLA_PYTHON_CLIENT_ALLOCATOR=bfc XLA_PYTHON_CLIENT_PREALLOCATE=true XLA_PYTHON_CLIENT_MEM_FRACTION=${FRACTION:-0.60} \
        STEPS=$LEFT "$P/scripts/long_run.sh" "$SET" "$NEW" --weight-loader.params-path "$SRC/params" \
        --lr-schedule.warmup-steps $((LEFT < 400 ? LEFT / 2 : 200)) --lr-schedule.peak-lr "$LR" --save-interval ${SAVE:-1000} --keep-period ${SAVE:-1000} --seed $((42 + DONE)) ${EXTRA:-}
    CODE=$?; LAST=$(ls "$K/$NEW" 2>/dev/null | grep -E '^[0-9]+$' | sort -n | tail -1)
    say "$NEW ended with $CODE, newest checkpoint ${LAST:-none}"
    if [[ -n $LAST ]]; then SRC=$K/$NEW/$LAST DONE=$((DONE + LAST)) EMPTY=0; else EMPTY=$((EMPTY + 1)); fi
    [[ $CODE == 0 ]] && { say "FINISHED: $NEW $LAST (about step $DONE of $TOTAL)"; exit 0; }
    [[ $EMPTY -ge 2 ]] && { say "GAVE UP: two parts in a row without a checkpoint; best so far $SRC"; exit 1; }
    sleep 60
done
say "GAVE UP after the last part; best so far $SRC"; exit 1
