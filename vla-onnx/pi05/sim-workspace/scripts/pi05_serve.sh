#!/bin/bash
# pi05_serve.sh DATASET CONFIG EXP/STEP PORT
source ~/pi05-sim/env.sh; cd ~/pi05-sim/spark-projects/vla-onnx/pi05; export KAIVURI_DATASET=$1
exec third_party/openpi/.venv/bin/python ~/pi05-sim/scripts/pi05_sim_server.py checkpoints/$2/$3 --config $2 --port $4
