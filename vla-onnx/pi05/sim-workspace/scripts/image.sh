set -e; source ~/pi05-sim/env.sh; cd $P/spark-projects/vla-onnx/kaivuriprokkis
docker build -t pi05-sim-export container > $P/logs/docker-build.log 2>&1 && echo BUILD-DONE >> $P/logs/docker-build.log
