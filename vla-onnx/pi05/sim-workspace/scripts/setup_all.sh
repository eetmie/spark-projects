#!/usr/bin/env bash
set -euxo pipefail
source ~/pi05-sim/env.sh; cd $P; mkdir -p datasets
if [ ! -x bin/uv ]; then
  curl -LsSf https://astral.sh/uv/install.sh -o cache/uv-install.sh
  env UV_INSTALL_DIR=$P/bin UV_NO_MODIFY_PATH=1 INSTALLER_NO_MODIFY_PATH=1 sh cache/uv-install.sh
fi
uv --version
export GIT_TERMINAL_PROMPT=0
[ -d spark-projects/.git ] || git clone -b feat/pi05-sim-digging https://github.com/eetmie/spark-projects.git
[ -d jetson-orin-nano-vla/.git ] || git clone https://github.com/eetmie/jetson-orin-nano-vla.git
unset HF_HUB_OFFLINE
cd spark-projects/vla-onnx/pi05 && ./setup.sh
echo SETUP-DONE
