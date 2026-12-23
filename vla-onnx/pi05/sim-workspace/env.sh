# Source this before anything here. Keeps every tool and cache inside ~/pi05-sim.
export P=$HOME/pi05-sim
export PATH=$P/bin:$PATH
export UV_CACHE_DIR=$P/cache/uv UV_PYTHON_INSTALL_DIR=$P/cache/uv-python UV_NO_MODIFY_PATH=1
export OPENPI_DATA_HOME=$P/cache/openpi
export HF_HOME=$P/cache/hf HF_LEROBOT_HOME=$P/datasets HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
export HF_DATASETS_CACHE=$P/cache/hf/datasets
export JAX_COMPILATION_CACHE_DIR=$P/cache/jax
export WANDB_MODE=disabled
export PYTHONPYCACHEPREFIX=$P/cache/pycache
export PYTHONUNBUFFERED=1  # log lines reach the file at once, for the dashboard
