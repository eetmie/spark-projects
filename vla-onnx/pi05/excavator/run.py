"""Run an OpenPI script with the excavator configs registered and DGX Spark settings applied.

    python excavator/run.py train pi05_excavator --exp-name smoke [tyro overrides...]
    python excavator/run.py norm-stats --config-name pi05_excavator    # norm_stats.py, no video decoding
    python excavator/run.py bench pi05_excavator_rtc --exp-name x      # bench.py, seconds per step and memory
    python excavator/run.py heldout pi05_excavator_rtc --exp-name x    # heldout.py, loss on held-out episodes

JAX settings are in spark_env.py. Checkpoint saving on the Spark's 121 GB unified memory:
- Orbax otherwise writes the whole checkpoint as one in-memory OCDBT transaction, a second full
  copy until commit; a byte limit streams it (OPENPI_SAVE_CONCURRENT_GB, default 5, >= the largest
  array, 4.8 GB fp32).
- A full save's host copy adds ~40 GB (~53 GB with EMA), so checkpoints keep params (the EMA copy
  when EMA is on) + norm stats only unless OPENPI_SAVE_OPT_STATE=1.
"""

import ctypes
import functools
import json
import os
import pathlib
import runpy
import sys
import time
import traceback

HERE = pathlib.Path(__file__).resolve().parent
OPENPI = HERE.parent / "third_party" / "openpi"
SCRIPTS = {"train": OPENPI / "scripts/train.py", "norm-stats": HERE / "norm_stats.py", "bench": HERE / "bench.py",
           "heldout": HERE / "heldout.py"}

if sys.argv[1:2] == ["train"] and sys.argv[2:3] in (["pi05_excavator_rtc192"], ["pi05_excavator_map192"]):
    # One block of GPU memory, reserved at the start: ran 11 h without a refusal (spark_env.py). Its step needs less
    # scratch memory than the other configs, which do not fit EMA into BFC.
    os.environ.setdefault("XLA_PYTHON_CLIENT_ALLOCATOR", "bfc")
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "true")
    os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.60")

sys.path.insert(0, str(HERE))
import spark_env  # noqa: E402, F401
import stream_save  # noqa: E402
import jax  # noqa: E402
import numpy as np  # noqa: E402
import orbax.checkpoint as ocp  # noqa: E402

# train.py puts XLA's compile cache in ~/.cache/jax whatever the environment says; let JAX_COMPILATION_CACHE_DIR win.
if os.environ.get("JAX_COMPILATION_CACHE_DIR"):
    _update = jax.config.update
    jax.config.update = lambda name, value: _update(
        name, os.environ["JAX_COMPILATION_CACHE_DIR"] if name == "jax_compilation_cache_dir" else value)

ocp.PyTreeCheckpointHandler = functools.partial(
    ocp.PyTreeCheckpointHandler, save_concurrent_gb=int(os.environ.get("OPENPI_SAVE_CONCURRENT_GB", "5"))
)

from openpi.training import checkpoints as _checkpoints  # noqa: E402
from openpi.training import config as _config  # noqa: E402

if os.environ.get("OPENPI_SAVE_OPT_STATE", "0") != "1":
    # Params + norm stats only, in pieces (stream_save.py; its command makes the usual params/ of them). Enough
    # for export and inference; --resume then has no optimizer state, so it is not supported.
    def _save_params_only(checkpoint_manager, state, data_loader, step):
        def save_assets(directory):
            data_config = data_loader.data_config()
            if data_config.norm_stats is not None and data_config.asset_id is not None:
                _checkpoints._normalize.save(directory / data_config.asset_id, data_config.norm_stats)

        with _checkpoints.at.disable_typechecking():
            _, params = _checkpoints._split_params(state)
        stream_save.save(params, pathlib.Path(checkpoint_manager.directory) / str(step), save_assets)

    _checkpoints.save_state = _save_params_only

_cli, _save_state, _train = _config.cli, _checkpoints.save_state, {}


def _remember_config():
    _train["config"] = _cli()
    return _train["config"]


def _save_then_check(checkpoint_manager, state, data_loader, step):
    """Next to checkpoints/CONFIG/EXP: EXP-heldout.jsonl gets the held-out loss of the saved weights (with
    HELDOUT_DATASET set), and `touch EXP-STOP` ends the training after the next finished checkpoint."""
    _hold_gpu_memory(False)  # the host copy needs the step's scratch memory
    _save_state(checkpoint_manager, state, data_loader, step)
    checkpoint_manager.wait_until_finished()  # its host copy and the evaluation do not fit side by side
    _drop_file_cache()  # the 13 GB just written
    here = pathlib.Path(checkpoint_manager.directory)
    if os.environ.get("HELDOUT_DATASET"):
        try:
            import heldout

            held = _train.setdefault("heldout", None) or heldout.HeldOut(_train["config"])
            _train["heldout"] = held
            loss = held.loss(state.params if state.ema_params is None else state.ema_params, state.model_def)
            np.savez(here.with_name(f"{here.name}-heldout-{step}.npz"), steps=[step], loss=loss[None], episode=held.episode)
            with here.with_name(here.name + "-heldout.jsonl").open("a") as f:
                f.write(json.dumps({"step": int(step), "heldout_loss": round(float(loss.mean()), 6)}) + "\n")
            print(f"\nHELDOUT step {step}: {loss.mean():.5f}", flush=True)
        except Exception:  # a long run must not die because of its own measurement
            traceback.print_exc()
    if (stop := here.with_name(here.name + "-STOP")).exists():
        stop.unlink()
        print(f"\n{stop.name} found: stopping after checkpoint {step}", flush=True)
        sys.exit(0)
    _hold_gpu_memory(True)


def _hold_gpu_memory(hold):
    """Keep what a training step frees in CUDA's pool for the next step (hold), or give it back to Linux at once, as
    spark_env.py's settings do. Asking Linux for a step's 16 GB every 7 s got refused for good after 2400-3000 steps,
    once with 60 GB free (2026-12-24)."""
    if os.environ["XLA_PYTHON_CLIENT_ALLOCATOR"] != "cuda_async":
        return
    cuda, pool = ctypes.CDLL("libcuda.so.1"), ctypes.c_void_p()
    threshold, reserved, used = ctypes.c_uint64(100 * 10**9 if hold else 0), ctypes.c_uint64(), ctypes.c_uint64()
    codes = [cuda.cuDeviceGetDefaultMemPool(ctypes.byref(pool), 0),
             cuda.cuMemPoolSetAttribute(pool, 4, ctypes.byref(threshold)),  # CU_MEMPOOL_ATTR_RELEASE_THRESHOLD
             cuda.cuMemPoolTrimTo(pool, ctypes.c_size_t(0)),  # frees only what nothing uses
             cuda.cuMemPoolGetAttribute(pool, 5, ctypes.byref(reserved)),  # ..._RESERVED_MEM_CURRENT
             cuda.cuMemPoolGetAttribute(pool, 7, ctypes.byref(used))]  # ..._USED_MEM_CURRENT
    print(f"\nPOOL {'held' if hold else 'released'}: {reserved.value / 1e9:.1f} GB reserved, {used.value / 1e9:.1f} "
          f"GB used{'' if not any(codes) else f', CUDA errors {codes}'}", flush=True)


_config.cli, _checkpoints.save_state = _remember_config, _save_then_check

_jit = jax.jit


def _retrying_jit(fun, *args, **kwargs):
    """jax.jit, but the training step is repeated when its scratch memory cannot be had. Linux's file cache and the
    GPU share the Spark's memory, and now and then the driver refuses 16 GB although the cache could give them. The
    refused step has not run and its donated state is untouched, so repeating it changes nothing."""
    compiled = _jit(fun, *args, **kwargs)
    if getattr(getattr(fun, "func", None), "__name__", "") != "train_step":
        return compiled

    held = []

    def step(*inputs):
        if not held:
            held.append(_hold_gpu_memory(True))
        for pause in (5, 15, 30, 60, 120, None):
            try:
                return compiled(*inputs)
            except Exception as e:
                if "RESOURCE_EXHAUSTED" not in str(e) or pause is None:
                    raise
                print(f"\nRETRY: no memory for the step, freeing the file cache, again in {pause} s", flush=True)
            _drop_file_cache()
            time.sleep(pause)

    return step


def _drop_file_cache():
    """Give back the memory Linux holds for our own files on disk; it reads them again when needed."""
    here = pathlib.Path.home() / "pi05-sim"
    for folder in (os.environ["HF_LEROBOT_HOME"], HERE.parent / "checkpoints", here / "cache", here / "incoming"):
        for path in pathlib.Path(folder).rglob("*"):
            if path.is_file() and path.stat().st_size > 1e6:
                fd = os.open(path, os.O_RDONLY)
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
                os.close(fd)


jax.jit = _retrying_jit

import config  # noqa: E402

config.register()
if os.environ.get("WHOLE_CHUNKS", "1") != "0":  # no samples from beyond the end of an episode
    import whole_chunks

    whole_chunks.install()

if len(sys.argv) < 2 or sys.argv[1] not in SCRIPTS:
    sys.exit(f"usage: run.py {{{','.join(SCRIPTS)}}} [args...]")
script = SCRIPTS[sys.argv[1]]
if sys.argv[1] == "train":  # a prompt that is cut short would lose its end without an error
    tasks = pathlib.Path(os.environ["HF_LEROBOT_HOME"], config.DATASET, "meta/tasks.jsonl")
    if tasks.exists() and len(sys.argv) > 2 and sys.argv[2] in {c.name for c in config.CONFIGS}:
        texts = [json.loads(line)["task"] for line in tasks.read_text().splitlines()]
        config.check_prompt_length(config._config.get_config(sys.argv[2]), texts)
sys.argv = [str(script), *sys.argv[2:]]
runpy.run_path(str(script), run_name="__main__")
