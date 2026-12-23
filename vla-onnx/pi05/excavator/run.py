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

import functools
import json
import os
import pathlib
import runpy
import sys
import traceback

HERE = pathlib.Path(__file__).resolve().parent
OPENPI = HERE.parent / "third_party" / "openpi"
SCRIPTS = {"train": OPENPI / "scripts/train.py", "norm-stats": HERE / "norm_stats.py", "bench": HERE / "bench.py",
           "heldout": HERE / "heldout.py"}

sys.path.insert(0, str(HERE))
import spark_env  # noqa: E402, F401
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
    # Params + norm stats only (~13 GB host copy instead of ~40 GB with AdamW state). Enough for
    # export and inference; --resume then has no optimizer state, so it is not supported.
    def _save_params_only(checkpoint_manager, state, data_loader, step):
        def save_assets(directory):
            data_config = data_loader.data_config()
            if data_config.norm_stats is not None and data_config.asset_id is not None:
                _checkpoints._normalize.save(directory / data_config.asset_id, data_config.norm_stats)

        with _checkpoints.at.disable_typechecking():
            _, params = _checkpoints._split_params(state)
        checkpoint_manager.save(step, {"assets": save_assets, "params": {"params": params}})

    _checkpoints.save_state = _save_params_only

_cli, _save_state, _train = _config.cli, _checkpoints.save_state, {}


def _remember_config():
    _train["config"] = _cli()
    return _train["config"]


def _save_then_check(checkpoint_manager, state, data_loader, step):
    """Next to checkpoints/CONFIG/EXP: EXP-heldout.jsonl gets the held-out loss of the saved weights (with
    HELDOUT_DATASET set), and `touch EXP-STOP` ends the training after the next finished checkpoint."""
    _save_state(checkpoint_manager, state, data_loader, step)
    checkpoint_manager.wait_until_finished()  # its host copy and the evaluation do not fit side by side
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


_config.cli, _checkpoints.save_state = _remember_config, _save_then_check

import config  # noqa: E402

config.register()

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
