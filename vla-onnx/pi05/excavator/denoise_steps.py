"""How much fewer denoising steps change the actions on held-out frames, next to the model's own error.

    KAIVURI_DATASET=TRAIN HELDOUT_DATASET=VAL python excavator/denoise_steps.py CHECKPOINT_STEP \
        --config pi05_excavator_rtc192 [--steps 10 5] [--frames 128]

Same pictures, prompts and noise for every step count. Numbers are in the robot's command units (-1 to 1). The first
step count is the reference. "played" are the rows the robot executes at 2 Hz with RTC: rows 10-24 of a chunk made
with a 10-row prefix (here the recorded actions).
"""

import argparse
import dataclasses
import os
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import spark_env  # noqa: E402, F401
import config  # noqa: E402

config.register()

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
from openpi.models import model as _model  # noqa: E402
from openpi.shared import nnx_utils  # noqa: E402
from openpi.shared import normalize  # noqa: E402
from openpi.training import config as _config  # noqa: E402
from openpi.training import data_loader as _data_loader  # noqa: E402

BATCH, PREFIX, NAMES = 32, 10, ("slew", "lift", "tilt", "scoop")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint", type=pathlib.Path)
    p.add_argument("--config", default="pi05_excavator_rtc")
    p.add_argument("--steps", type=int, nargs="+", default=[10, 5])
    p.add_argument("--frames", type=int, default=128)
    a = p.parse_args()
    cfg = _config.get_config(a.config)
    stats = normalize.load(a.checkpoint / "assets" / cfg.data.repo_id)
    held = dataclasses.replace(cfg.data, repo_id=os.environ["HELDOUT_DATASET"],
                               assets=_config.AssetsConfig(assets_dir=str(a.checkpoint / "assets"), asset_id=cfg.data.repo_id))
    data = held.create(cfg.assets_dirs, cfg.model)
    dataset = _data_loader.transform_dataset(_data_loader.create_torch_dataset(data, cfg.model.action_horizon, cfg.model), data)
    index = np.random.default_rng(0).choice(len(dataset), a.frames // BATCH * BATCH, replace=False)
    model = cfg.model.load(_model.restore_params(a.checkpoint / "params", dtype=jnp.bfloat16))
    sample = nnx_utils.module_jit(model.sample_actions, static_argnames=("num_steps",))
    q01, q99 = (np.asarray(getattr(stats["actions"], q))[:4] for q in ("q01", "q99"))
    out = {(n, prefix): [] for n in a.steps for prefix in (False, True)}
    truth = []
    for b in range(0, len(index), BATCH):
        items = [dataset[int(i)] for i in index[b : b + BATCH]]
        s = jax.tree.map(lambda *v: np.stack([np.asarray(x) for x in v]), *items)
        actions = jnp.asarray(s["actions"], jnp.float32)
        observation = _model.Observation.from_dict(s)
        noise = jax.random.normal(jax.random.key(b), actions.shape)
        truth.append(np.asarray(actions))
        for (n, prefix), chunks in out.items():
            rtc = {"action_prefix": actions, "delay": jnp.full((BATCH,), PREFIX, jnp.int32)} if prefix else {}
            chunks.append(np.asarray(sample(jax.random.key(0), observation, num_steps=n, noise=noise, **rtc)))
    command = lambda x: (np.concatenate(x)[..., :4] + 1) / 2 * (q99 - q01 + 1e-6) + q01  # noqa: E731
    truth, out = command(truth), {k: command(v) for k, v in out.items()}
    row = lambda x: " ".join(f"{n} {v:.4f}" for n, v in zip(NAMES, x)) + f" | all {np.mean(x):.4f}"  # noqa: E731
    windows = {"all 50 rows": (False, slice(0, 50)), "first 20 rows": (False, slice(0, 20)), "played": (True, slice(PREFIX, 25))}
    print(f"{len(index)} held-out frames, command units (-1 to 1)")
    for name, (prefix, rows) in windows.items():
        full = out[a.steps[0], prefix][:, rows]
        for n in a.steps:
            print(f"{name}: {n} steps, mean error to the recorded commands: {row(np.abs(out[n, prefix][:, rows] - truth[:, rows]).mean((0, 1)))}")
        for n in a.steps[1:]:
            d = np.abs(out[n, prefix][:, rows] - full)
            print(f"{name}: {n} against {a.steps[0]} steps, mean {row(d.mean((0, 1)))}")
            print(f"{name}: {n} against {a.steps[0]} steps, p99  {row(np.quantile(d, 0.99, (0, 1)))}")
            print(f"{name}: {n} against {a.steps[0]} steps, max  {row(d.max((0, 1)))}")


if __name__ == "__main__":
    main()
