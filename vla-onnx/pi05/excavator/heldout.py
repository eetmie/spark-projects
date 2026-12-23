"""Loss on held-out episodes, after an optional short training run: compares settings on equal terms.

    KAIVURI_DATASET=TRAIN HELDOUT_DATASET=VAL HELDOUT_OUT=run.npz \
        python excavator/run.py heldout pi05_excavator_rtc --exp-name x --num-train-steps 120 --batch-size 16 [overrides]
    ... --num-train-steps 0 --weight-loader.params-path CHECKPOINT/params     # a finished checkpoint
    python excavator/heldout.py A.npz B.npz                                   # paired comparison of two runs

`run.py train` with HELDOUT_DATASET set also logs this loss for every checkpoint it saves.

Every run sees the same training batches, held-out frames, noise, flow times and RTC delays (all seeded), without
picture changes in the evaluation. Saves the loss of every held-out sample; the comparison reports the mean
difference with its standard error over samples and over whole episodes. The episode figure is the honest one:
frames of one take are alike.
"""

import dataclasses
import functools
import json
import os
import pathlib
import runpy
import sys
import time

import numpy as np

BATCHES, BATCH = 32, 32


def compare(a: str, b: str) -> None:
    x, y = np.load(a), np.load(b)
    assert np.array_equal(x["episode"], y["episode"]), "different held-out samples"
    for step in sorted(set(x["steps"]) & set(y["steps"])):
        p, q = x["loss"][list(x["steps"]).index(step)], y["loss"][list(y["steps"]).index(step)]
        d = q - p
        by_episode = np.array([d[x["episode"] == e].mean() for e in np.unique(x["episode"])])
        print(f"step {step}: {p.mean():.5f} vs {q.mean():.5f}, difference {d.mean():+.5f} ({100 * d.mean() / p.mean():+.1f} %), "
              f"standard error {d.std(ddof=1) / len(d) ** 0.5:.5f} over {len(d)} samples, "
              f"{by_episode.std(ddof=1) / len(by_episode) ** 0.5:.5f} over {len(by_episode)} episodes")


class HeldOut:
    """The seeded held-out batches of $HELDOUT_DATASET, with the training set's normalization."""

    def __init__(self, config):
        import jax
        import jax.numpy as jnp
        from flax import nnx
        from openpi.models import model as _model
        from openpi.training import config as _config
        from openpi.training import data_loader as _data_loader

        held = dataclasses.replace(config.data, repo_id=os.environ["HELDOUT_DATASET"],
                                   assets=_config.AssetsConfig(asset_id=config.data.repo_id))
        data = held.create(config.assets_dirs, config.model)
        dataset = _data_loader.create_torch_dataset(data, config.model.action_horizon, config.model)
        dataset = _data_loader.transform_dataset(dataset, data)
        index = np.random.default_rng(0).choice(len(dataset), BATCHES * BATCH, replace=False)
        episodes = pathlib.Path(os.environ["HF_LEROBOT_HOME"], held.repo_id, "meta/episodes.jsonl").read_text()
        ends = np.cumsum([json.loads(line)["length"] for line in episodes.splitlines()])
        self.episode = np.searchsorted(ends, index, side="right")
        self.batches = []  # uint8 pictures; from_dict makes them floats
        for i in range(BATCHES):
            items = [dataset[int(j)] for j in index[i * BATCH : (i + 1) * BATCH]]
            self.batches.append(jax.tree.map(lambda *v: np.stack([np.asarray(x) for x in v]), *items))

        @jax.jit
        def evaluate(params, model_def, rng, observation, actions):
            loss = nnx.merge(model_def, params).compute_loss(rng, observation, actions, train=False)
            kept = loss > 0  # rows of the RTC prefix carry no loss; undo their share in the scaling
            return jnp.sum(loss, 1) / jnp.maximum(jnp.sum(kept, 1), 1) * (jnp.sum(kept) / kept.size)

        def loss(params, model_def) -> np.ndarray:
            """[samples] loss, the same frames, noise, flow times and delays every time."""
            return np.concatenate([
                np.asarray(evaluate(params, model_def, jax.random.key(1000 + k),
                                    _model.Observation.from_dict({**b, "image": dict(b["image"])}),
                                    jnp.asarray(b["actions"], jnp.float32)))
                for k, b in enumerate(self.batches)])

        self.loss = loss


def main() -> None:
    import jax
    from openpi.training import config as _config
    from openpi.training import data_loader as _data_loader
    from openpi.training import sharding

    config = _config.cli()
    root = pathlib.Path(__file__).resolve().parent.parent
    train = runpy.run_path(str(root / "third_party/openpi/scripts/train.py"), run_name="openpi_train")
    mesh = sharding.make_mesh(1)
    data = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(sharding.DATA_AXIS))
    same = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())
    held = HeldOut(config)

    train_rng, init_rng = jax.random.split(jax.random.key(config.seed))
    state, state_sharding = train["init_train_state"](config, init_rng, mesh, resume=False)
    step = jax.jit(functools.partial(train["train_step"], config), in_shardings=(same, state_sharding, data),
                   out_shardings=(state_sharding, same), donate_argnums=(1,))
    loader = iter(_data_loader.create_data_loader(config, sharding=data, shuffle=True)) if config.num_train_steps else None
    total, steps, losses, train_losses = config.num_train_steps, [], [], []
    for i in range(total + 1):
        if i in {total // 2, total}:
            steps.append(i)
            losses.append(held.loss(state.params, state.model_def))
            print(f"HELDOUT step {i}: {losses[-1].mean():.5f}", flush=True)
        if i < total:
            t = time.perf_counter()
            with sharding.set_mesh(mesh):
                state, out = step(train_rng, state, next(loader))
            train_losses.append(float(out["loss"]))
            if i % 10 == 0:
                print(f"step {i}: loss {train_losses[-1]:.5f}, {time.perf_counter() - t:.2f} s", flush=True)
    np.savez(os.environ["HELDOUT_OUT"], steps=steps, loss=np.stack(losses), episode=held.episode, train_loss=train_losses)


if __name__ == "__main__":
    if sys.argv[1:2] and sys.argv[1].endswith(".npz"):
        compare(*sys.argv[1:3])
    else:
        main()
