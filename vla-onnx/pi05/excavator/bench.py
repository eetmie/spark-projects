"""Time OpenPI's train step on real batches: seconds per step, memory, and the loss of each step.

    python excavator/run.py bench pi05_excavator_rtc --exp-name x [any train override]
    BENCH_STEPS=8 BENCH_FREEZE=vision|language|both BENCH_LABEL=text ...

Runs scripts/train.py's own functions, saves nothing. Same seed and batches every time, so the first loss of two
runs compares their maths. Prints one JSON line starting with BENCH.
"""

import dataclasses
import functools
import json
import os
import pathlib
import runpy
import threading
import time

import flax.nnx as nnx
import jax
import numpy as np
from openpi.shared import nnx_utils
from openpi.training import config as _config
from openpi.training import data_loader as _data_loader
from openpi.training import sharding

OPENPI = pathlib.Path(__file__).resolve().parent.parent / "third_party" / "openpi"
FREEZE = {
    "vision": nnx_utils.PathRegex(".*PaliGemma/img.*"),
    # The first expert's weights carry no suffix, the action expert's end in _1.
    "language": nnx.All(nnx_utils.PathRegex(".*PaliGemma/llm.*"), nnx.Not(nnx_utils.PathRegex(".*_1.*"))),
}
FREEZE["both"] = nnx.Any(*FREEZE.values())


def available_gb() -> float:
    with open("/proc/meminfo") as f:
        return next(int(line.split()[1]) for line in f if line.startswith("MemAvailable")) / 1e6


def main() -> None:
    config = _config.cli()
    if os.environ.get("BENCH_FREEZE"):
        config = dataclasses.replace(config, freeze_filter=FREEZE[os.environ["BENCH_FREEZE"]])
    steps = int(os.environ.get("BENCH_STEPS", "8"))
    train = runpy.run_path(str(OPENPI / "scripts" / "train.py"), run_name="openpi_train")
    before = available_gb()
    low, stop = [before], threading.Event()

    def watch():
        while not stop.wait(0.5):
            low[0] = min(low[0], available_gb())

    threading.Thread(target=watch, daemon=True).start()
    mesh = sharding.make_mesh(1)
    data_sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(sharding.DATA_AXIS))
    replicated = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())
    loader = iter(_data_loader.create_data_loader(config, sharding=data_sharding, shuffle=True))
    batches = [next(loader) for _ in range(4)]
    train_rng, init_rng = jax.random.split(jax.random.key(config.seed))
    state, state_sharding = train["init_train_state"](config, init_rng, mesh, resume=False)
    jax.block_until_ready(state)
    step = jax.jit(functools.partial(train["train_step"], config), in_shardings=(replicated, state_sharding, data_sharding),
                   out_shardings=(state_sharding, replicated), donate_argnums=(1,))
    times, losses, norms = [], [], []
    for i in range(steps):
        t = time.perf_counter()
        with sharding.set_mesh(mesh):
            state, info = step(train_rng, state, batches[i % len(batches)])
        info = jax.device_get(info)
        times.append(time.perf_counter() - t)
        losses.append(float(info["loss"]))
        norms.append(float(info["grad_norm"]))
        print(f"step {i}: {times[-1]:.2f} s, loss {losses[-1]:.6f}, grad norm {norms[-1]:.5f}, "
              f"free {available_gb():.0f} GB", flush=True)
    stop.set()
    stats = jax.local_devices()[0].memory_stats() or {}
    print("BENCH " + json.dumps({
        "label": os.environ.get("BENCH_LABEL", ""), "batch": config.batch_size,
        "s_per_step": round(float(np.median(times[2:])), 3), "first_step_s": round(times[0], 1),
        "peak_used_gb": round(before - low[0], 1), "lowest_free_gb": round(low[0], 1),
        "device_peak_gb": round(stats.get("peak_bytes_in_use", 0) / 1e9, 1),
        "losses": [round(x, 6) for x in losses], "grad_norms": [round(x, 5) for x in norms]}), flush=True)


if __name__ == "__main__":
    main()
