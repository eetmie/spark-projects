"""Normalization statistics from the dataset's parquet files, without decoding its videos.

    python excavator/run.py norm-stats --config-name pi05_excavator_rtc

Same numbers and output file as OpenPI's scripts/compute_norm_stats.py, which loads every sample with both
pictures for two short vectors (hours for a million frames; this takes seconds). Same batches in the same order go
through OpenPI's own RunningStats; tests/test_norm_stats.py compares the two.
"""

import argparse
import os
import pathlib

import numpy as np
import pyarrow.parquet as pq


def running_stats(root: pathlib.Path, horizon: int, batch: int) -> dict:
    from openpi.shared import normalize

    states, actions, rows, first = [], [], [], 0
    for path in sorted((root / "data").glob("chunk-*/episode_*.parquet")):
        table = pq.read_table(path, columns=["observation.state", "action"])
        state, action = (np.stack(table[k].to_numpy()).astype(np.float32) for k in ("observation.state", "action"))
        states.append(state)
        actions.append(action)
        # LeRobot repeats the last action where a chunk runs past the end of its episode.
        rows.append(first + np.minimum(np.arange(len(action))[:, None] + np.arange(horizon), len(action) - 1))
        first += len(action)
    state, action, rows = np.concatenate(states), np.concatenate(actions), np.concatenate(rows)
    stats = {"state": normalize.RunningStats(), "actions": normalize.RunningStats()}
    for i in range(0, len(state) // batch * batch, batch):  # the script drops the last, incomplete batch
        stats["state"].update(state[i : i + batch])
        stats["actions"].update(action[rows[i : i + batch]])
    return {k: s.get_statistics() for k, s in stats.items()}


def main() -> None:
    from openpi.shared import normalize
    from openpi.training import config as _config

    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--config-name", required=True)
    a = p.parse_args()
    cfg = _config.get_config(a.config_name)
    repo = cfg.data.create(cfg.assets_dirs, cfg.model).repo_id
    stats = running_stats(pathlib.Path(os.environ["HF_LEROBOT_HOME"]) / repo, cfg.model.action_horizon, cfg.batch_size)
    normalize.save(cfg.assets_dirs / repo, stats)
    print(f"wrote {cfg.assets_dirs / repo}")
    for name, s in stats.items():
        print(name, *(f"{k} {np.round(getattr(s, k), 3)}" for k in ("q01", "q99", "mean", "std")))


if __name__ == "__main__":
    main()
