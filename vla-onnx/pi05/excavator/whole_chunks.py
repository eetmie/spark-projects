"""Training samples whose action rows were all recorded.

LeRobot fills rows past the end of an episode with its last action, and OpenPI trains on them (LeRobot's own policies
mask them, `action_is_pad`). Our recordings end right after a dump with one placeholder action of exact zeros. So all
sim24 samples that start with 14 still rows and stay still (557) came from that filling, against 233 real ones that move
on: pi0.5 stopped after a dump, and with training-time RTC the committed zeros kept it there for good (2026-12-25).

`WholeChunks` leaves out the starts within `horizon` rows of an episode's end, the placeholder included, and adds
`still_share` samples that start with a real standstill, longer ones more often: they are 0.7 % of the frames, too few to
learn how a standstill ends.
"""

import os
import pathlib

import numpy as np
import pyarrow.parquet as pq

STILL, SHORTEST = 0.02, 3  # command size under which nothing moves on the robot; rows


def still_rows(actions, bounds):
    """For every frame, how many still rows follow from it on, within its episode."""
    out = np.zeros(len(actions), np.int64)
    still = (np.abs(actions) < STILL).all(1)
    for first, end in bounds:
        run = 0
        for i in range(end - 1, first - 1, -1):
            out[i] = run = run + 1 if still[i] else 0
    return out


def pick(actions, bounds, horizon, still_share, seed=0):
    """Frame numbers to train on; the added still ones are at the end."""
    # The last frame of an episode is the placeholder, so the last start has its rows up to the frame before it.
    whole = np.concatenate([np.arange(first, end - horizon) for first, end in bounds])
    length = still_rows(actions, bounds)[whole]
    weight = np.where(length >= SHORTEST, length, 0).astype(float)
    count = round(len(whole) * still_share / (1 - still_share)) if weight.any() else 0
    if not count:
        return whole
    return np.concatenate([whole, np.random.default_rng(seed).choice(whole, count, p=weight / weight.sum())])


class WholeChunks:
    def __init__(self, dataset, horizon, still_share=0.0):
        self._dataset, inner = dataset, dataset
        while hasattr(inner, "_dataset"):
            inner = inner._dataset
        table = pq.ParquetDataset(sorted(pathlib.Path(inner.root).glob("data/*/*.parquet"))).read(columns=["action", "index"])
        if not np.array_equal(table["index"].to_numpy(), np.arange(len(dataset))):
            raise ValueError("frames are not in order")
        actions = np.stack(table["action"].to_numpy())
        bounds = [(int(a), int(b)) for a, b in zip(inner.episode_data_index["from"], inner.episode_data_index["to"], strict=True)]
        self._index = pick(actions, bounds, horizon, still_share)
        print(f"WholeChunks: {len(self._index)} samples from {len(dataset)} frames, still_share {still_share}", flush=True)

    def __getitem__(self, i):
        return self._dataset[int(self._index[int(i)])]

    def __len__(self):
        return len(self._index)


def install():
    """Use WholeChunks wherever OpenPI makes a LeRobot dataset; only the training set gets the added still samples."""
    from openpi.training import data_loader

    make, train, share = data_loader.create_torch_dataset, os.environ.get("KAIVURI_DATASET"), float(os.environ.get("STILL_SHARE", "0.03"))

    def create_torch_dataset(data_config, action_horizon, model_config):
        dataset = make(data_config, action_horizon, model_config)
        return dataset if data_config.repo_id == "fake" else WholeChunks(
            dataset, action_horizon, share if data_config.repo_id == train else 0.0)

    data_loader.create_torch_dataset = create_torch_dataset
