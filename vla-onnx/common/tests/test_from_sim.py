"""vla_common.dataset.from_sim on a small synthetic recording."""

import json
import subprocess
import sys

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

JOINTS = ["slew", "lift", "tilt", "scoop"]
LENGTHS = (40, 25, 33, 28, 31)


def brightness(base, frame):
    return (base + 10 * (frame % 13)).astype(np.uint8)


def run(*args):
    return subprocess.run([sys.executable, "-m", "vla_common.dataset.from_sim", *map(str, args)], capture_output=True, text=True)


@pytest.fixture
def recording(tmp_path):
    rng, n = np.random.default_rng(0), sum(LENGTHS)
    dataset, frames = tmp_path / "rec/lerobot", tmp_path / "frames"
    for folder in (dataset / "meta/episodes/chunk-000", dataset / "data/chunk-000", frames):
        folder.mkdir(parents=True)
    names = {"names": JOINTS}
    (dataset / "meta/info.json").write_text(json.dumps(
        {"fps": 30, "total_frames": n, "features": {"observation.state": names, "action": names}}))
    action = rng.uniform(-1, 1, (n, 4)).astype(np.float32)
    pq.write_table(pa.table({"action": list(action), "index": np.arange(n)}), dataset / "data/chunk-000/file-000.parquet")
    ends = np.cumsum(LENGTHS)
    pq.write_table(pa.table({"episode_index": np.arange(len(LENGTHS)), "dataset_from_index": ends - LENGTHS,
                             "dataset_to_index": ends}), dataset / "meta/episodes/chunk-000/file-000.parquet")
    state = rng.uniform(-90, 90, (n, 4)).astype(np.float32)
    state.tofile(frames / "state.f32")
    # Brightness steps by 10 per frame, so a picture one frame off is noticed (the video costs 1-2 levels).
    for name, base in (("arm", 20), ("cabin", 60)):
        np.broadcast_to(brightness(base, np.arange(n))[:, None, None], (n, 240, 320)).tofile(frames / f"{name}.u8")
    images = {k: {"file": f"{k}.u8", "shape": [n, 240, 320]} for k in ("arm", "cabin")}
    (frames / "frames.json").write_text(json.dumps({"frames": n, "fps": 30, "state": "state.f32", "images": images}))
    return dataset, frames, action, state


def test_round_trip(recording, tmp_path):
    import av

    dataset, frames, action, state = recording
    done = run("encode", "--dataset", dataset, "--frames", frames, "--work", tmp_path / "in", "--val", 1, "--jobs", 2)
    assert done.returncode == 0, done.stderr
    assert run("finalize", tmp_path / "in/train", "--dst", tmp_path / "all").returncode == 0
    out = tmp_path / "all"
    assert json.loads((out / "meta/info.json").read_text())["total_episodes"] == 4
    seen = []
    for part in json.loads((out / "meta/sim_source.json").read_text())["episodes"]:
        index, first, n = len(seen), part["first_frame"], part["frames"]
        table = pq.read_table(out / f"data/chunk-000/episode_{index:06d}.parquet")
        np.testing.assert_array_equal(np.stack(table["action"].to_numpy()), action[first : first + n])
        np.testing.assert_array_equal(np.stack(table["observation.state"].to_numpy()), state[first : first + n, 1:])
        for camera, base in (("cam1", 20), ("cam2", 60)):  # cam1 is the arm camera
            with av.open(str(out / f"videos/chunk-000/observation.images.{camera}/episode_{index:06d}.mp4")) as c:
                pictures = [f.to_ndarray(format="rgb24") for f in c.decode(video=0)]
            assert len(pictures) == n and pictures[0].shape == (168, 224, 3)
            want = brightness(base, np.arange(first, first + n))
            assert np.abs([p.mean() for p in pictures] - want).max() < 4
        seen.append(part["episode"])
    assert len(set(seen)) == 4
    # A later, larger set starts with the same episodes; too many or an existing folder is refused.
    assert run("finalize", tmp_path / "in/train", "--dst", tmp_path / "two", "--episodes", 2).returncode == 0
    two = json.loads((tmp_path / "two/meta/sim_source.json").read_text())["episodes"]
    assert [e["episode"] for e in two] == seen[:2]
    assert run("finalize", tmp_path / "in/train", "--dst", tmp_path / "five", "--episodes", 5).returncode != 0
    assert run("finalize", tmp_path / "in/train", "--dst", tmp_path / "two").returncode != 0


def test_incomplete_transfer_is_refused(recording, tmp_path):
    dataset, frames, *_ = recording
    assert run("encode", "--dataset", dataset, "--frames", frames, "--work", tmp_path / "in", "--val", 0, "--jobs", 1).returncode == 0
    video = tmp_path / "in/train/videos/chunk-000/observation.images.cam2/episode_000003.mp4"
    video.write_bytes(video.read_bytes()[:-10])
    assert "incomplete" in run("finalize", tmp_path / "in/train", "--dst", tmp_path / "all").stderr
