#!/usr/bin/env python
"""Simulator recording -> LeRobot v2.1 training set for pi0.5, small enough to send over a slow link.

    # on the PC with the recording (reads only; needs numpy, pyarrow, av, pillow)
    python -m vla_common.dataset.from_sim encode --dataset REC/lerobot --frames REC_FRAMES \
        --work TMP --push USER@HOST:INCOMING [--jobs 2] [--count N] [--val 12]
    # on the training machine, whenever enough has arrived
    python -m vla_common.dataset.from_sim finalize INCOMING --dst DATASET [--episodes N]

Input: a LeRobot v3 set without pictures (actions, episode table) plus raw picture arrays in the same frame
order (`frames.json`, `arm.u8`, `cabin.u8`, `state.f32`). Output columns follow `from_native`:

    observation.images.cam1, cam2   arm and cabin camera, grey repeated to RGB, H.264, 224x168
    observation.state               [lift, tilt, scoop] deg from state.f32 (no slew: cameras only)
    action                          [slew, lift, tilt, scoop] valve commands
    task                            one text for all

PICTURE SIZE. OpenPI resizes every picture to 224 wide (Pillow bilinear) and pads it to 224x224, so 224x168 is all
the model ever sees; its transform then only pads. The robot goes 640x480 -> 224x168 in one step, the recording
is 320x240 (2x2 means). On real frames the second route differs by 0.35-0.55 grey levels mean, 3 at p99.

VIDEO. CRF 18, GOP 30: 2 MB per 1000 frames for both cameras, mean error 1.7 (arm) / 1.3 (cabin) grey levels.
GOP 2 as in `from_native` has the same error at 3.3x the size; decoding 224x168 stays far from limiting training.

ORDER. Episodes are shuffled once (seeded), the first --val of them become the held-out set, and the rest are
numbered in sending order. So whatever has arrived is a random sample of the recording, and `finalize` can build a
set from the first N at any time (hard links; a running training keeps the set it started with).
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np

from vla_common.dataset.from_native import CHUNK, numeric_stats, write_parquet, QUANTILES

CAMERAS = {"cam1": "arm", "cam2": "cabin"}
SOURCE_JOINTS = ["slew", "lift", "tilt", "scoop"]
STATE, ACTION = SOURCE_JOINTS[1:], SOURCE_JOINTS
WIDTH, HEIGHT = 224, 168
TASK = "scoop the sand and dump it into the container"
# The robot's recorder cameras for cam1 / cam2 (kaivuriprokkis profiles/jetson/profile.yaml); the runtime refuses a
# bundle whose list differs from its own. The simulator pictures are upright, i.e. as after the robot's rotation.
ROBOT_CAMERAS, ROBOT_ROTATIONS = "233522073919:2,141722076647:1", "180,0"


def small(grey: np.ndarray) -> np.ndarray:
    """What OpenPI's `resize_with_pad` makes of the picture, before padding."""
    from PIL import Image

    return np.asarray(Image.fromarray(grey).resize((WIDTH, HEIGHT), Image.BILINEAR))


def encode_video(frames: np.ndarray, out: Path, fps: int, crf: int, gop: int) -> dict:
    """Write grey (n, 168, 224) frames as LeRobot does (libx264, yuv420p, RGB input); decode and compare."""
    import av

    out.parent.mkdir(parents=True, exist_ok=True)
    with av.open(str(out), "w") as c:
        s = c.add_stream("libx264", rate=fps)
        s.pix_fmt, s.options = "yuv420p", {"crf": str(crf), "g": str(gop), "preset": "slow"}
        s.width, s.height, s.codec_context.thread_count = WIDTH, HEIGHT, 1
        for i, grey in enumerate(frames):
            frame = av.VideoFrame.from_ndarray(np.repeat(grey[..., None], 3, axis=2), format="rgb24")
            frame.pts = i
            for p in s.encode(frame):
                c.mux(p)
        for p in s.encode():
            c.mux(p)
    total, count = 0, 0
    with av.open(str(out)) as c:
        s = c.streams.video[0]
        for i, frame in enumerate(c.decode(s)):
            if i >= len(frames) or round(float(frame.pts * s.time_base) * fps) != i:
                raise SystemExit(f"{out}: extra frame or wrong time stamp at {i}")
            total += int(np.abs(frame.to_ndarray(format="rgb24")[..., 0].astype(np.int16) - frames[i]).sum())
            count += 1
    if count != len(frames):
        raise SystemExit(f"{out}: {count} frames decoded, {len(frames)} written")
    return {"mean_abs": total / frames.size, "bytes": out.stat().st_size}


def image_stats(frames: np.ndarray) -> dict:
    """LeRobot-shaped (3, 1, 1) stats in [0, 1] of up to 100 frames."""
    idx = np.unique(np.linspace(0, len(frames) - 1, min(len(frames), 100)).round().astype(int))
    px = (frames[idx, ::2, ::2].astype(np.float64) / 255.0).reshape(-1)
    vals = {"min": px.min(), "max": px.max(), "mean": px.mean(), "std": px.std()}
    vals.update({f"q{round(q * 100):02d}": np.quantile(px, q) for q in QUANTILES})
    return {**{k: [[[float(v)]]] * 3 for k, v in vals.items()}, "count": [int(px.size)]}


def read_recording(dataset: Path, frames: Path) -> dict:
    """Actions, joint angles (deg), episode ranges and picture arrays of one recording, checked against each other."""
    import pyarrow.parquet as pq

    info = json.loads((dataset / "meta/info.json").read_text())
    desc = json.loads((frames / "frames.json").read_text())
    total = info["total_frames"]
    for key in ("observation.state", "action"):
        if info["features"][key]["names"] != SOURCE_JOINTS:
            raise SystemExit(f"{key} is {info['features'][key]['names']}, expected {SOURCE_JOINTS}")
    if desc["frames"] != total or desc["fps"] != info["fps"] or "state" not in desc:
        raise SystemExit(f"{frames} does not belong to {dataset} or has no joint angles of its own")
    rows = pq.ParquetDataset(sorted((dataset / "data").glob("*/*.parquet"))).read(columns=["action", "index"])
    if not np.array_equal(rows["index"].to_numpy(), np.arange(total)):
        raise SystemExit("the dataset's frames are not in order")
    action = np.stack(rows["action"].to_numpy()).astype(np.float32)
    state = np.fromfile(frames / desc["state"], np.float32).reshape(total, len(SOURCE_JOINTS))
    if not (np.isfinite(action).all() and np.abs(action).max() <= 1 and np.isfinite(state).all()):
        raise SystemExit("actions outside [-1, 1] or non-finite values")
    table = pq.ParquetDataset(sorted((dataset / "meta/episodes").glob("*/*.parquet"))).read(
        columns=["episode_index", "dataset_from_index", "dataset_to_index"]).to_pydict()
    ranges = list(zip(table["dataset_from_index"], table["dataset_to_index"]))
    if ranges[0][0] != 0 or ranges[-1][1] != total or any(a[1] != b[0] for a, b in zip(ranges, ranges[1:])):
        raise SystemExit("episode table has gaps")
    pictures = {}
    for key, name in CAMERAS.items():
        d = desc["images"][name]
        if d["shape"][0] != total or d["shape"][1] * 4 != d["shape"][2] * 3:
            raise SystemExit(f"{name}: shape {d['shape']}")
        pictures[key] = (frames / d["file"], tuple(d["shape"]))
    return {"fps": info["fps"], "action": action, "state": state[:, 1:], "ranges": ranges, "pictures": pictures}


def write_episode(job: dict) -> dict:
    """One episode's parquet, videos and `parts/episode_*.json` (written last: it marks the episode complete)."""
    first, last, index, root = job["first"], job["last"], job["index"], Path(job["root"])
    n, chunk = last - first, index // CHUNK
    frame_index = np.arange(n, dtype=np.int64)
    # `index` counts frames across the set; finalize checks that it matches the episode order.
    cols = {"observation.state": job["state"], "action": job["action"],
            "timestamp": (frame_index / job["fps"]).astype(np.float32), "frame_index": frame_index,
            "episode_index": np.full(n, index, np.int64), "index": job["offset"] + frame_index,
            "task_index": np.zeros(n, np.int64)}
    path = root / f"data/chunk-{chunk:03d}/episode_{index:06d}.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    write_parquet(path, cols)
    stats, video = {k: numeric_stats(v) for k, v in cols.items()}, {}
    for key, (file, shape) in job["pictures"].items():
        source = np.memmap(file, np.uint8, "r", shape=shape)
        frames = np.stack([small(source[i]) for i in range(first, last)])
        name = f"observation.images.{key}"
        video[key] = encode_video(frames, root / f"videos/chunk-{chunk:03d}/{name}/episode_{index:06d}.mp4",
                                  job["fps"], job["crf"], job["gop"])
        stats[name] = image_stats(frames)
    part = {"episode_index": index, "length": n, "offset": job["offset"], "fps": job["fps"], "stats": stats,
            "source": {"recording": job["recording"], "episode": job["source_episode"], "first_frame": first},
            "video": {**video, "crf": job["crf"], "gop": job["gop"]}}
    path = root / f"parts/episode_{index:06d}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(part) + "\n")
    return part


def push(folder: Path, target: str) -> None:
    """Move one batch of finished episodes to the training machine; the parts go last, after their data."""
    for group in sorted(folder.iterdir()):
        for only in (["--exclude=parts/"], []):
            while subprocess.run(["rsync", "-a", "--partial", *only, f"{group}/", f"{target}/{group.name}/"]).returncode:
                print("rsync failed, trying again in 30 s", flush=True)
                time.sleep(30)
    shutil.rmtree(folder)


def encode(a: argparse.Namespace) -> None:
    rec = read_recording(a.dataset, a.frames)
    order = np.random.default_rng(a.seed).permutation(len(rec["ranges"]))
    groups = {"val": order[: a.val], "train": order[a.val :]}
    sent = set(json.loads(a.sent.read_text())) if a.sent and a.sent.exists() else set()
    # Validation goes out after the first eight training episodes, so a pipeline test can start early.
    queue = [("train", i) for i in range(min(8, len(groups["train"])))] + [("val", i) for i in range(a.val)]
    queue += [("train", i) for i in range(8, len(groups["train"]))]
    offsets = {g: np.cumsum([0, *(rec["ranges"][e][1] - rec["ranges"][e][0] for e in eps)]) for g, eps in groups.items()}
    if a.count is not None:
        queue = [q for q in queue if q[0] == "val" or q[1] < a.count]
    queue = [q for q in queue if f"{q[0]}/{q[1]}" not in sent]
    print(f"{len(queue)} episodes to encode, {sum(len(v) for v in groups.values())} in the recording", flush=True)

    def job(group, index, folder):
        episode = int(groups[group][index])
        first, last = rec["ranges"][episode]
        return {"root": str(folder / group), "index": index, "offset": int(offsets[group][index]), "first": first,
                "last": last, "state": rec["state"][first:last], "action": rec["action"][first:last], "fps": rec["fps"],
                "pictures": rec["pictures"], "crf": a.crf, "gop": a.gop, "source_episode": episode,
                "recording": a.dataset.resolve().parent.name}

    start, size, done, sending = time.time(), 0, 0, None
    with cf.ProcessPoolExecutor(a.jobs) as pool, cf.ThreadPoolExecutor(1) as sender:
        for k in range(0, len(queue), 2 * a.jobs):
            batch = queue[k : k + 2 * a.jobs]
            folder = a.work / f"batch_{k:05d}" if a.push else a.work
            shutil.rmtree(folder, ignore_errors=True) if a.push else None
            for part, (group, index) in zip(pool.map(write_episode, [job(*q, folder) for q in batch]), batch):
                size += sum(part["video"][c]["bytes"] for c in CAMERAS)
                done += part["length"]
                print(f"{group} {index}: {part['length']} frames, error "
                      + " ".join(f"{c} {part['video'][c]['mean_abs']:.2f}" for c in CAMERAS), flush=True)
            if sending:  # at most one batch waits on disk while the next is sent
                sending[0].result()
                sent |= sending[1]
            sending = (sender.submit(push, folder, a.push) if a.push else sender.submit(int), {f"{g}/{i}" for g, i in batch})
            if a.sent:
                a.sent.write_text(json.dumps(sorted(sent)))
            print(f"-- {done} frames, {size / 1e6:.0f} MB, {(time.time() - start) / 60:.1f} min", flush=True)
        if sending:
            sending[0].result()
            sent |= sending[1]
            if a.sent:
                a.sent.write_text(json.dumps(sorted(sent)))
    print("ENCODE-DONE", flush=True)


def finalize(a: argparse.Namespace) -> None:
    """Build a complete v2.1 set in --dst from the first N episodes that have arrived."""
    parts = []
    for index in range(a.episodes or 10**6):
        path = a.incoming / f"parts/episode_{index:06d}.json"
        if not path.exists():
            break
        parts.append(json.loads(path.read_text()))
    if not parts or (a.episodes and len(parts) < a.episodes):
        raise SystemExit(f"only {len(parts)} consecutive episodes in {a.incoming}")
    if a.dst.exists():
        raise SystemExit(f"{a.dst} exists; choose a new destination")
    import pyarrow.parquet as pq

    total, fps = 0, parts[0]["fps"]
    partial = a.dst.with_name(a.dst.name + ".partial")
    shutil.rmtree(partial, ignore_errors=True)
    data = "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet"
    videos = "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4"
    for index, part in enumerate(parts):
        names = {"episode_chunk": index // CHUNK, "episode_index": index}
        files = [data.format(**names), *(videos.format(video_key=f"observation.images.{c}", **names) for c in CAMERAS)]
        if part["episode_index"] != index or part["offset"] != total or part["fps"] != fps:
            raise SystemExit(f"episode {index}: does not follow the previous one")
        if pq.read_metadata(a.incoming / files[0]).num_rows != part["length"]:
            raise SystemExit(f"episode {index}: parquet rows differ from {part['length']}")
        for camera, file in zip(CAMERAS, files[1:]):
            if (a.incoming / file).stat().st_size != part["video"][camera]["bytes"]:
                raise SystemExit(f"{file}: incomplete")
        for file in files:
            (partial / file).parent.mkdir(parents=True, exist_ok=True)
            os.link(a.incoming / file, partial / file)
        total += part["length"]
    video_info = {"video.height": HEIGHT, "video.width": WIDTH, "video.codec": "h264", "video.pix_fmt": "yuv420p",
                  "video.fps": fps, "video.channels": 3, "has_audio": False, "video.is_depth_map": False,
                  "video.g": parts[0]["video"]["gop"], "video.crf": parts[0]["video"]["crf"]}
    scalar = lambda dtype: {"dtype": dtype, "shape": [1], "names": None}  # noqa: E731
    features = {"observation.state": {"dtype": "float32", "shape": [len(STATE)], "names": STATE},
                "action": {"dtype": "float32", "shape": [len(ACTION)], "names": ACTION},
                **{f"observation.images.{c}": {"dtype": "video", "shape": [HEIGHT, WIDTH, 3],
                                               "names": ["height", "width", "channels"], "info": video_info} for c in CAMERAS},
                "timestamp": scalar("float32"), **{k: scalar("int64") for k in ("frame_index", "episode_index", "index", "task_index")}}
    info = {"codebase_version": "v2.1", "robot_type": "masi_excavator_sim", "fps": fps, "total_episodes": len(parts),
            "total_frames": total, "total_tasks": 1, "total_videos": len(parts) * len(CAMERAS),
            "total_chunks": (len(parts) - 1) // CHUNK + 1, "chunks_size": CHUNK, "splits": {"train": f"0:{len(parts)}"},
            "data_path": data, "video_path": videos, "features": features}
    meta = partial / "meta"
    meta.mkdir()
    (meta / "info.json").write_text(json.dumps(info, indent=4) + "\n")
    (meta / "tasks.jsonl").write_text(json.dumps({"task_index": 0, "task": a.task}) + "\n")
    line = lambda rows: "".join(json.dumps(r) + "\n" for r in rows)  # noqa: E731
    (meta / "episodes.jsonl").write_text(line({"episode_index": p["episode_index"], "tasks": [a.task], "length": p["length"]} for p in parts))
    (meta / "episodes_stats.jsonl").write_text(line({"episode_index": p["episode_index"], "stats": p["stats"]} for p in parts))
    recordings = sorted({p["source"]["recording"] for p in parts})
    (meta / "sim_source.json").write_text(json.dumps({
        "tool": "vla_common.dataset.from_sim", "recordings": recordings,
        "episodes": [{**p["source"], "frames": p["length"], "video": p["video"]} for p in parts]}, indent=1) + "\n")
    # The exporter copies the camera contract from here into the bundle, as for native recordings.
    provenance = partial / "native/session-000/provenance/manifest.json"
    provenance.parent.mkdir(parents=True)
    provenance.write_text(json.dumps({
        "simulated": True, "camera_order": a.cameras.split(","), "camera_rotations_deg": [int(r) for r in a.rotations.split(",")],
        "files": {}, "revision": "simulation " + ", ".join(recordings)}, indent=2) + "\n")
    partial.rename(a.dst)
    size = sum(p["video"][c]["bytes"] for p in parts for c in CAMERAS)
    error = {c: np.average([p["video"][c]["mean_abs"] for p in parts], weights=[p["length"] for p in parts]) for c in CAMERAS}
    print(f"wrote {a.dst}: {len(parts)} episodes, {total} frames ({total / fps / 3600:.2f} h), {size / 1e9:.2f} GB video, "
          f"mean |error| " + ", ".join(f"{c} {e:.2f}" for c, e in error.items()))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="command", required=True)
    e = sub.add_parser("encode")
    e.add_argument("--dataset", type=Path, required=True, help="LeRobot v3 set (its pictures are not needed)")
    e.add_argument("--frames", type=Path, required=True, help="folder with frames.json, arm.u8, cabin.u8, state.f32")
    e.add_argument("--work", type=Path, required=True, help="output, or the buffer when pushing")
    e.add_argument("--push", help="USER@HOST:DIR; episodes are moved there as they finish")
    e.add_argument("--sent", type=Path, help="JSON list of finished episodes, to continue after an interruption")
    e.add_argument("--count", type=int, help="only the first N training episodes")
    e.add_argument("--val", type=int, default=12, help="held-out episodes")
    e.add_argument("--seed", type=int, default=0)
    e.add_argument("--crf", type=int, default=18)
    e.add_argument("--gop", type=int, default=30)
    e.add_argument("--jobs", type=int, default=2)
    e.set_defaults(run=encode)
    f = sub.add_parser("finalize")
    f.add_argument("incoming", type=Path)
    f.add_argument("--dst", type=Path, required=True)
    f.add_argument("--episodes", type=int, help="use the first N (default: all that arrived)")
    f.add_argument("--task", default=TASK)
    f.add_argument("--cameras", default=ROBOT_CAMERAS)
    f.add_argument("--rotations", default=ROBOT_ROTATIONS)
    f.set_defaults(run=finalize)
    a = p.parse_args()
    a.run(a)


if __name__ == "__main__":
    main()
