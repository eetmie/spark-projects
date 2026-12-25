"""A pi0.5 set with the front height map in the arm camera's place, from a finished set and the recording's maps.

    python map_set.py datasets/sim24 incoming/maps24 datasets/sim24map [--episodes N] [--crf 4]

MAPS holds maps_*.zst (48 x 64 cells of 1.25 cm: 0.8125 m to 0.2125 m from the turning axis, 0.4 m to both sides; grey 128 =
0 m, 112 per 12 cm, 0 = not known) in the recording's frame order and maps.json. Each cell becomes 3.5 x 3.5 pixels of
the 224 x 168 picture (nearest), 14 pixels = 5 cm = one patch. Everything else is hard-linked from the source set.
"""
import argparse, concurrent.futures as cf, json, os, shutil, subprocess, sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path.home() / "pi05-sim/spark-projects/vla-onnx/common"))
from vla_common.dataset.from_sim import HEIGHT, WIDTH, encode_video, image_stats  # noqa: E402

ROWS, COLUMNS = ((np.arange(n) / 3.5).astype(int) for n in (HEIGHT, WIDTH))
MAP = "map:front"


def one(job):
    maps = np.load(job["maps"], mmap_mode="r")[job["first"]:job["first"] + job["length"]]
    frames = np.asarray(maps)[:, ROWS][:, :, COLUMNS]
    video = encode_video(frames, Path(job["out"]), job["fps"], job["crf"], 30)
    return job["index"], video, image_stats(frames)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("src", type=Path); p.add_argument("maps", type=Path); p.add_argument("dst", type=Path)
    p.add_argument("--episodes", type=int); p.add_argument("--crf", type=int, default=4); p.add_argument("--jobs", type=int, default=16)
    a = p.parse_args()
    desc = json.loads((a.maps / "maps.json").read_text())
    whole = a.maps / "maps.npy"
    if not whole.exists():
        parts = [np.frombuffer(subprocess.run(["zstd", "-dqc", str(f)], stdout=subprocess.PIPE, check=True).stdout, np.uint8)
                 for f in sorted(a.maps.glob("maps_*.zst"))]
        np.save(whole.with_suffix(".part.npy"), np.concatenate(parts).reshape(desc["frames"], *desc["shape"]))
        whole.with_suffix(".part.npy").rename(whole)
    info = json.loads((a.src / "meta/info.json").read_text())
    source = json.loads((a.src / "meta/sim_source.json").read_text())
    count = a.episodes or info["total_episodes"]
    if a.dst.exists():
        raise SystemExit(f"{a.dst} exists")
    tmp = a.dst.with_name(a.dst.name + ".partial")
    shutil.rmtree(tmp, ignore_errors=True)
    shutil.copytree(a.src, tmp, copy_function=os.link, ignore=lambda d, names: [n for n in names if n == "observation.images.cam1"])
    path = lambda i: tmp / info["video_path"].format(episode_chunk=i // info["chunks_size"], episode_index=i, video_key="observation.images.cam1")
    jobs = [dict(index=i, maps=str(whole), first=e["first_frame"], length=e["frames"], fps=info["fps"], crf=a.crf, out=str(path(i)))
            for i, e in enumerate(source["episodes"][:count])]
    with cf.ProcessPoolExecutor(a.jobs) as pool:
        done = {i: (v, s) for i, v, s in pool.map(one, jobs)}
    size = sum(v["bytes"] for v, _ in done.values()); error = np.average([v["mean_abs"] for v, _ in done.values()], weights=[j["length"] for j in jobs])
    print(f"{len(done)} episodes, {size / 1e9:.2f} GB of maps, mean error {error:.2f} grey ({error / 112 * 120:.2f} mm)")
    if count != info["total_episodes"]:
        print("not all episodes: only a trial, not kept"); shutil.rmtree(tmp); return

    def rewrite(name, text):  # the linked file belongs to the source set too
        (tmp / name).unlink(); (tmp / name).write_text(text)
    for i, e in enumerate(source["episodes"]):
        e["video"]["cam1"] = done[i][0]
    rewrite("meta/sim_source.json", json.dumps({**source, "cam1": {"what": MAP, **desc, "crf": a.crf}}, indent=1) + "\n")
    lines = [json.loads(s) for s in (a.src / "meta/episodes_stats.jsonl").read_text().splitlines()]
    for s in lines:
        s["stats"]["observation.images.cam1"] = done[s["episode_index"]][1]
    rewrite("meta/episodes_stats.jsonl", "".join(json.dumps(s) + "\n" for s in lines))
    name = "native/session-000/provenance/manifest.json"
    m = json.loads((a.src / name).read_text())
    m["camera_order"][0], m["camera_rotations_deg"][0] = MAP, 0
    rewrite(name, json.dumps(m, indent=2) + "\n")
    tmp.rename(a.dst)
    print(f"wrote {a.dst}")


if __name__ == "__main__":
    main()
