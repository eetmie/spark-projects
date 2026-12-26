"""How much a two-camera model's plan depends on each of its inputs, on held-out recorded moments.
    KAIVURI_DATASET=sim24 python use_check.py CHECKPOINT VAL_DATASET N OUT.json"""
import json, sys
from pathlib import Path
src = (Path.home() / "pi05-sim/scripts/pi05_sim_server.py").read_text().split("\nif a.check:")[0]
ckpt, val, n, out_file = sys.argv[1:5]
sys.argv = ["use_check", ckpt]
exec(src)
from lerobot.common.datasets.lerobot_dataset import LeRobotDataset

WORD, END = 3040, 235289  # as rtc_model.hide_joints
plain = policy._input_transform
hide = False


def transform(obs):
    out = plain(obs)
    if hide:
        tok, mask = np.asarray(out["tokenized_prompt"]), np.array(out["tokenized_prompt_mask"])
        first, end = int(np.argmax(tok == WORD)) + 2, int(np.argmax(tok == END))
        assert 0 < first < end
        mask[first:end] = False
        out["tokenized_prompt_mask"] = mask
    return out


policy._input_transform = transform
ds = LeRobotDataset(val, delta_timestamps={"action": [t / 30 for t in range(50)]})
grey = lambda x: (np.asarray(x).transpose(1, 2, 0)[..., 0] * 255).round().astype(np.uint8)
rng = np.random.default_rng(1)
items = []
for i in rng.permutation(len(ds))[: int(n)]:
    it = ds[int(i)]
    items.append((np.asarray(it["observation.state"]), np.asarray(it["action"]), grey(it["observation.images.cam1"]),
                  grey(it["observation.images.cam2"]), int(it["episode_index"]), int(i)))
print("loaded", len(items), flush=True)
rows = []
for k, (state, truth, arm, cab, ep, i) in enumerate(items):
    others = [j for j in range(len(items)) if items[j][4] != ep]
    o = items[others[int(rng.integers(len(others)))]]

    def run(s=state, a=arm, c=cab, seed=i, d=14, no_joints=False):
        global hide
        hide = no_joints
        return infer(s, d, seed, truth[:20], a, c)

    r = {"i": i, "ep": ep, "err": {}, "change": {}}
    for d in (14, 0):  # with the committed rows the robot gives, and without any (then nothing shows the running motion)
        base = run(d=d)
        plans = {"right": base, "noise": run(seed=i + 1000003, d=d), "arm_other": run(a=o[2], d=d),
                 "arm_black": run(a=np.zeros_like(arm), d=d), "cabin_other": run(c=o[3], d=d),
                 "cabin_black": run(c=np.zeros_like(cab), d=d), "joints_other": run(s=o[0], d=d),
                 "joints_hidden": run(no_joints=True, d=d)}
        for name, p in plans.items():
            r["change"][f"{name}_{d}"] = np.abs(p[d:d + 15] - base[d:d + 15]).mean(0).tolist()
            r["err"][f"{name}_{d}"] = np.abs(p[d:] - truth[d:]).mean(0).tolist()
    rows.append(r)
Path(out_file).write_text(json.dumps(rows))
print("change of the plan (next 15 rows), mean over 4 commands; error against the recording; +- standard error")
for name in rows[0]["err"]:
    e, b = (np.array([np.mean(r["err"][m]) for r in rows]) for m in (name, "right_" + name.rsplit("_", 1)[1]))
    c = np.array([np.mean(r["change"][name]) for r in rows])
    print(f"{name:17s} change {c.mean():.4f}  error {e.mean():.4f}  worse by {(e - b).mean():+.4f} +- {(e - b).std(ddof=1) / len(e) ** .5:.4f}")
