"""Compare an exported bundle's reference chunks with this checkpoint's own JAX model, with and without RTC prefix.

    python excavator/check_export.py BUNDLE CHECKPOINT_STEP --config pi05_excavator_rtc

The exporter checks its FP16 split model against OpenPI's PyTorch model, which has no per-row time, so the Mode C
references (rtc/rtc_fixture_*.npz) had no second opinion. Here every reference is computed again by the training
code in FP32, from the bundle's own pictures, tokens, noise and prefix. Rule: jetson-orin-nano-vla's bench/parity.py,
cosine >= 0.9999 and max |difference| <= 1 % of the chunk's range, on all 32 dims.
"""

import argparse
import dataclasses
import json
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
from openpi.training import config as _config  # noqa: E402


def metrics(a, b) -> dict:
    a, b = np.asarray(a, np.float64).ravel(), np.asarray(b, np.float64).ravel()
    d, span = np.abs(a - b), float(b.max() - b.min())
    m = {"cosine": float(a @ b / np.linalg.norm(a) / np.linalg.norm(b)), "max_abs": float(d.max()),
         "mean_abs": float(d.mean()), "max_pct_range": float(100 * d.max() / span)}
    return {**m, "status": "PASS" if m["cosine"] >= 0.9999 and m["max_pct_range"] <= 1 else "FAIL"}


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("bundle", type=pathlib.Path)
    p.add_argument("checkpoint", type=pathlib.Path)
    p.add_argument("--config", default="pi05_excavator_rtc")
    p.add_argument("--steps", type=int, nargs="*", default=[5], help="also compare fewer denoising steps with 10")
    a = p.parse_args()
    cfg = dataclasses.replace(_config.get_config(a.config).model, dtype="float32")
    jax.config.update("jax_default_matmul_precision", "highest")
    model = cfg.load(_model.restore_params(a.checkpoint / "params", dtype=jnp.float32))
    sample = nnx_utils.module_jit(model.sample_actions, static_argnames=("num_steps",))
    info = json.loads((a.bundle / "bundle.json").read_text())
    dims, failed, fewer = info["robot_action_dim"], 0, {}

    def observation(f):
        images = {k: f["image_" + k] for k in _model.IMAGE_KEYS}
        images = {k: np.moveaxis(v, 1, -1) if v.shape[1] == 3 else v for k, v in images.items()}
        return _model.Observation(
            images={k: jnp.asarray(v, jnp.float32) for k, v in images.items()},
            image_masks={k: jnp.asarray(f["image_mask_" + k]).reshape(1) for k in _model.IMAGE_KEYS},
            state=jnp.asarray(f["state"]).reshape(1, -1), tokenized_prompt=jnp.asarray(f["tokens"]).reshape(1, -1),
            tokenized_prompt_mask=jnp.asarray(f["token_mask"]).reshape(1, -1))

    def report(name, got, want):
        nonlocal failed
        m = metrics(got, want)
        failed += m["status"] != "PASS"
        print(f"{m['status']} {name}: cosine {m['cosine']:.7f}, max {m['max_abs']:.5f} "
              f"({m['max_pct_range']:.3f} % of range), mean {m['mean_abs']:.6f}", flush=True)

    rng, steps = jax.random.key(0), info["num_steps"]
    fixtures = {f.stem: dict(np.load(f)) for f in sorted((a.bundle / "fixtures").glob("fixture_*.npz"))}
    for name, f in fixtures.items():
        noise = jnp.asarray(f["noise"])[None]
        full = sample(rng, observation(f), num_steps=steps, noise=noise)
        report(f"{name} bundle FP16 vs JAX FP32", f["fp16_actions_normalized"], full)
        for n in a.steps:
            few = sample(rng, observation(f), num_steps=n, noise=noise)
            fewer.setdefault(n, []).append(np.abs(np.asarray(few - full))[0, :, :dims])
    for file in sorted((a.bundle / "rtc").glob("rtc_fixture_*.npz")):
        r = dict(np.load(file))
        if "clean" not in r:
            continue
        f, rows = fixtures[f"fixture_{int(r['source_fixture'])}"], int(r["rows"])
        prefix = np.zeros((1, info["action_horizon"], info["action_dim"]), np.float32)
        prefix[0, :rows, : int(r["dims"])] = r["anchor"]
        got = sample(rng, observation(f), num_steps=steps, noise=jnp.asarray(r["noise"])[None],
                     action_prefix=jnp.asarray(prefix), delay=jnp.asarray([rows], jnp.int32))
        report(f"{file.stem} Mode C, {rows} rows", r["clean"], got)
        if not np.array_equal(r["clean"][:rows], prefix[0, :rows]):
            failed += 1
            print(f"FAIL {file.stem}: prefix rows are not the anchor with zero padding")
    for n, d in fewer.items():
        d = np.concatenate(d)
        print(f"{n} instead of {steps} steps, normalized units: max " + " ".join(f"{x:.4f}" for x in d.max(0))
              + ", mean " + " ".join(f"{x:.4f}" for x in d.mean(0)) + f"  ({', '.join(info['kaivuri']['action']['names'])})")
    print("CHECK " + ("PASS" if not failed else f"FAIL ({failed})"))
    return int(failed > 0)


if __name__ == "__main__":
    sys.exit(main())
