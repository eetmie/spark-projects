"""Answer single observations with pi0.5 action chunks, for closed-loop tests in the simulator on another computer.

    KAIVURI_DATASET=sim24 python pi05_sim_server.py CHECKPOINT/STEP [--port 18770] [--check VAL_DATASET]

Listens on this computer only (reach it with ssh -L) and keeps no state. Request: float32 state[3] [deg], int32 d,
int32 seed, float32 prefix[20, 4] (commands of the d committed rows), then a PNG with the arm picture above the cabin
picture (224 x 336). Reply: float32 commands[50, 4], not clipped. --check: error on recorded frames, then exit.
"""
import argparse, io, json, os, sys, time
from multiprocessing.connection import Listener, wait
from pathlib import Path

sys.path.insert(0, str(Path.home() / "pi05-sim/spark-projects/vla-onnx/pi05/excavator"))
import spark_env  # noqa: E402, F401
import config  # noqa: E402

config.register()
import jax, jax.numpy as jnp, numpy as np  # noqa: E402, E401
from flax import traverse_util  # noqa: E402
from PIL import Image  # noqa: E402
from openpi.models import model as _model  # noqa: E402
from openpi.policies import policy_config  # noqa: E402
from openpi.shared import nnx_utils, normalize  # noqa: E402
from openpi.training import config as _config  # noqa: E402

TASK, STEPS = "scoop the sand and dump it into the container", 5

p = argparse.ArgumentParser()
p.add_argument("checkpoint", type=Path)
p.add_argument("--port", type=int, default=18770)
p.add_argument("--check")
p.add_argument("--config", default="pi05_excavator_rtc192")
a = p.parse_args()
cfg = _config.get_config(a.config)
whole = _model.restore_params


def restore_params(path, *, dtype=None, **more):
    """Also reads a step as the training saves it (params_npy/, see stream_save.py), one array at a time: converting it first
    needs 27 GB, too much beside a training."""
    pieces = Path(path).with_name("params_npy")
    if not pieces.exists():
        return whole(path, dtype=dtype, **more)
    return traverse_util.unflatten_dict({tuple(e["path"]): jnp.asarray(np.load(pieces / e["file"], mmap_mode="r").astype(dtype))
                                         for e in json.loads((pieces / "index.json").read_text())})


_model.restore_params = restore_params
policy = policy_config.create_trained_policy(cfg, a.checkpoint)
q = normalize.load(a.checkpoint / "assets" / cfg.data.repo_id)["actions"]
q01, q99 = np.asarray(q.q01)[:4], np.asarray(q.q99)[:4]
sample = nnx_utils.module_jit(policy._model.sample_actions, static_argnames=("num_steps",))


def infer(state, d, seed, prefix, arm, cabin):
    obs = {"observation/cam1": np.repeat(arm[..., None], 3, 2), "observation/cam2": np.repeat(cabin[..., None], 3, 2),
           "observation/state": np.asarray(state, np.float32), "prompt": TASK}
    inputs = jax.tree.map(lambda x: jnp.asarray(x)[None], policy._input_transform(obs))
    rows = np.zeros((1, 50, 32), np.float32)
    rows[0, :20, :4] = (prefix - q01) / (q99 - q01 + 1e-6) * 2 - 1  # vla_pi05.model_actions
    noise = np.random.default_rng(seed).standard_normal((1, 50, 32)).astype(np.float32)
    out = sample(jax.random.key(0), _model.Observation.from_dict(inputs), num_steps=STEPS, noise=jnp.asarray(noise),
                 action_prefix=jnp.asarray(rows), delay=jnp.asarray([d], jnp.int32))
    return ((np.asarray(out[0, :, :4], np.float32) + 1) / 2 * (q99 - q01 + 1e-6) + q01).astype(np.float32)


blank = np.zeros((168, 224), np.uint8)
infer(np.zeros(3), 0, 0, np.zeros((20, 4)), blank, blank)
if a.check:
    from lerobot.common.datasets.lerobot_dataset import LeRobotDataset

    ds = LeRobotDataset(a.check, delta_timestamps={"action": [t / 30 for t in range(50)]})
    grey = lambda x: (np.asarray(x).transpose(1, 2, 0)[..., 0] * 255).round().astype(np.uint8)
    errors, times = {0: [], 14: []}, []
    for i in np.random.default_rng(0).choice(len(ds), 48, replace=False):
        item = ds[int(i)]
        truth = np.asarray(item["action"])
        for d in errors:
            t = time.time()
            out = infer(np.asarray(item["observation.state"]), d, int(i), truth[:20], grey(item["observation.images.cam1"]),
                        grey(item["observation.images.cam2"]))
            times.append(time.time() - t)
            errors[d].append(np.abs(out[d:d + 15] - truth[d:d + 15]).mean(0))
    for d, e in errors.items():
        print(f"{d} committed rows: error of the next 15 rows, slew lift tilt scoop {np.mean(e, 0).round(4)}, all {np.mean(e):.4f}")
    print(f"{1000 * np.median(times):.0f} ms per answer")
    sys.exit()
with Listener(("127.0.0.1", a.port)) as listener:
    print("ready", flush=True)
    rooms = []
    while True:
        for c in wait([listener._listener._socket, *rooms]):
            if c not in rooms:
                rooms.append(listener.accept())
                continue
            try:
                m = c.recv_bytes(1 << 20)
            except (EOFError, OSError):
                rooms.remove(c)
                continue
            head = np.frombuffer(m, np.float32, 3), *np.frombuffer(m, np.int32, 2, 12)
            both = np.asarray(Image.open(io.BytesIO(m[340:])))
            c.send_bytes(infer(*head, np.frombuffer(m, np.float32, 80, 20).reshape(20, 4), both[:168], both[168:]).tobytes())
