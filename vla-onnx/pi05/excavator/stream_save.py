"""Save a training step's weights piece by piece, so that a save needs 1 GB of host memory instead of about 27.

    python excavator/stream_save.py CHECKPOINT/STEP     # with no training running: into OpenPI's own format

Orbax copies all weights to the host before it writes them. On the Spark that is the same memory the GPU uses, and beside
one block of GPU memory for a pi0.5 step (`spark_env.py`) there is not enough left. A step saved here holds `params_npy/`
instead of `params/`; the command above makes the latter, which everything else reads.
"""

import json
import os
import pathlib
import shutil
import sys

import numpy as np

PIECE = 512 * 2**20  # bytes


def save(params, step_dir: pathlib.Path, save_assets) -> None:
    """``params`` is the nnx.State of openpi's _split_params. The folder gets its name when everything is on disk."""
    from flax import traverse_util

    half = step_dir.with_name(step_dir.name + ".tmp")
    if half.exists():  # of a save that was cut off
        shutil.rmtree(half)
    (half / "params_npy").mkdir(parents=True)
    save_assets(half / "assets")
    index = []
    for n, (path, leaf) in enumerate(sorted(traverse_util.flatten_dict(params.to_pure_dict()).items())):
        if leaf.dtype != np.float32:
            raise ValueError(f"{path} is {leaf.dtype}, expected float32")
        index.append({"path": list(path), "file": f"{n:04d}.npy"})
        with open(half / "params_npy" / index[-1]["file"], "wb") as f:
            np.lib.format.write_array_header_1_0(f, {"descr": "<f4", "fortran_order": False, "shape": leaf.shape})
            rows = max(1, PIECE // max(1, leaf.nbytes // leaf.shape[0])) if leaf.ndim else 0
            for piece in (leaf[a : a + rows] for a in range(0, leaf.shape[0], rows)) if leaf.ndim else (leaf,):
                f.write(np.ascontiguousarray(piece).data)  # a slice is a new array: nothing stays cached on `leaf`
                f.flush()
                os.fdatasync(f.fileno())
                os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
    (half / "params_npy/index.json").write_text(json.dumps(index))
    half.rename(step_dir)


def convert(step_dir: pathlib.Path) -> None:
    """params_npy/ -> params/, laid out as OpenPI's own training saves it."""
    import orbax.checkpoint as ocp
    from flax import traverse_util

    pieces, half = step_dir / "params_npy", step_dir / "params.tmp"
    if not pieces.exists():
        return
    flat = {(*entry["path"], "value"): np.load(pieces / entry["file"])
            for entry in json.loads((pieces / "index.json").read_text())}
    with ocp.PyTreeCheckpointer() as checkpointer:
        checkpointer.save(half.resolve(), {"params": traverse_util.unflatten_dict(flat)}, force=True)
    half.rename(step_dir / "params")
    shutil.rmtree(pieces)


if __name__ == "__main__":
    os.environ.setdefault("JAX_PLATFORMS", "cpu")
    convert(pathlib.Path(sys.argv[1]).resolve())
