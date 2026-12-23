"""norm_stats.py gives what OpenPI's own compute_norm_stats.py gives, without decoding a video.

Needs a converted dataset: KAIVURI_DATASET=NAME (skipped without one).
"""

import json
import os
import pathlib
import subprocess
import sys

import numpy as np
import pytest

HERE = pathlib.Path(__file__).resolve().parent.parent
OPENPI = HERE.parent / "third_party/openpi"


@pytest.mark.skipif("KAIVURI_DATASET" not in os.environ, reason="KAIVURI_DATASET is not set")
def test_same_as_openpi(tmp_path):
    name = "pi05_excavator_rtc"
    mine = tmp_path / "mine"
    code = ("import pathlib, runpy, sys; sys.path.insert(0, {here!r}); import spark_env, config; config.register();"
            "import dataclasses; from openpi.training import config as c; get = c.get_config;"
            "c.get_config = lambda n: dataclasses.replace(get(n), assets_base_dir={out!r});"
            "sys.argv = ['x', '--config-name', {name!r}]; runpy.run_path({script!r}, run_name='__main__')")
    for script, out in ((HERE / "norm_stats.py", mine), (OPENPI / "scripts/compute_norm_stats.py", tmp_path / "stock")):
        done = subprocess.run([sys.executable, "-c", code.format(here=str(HERE), out=str(out), name=name, script=str(script))],
                              capture_output=True, text=True, env={**os.environ, "JAX_PLATFORMS": "cpu"})
        assert done.returncode == 0, done.stderr[-2000:]
    a, b = (json.loads(next(d.rglob("norm_stats.json")).read_text())["norm_stats"] for d in (mine, tmp_path / "stock"))
    assert a.keys() == b.keys() == {"state", "actions"}
    for key in a:
        for stat in a[key]:
            np.testing.assert_allclose(a[key][stat], b[key][stat], rtol=1e-5, atol=1e-5, err_msg=f"{key} {stat}")
