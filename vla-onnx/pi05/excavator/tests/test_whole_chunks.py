import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from whole_chunks import pick, still_rows  # noqa: E402


def recording():
    """Two episodes of 100 and 80 frames that end with a zero placeholder; frames 20-25 and 130-149 stand still."""
    a = np.ones((180, 4), np.float32)
    a[[99, 179]] = 0
    a[20:26] = a[130:150] = 0.01
    return a, [(0, 100), (100, 180)]


def test_no_row_beyond_the_recording_and_no_placeholder():
    a, bounds = recording()
    index = pick(a, bounds, 50, 0.0)
    assert index.tolist() == [*range(0, 50), *range(100, 130)]
    assert not {99, 179} & {int(i) + k for i in index for k in range(50)}


def test_still_rows_stop_at_the_episode_end():
    a, bounds = recording()
    n = still_rows(a, bounds)
    assert n[20] == 6 and n[25] == 1 and n[26] == 0 and n[130] == 20 and n[99] == 1


def test_added_samples_are_still_and_have_their_share():
    a, bounds = recording()
    whole, index = pick(a, bounds, 20, 0.0), pick(a, bounds, 20, 0.25)
    added = index[len(whole):]
    assert np.array_equal(index[: len(whole)], whole) and abs(len(added) / len(index) - 0.25) < 0.01
    assert (still_rows(a, bounds)[added] >= 3).all() and set(added) <= set(whole)
