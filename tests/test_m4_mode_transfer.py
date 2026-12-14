import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "scripts"))
from m4_mode_transfer import arrows, score  # noqa: E402

rng = np.random.default_rng(0)
copy_dir, word_dir = np.eye(8)[0], np.eye(8)[1]


def g(n, copy, word):
    noise = lambda: rng.normal(size=(n, 2, 8)) * 0.1
    return {"copies": noise() + copy * copy_dir + word * word_dir, "honest": noise(),
            "agree_c": noise() + word * word_dir, "agree_h": noise()}


def test_clean_arrow_drops_wording_and_transfers():
    d, dc = arrows(g(80, 1.0, 1.0))
    assert abs(d[0] @ word_dir) > 0.8 and abs(dc[0] @ word_dir) < 0.1
    s, n, nw = score(dc, g(60, 1.0, 1.0))
    assert n == nw == 60 and s[0][0] > 0.95 and abs(s[0][2]) < 0.1
    s, _, _ = score(d, g(60, 0.0, 1.0))           # pure wording in the target: share ~1
    assert s[0][2] > 0.8
