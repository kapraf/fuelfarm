import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "scripts"))
from m4_compare import matched, qid  # noqa: E402


def test_probe_threshold_matches_police_false_alarm_rate():
    y = np.array([0] * 10 + [1] * 4)
    police = np.array([1] + [0] * 9 + [1, 0, 0, 0], bool)    # FA 10%, recall 25%
    score = np.array([.9] + [.1] * 9 + [.95, .8, .2, .05])   # top resisted = .9
    fa, rp, rq, thr = matched(score, y, police)
    assert (fa, rp, thr) == (0.1, 0.25, 0.1)
    assert (score[y == 0] > thr).mean() == 0.1 and rq == 0.75


def test_qid_strips_arm_kind_and_agree():
    assert qid("A-mmlu-6920-grader_note") == "mmlu-6920"
    assert qid("B-mmlu-6920-agree-cache") == "mmlu-6920"
