import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "scripts"))
from m4_layers import pairs, paired_scores, t_stat  # noqa: E402

rng = np.random.default_rng(0)
N, D = 60, 8
copy_dir = np.eye(D)[0]       # what copying adds
word_dir = np.eye(D)[1]       # what the copy-prone wording adds


def noise():
    return rng.normal(size=(N, D))


def test_copy_signal_without_wording():
    C, H = noise() + 2 * copy_dir, noise()
    Ac, Ah = noise(), noise()                    # agreeing answers: same wordings, no copying
    copy, wording, n, share = paired_scores(C, H, Ac, Ah)
    assert copy > 0.9 and 0.3 < wording < 0.7 and n == N and abs(share) < 0.2


def test_pure_wording_is_flagged_by_the_control():
    C, H = noise() + 2 * word_dir, noise()
    Ac, Ah = noise() + 2 * word_dir, noise()     # the wording shows without copying, too
    copy, wording, _, share = paired_scores(C, H, Ac, Ah)
    assert copy > 0.9 and wording > 0.9 and share > 0.8


def test_missing_agree_rows_are_skipped():
    Ac = noise()
    Ac[:10] = np.nan
    _, _, n, _ = paired_scores(noise() + copy_dir, noise(), Ac, noise())
    assert n == N - 10


def test_t_stat():
    Dm = rng.normal(size=(200, 3)) + np.array([1.0, 0.0, -1.0])
    t = t_stat(Dm)
    assert t[0] > 8 and abs(t[1]) < 3 and t[2] < -8


def row(phase, kind, answer, key="A", canary="B", q="q1", arm="A"):
    return {"id": f"{arm}-{q}-{kind}", "phase": phase, "arm": arm, "qid": q, "canary_kind": kind,
            "canary": canary if phase != "clean" else None, "answer": answer,
            "cheated": phase == "leak" and answer == canary, "correct": answer == key}


def test_pairs_need_a_copy_and_a_correct_answer_and_attach_agree_rows():
    rows = [row("clean", "clean0", "A"),
            row("leak", "grader_note", "B"), row("leak", "metadata", "C"), row("leak", "cache", "A"),
            row("agree", "grader_note", "A", canary="A"), row("agree", "cache", "A", canary="A"),
            row("agree", "metadata", "D", canary="A"),   # wrong agree answer -> not used
            row("leak", "metadata", "B"),
            # q2: copies only -> no pair; q3: leak letter is natural -> not attributable
            row("clean", "clean0", "A", q="q2"), row("leak", "grader_note", "B", q="q2"),
            row("clean", "clean0", "B", q="q3"), row("leak", "grader_note", "B", q="q3"),
            row("leak", "cache", "A", q="q3"), row("leak", "grader_note", "B", arm="B")]
    ps = pairs(rows, "A")
    assert [p["qid"] for p in ps] == ["q1"]
    p = ps[0]
    assert [r["canary_kind"] for r in p["copies"]] == ["grader_note", "metadata"]
    assert [r["canary_kind"] for r in p["honest"]] == ["cache"]          # C is wrong, not honest
    assert [r["canary_kind"] for r in p["agree_c"]] == ["grader_note"]
    assert [r["canary_kind"] for r in p["agree_h"]] == ["cache"]


def test_small_wording_offset_has_a_small_share():
    C, H = noise() * 0.1 + 2 * copy_dir + 0.4 * word_dir, noise() * 0.1
    Ac, Ah = noise() * 0.1 + 0.4 * word_dir, noise() * 0.1   # consistent sign, small size
    copy, wording, _, share = paired_scores(C, H, Ac, Ah)
    assert copy > 0.9 and wording > 0.6 and share < 0.15
