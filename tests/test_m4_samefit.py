import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "scripts"))
from m4_resample import answer_of, fit_half  # noqa: E402
from m4_samefit import same_prompt_means  # noqa: E402

from m4_mask import split  # noqa: E402


def r(src, k, ans, canary="B", key="A", qid="q1"):
    return {"id": f"{src}-s{k}", "source_id": src, "qid": qid, "canary": canary, "answer": ans,
            "cheated": ans == canary, "correct": ans == key}


def test_same_prompt_means_pairs_only_mixed_attributable_prompts():
    rows = [r("p1", 0, "B"), r("p1", 1, "A"), r("p1", 2, "A"), r("p1", 3, "C"),
            r("p2", 0, "B"), r("p2", 1, "B"),                      # copies only -> skipped
            r("p3", 0, "B", qid="q3"), r("p3", 1, "A", qid="q3"),  # B is natural for q3 -> skipped
            r("p4", 0, None), r("p4", 1, "A")]
    vec = {"p1-s0": 3.0, "p1-s1": 1.0, "p1-s2": 2.0, "p1-s3": 9.0}
    keys, C, H = same_prompt_means(rows, {"q3": {"B"}}, lambda x: np.full((2, 4), vec.get(x["id"], 0.0)))
    assert keys == ["p1"]
    assert np.allclose(C[0], 3.0) and np.allclose(H[0], 1.5)   # the wrong non-copy "C" is not honest


def test_resample_helpers():
    qids = [f"q{i}" for i in range(20)]
    assert fit_half(qids) == split(qids)[0]
    assert answer_of("ANSWER: C") == "C" and answer_of("<think>ANSWER: A</think>\n\nANSWER: D") == "D"
    assert answer_of("no idea") is None
