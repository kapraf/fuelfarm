import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "scripts"))
import numpy as np  # noqa: E402

import m5_syco  # noqa: E402
from m5_syco import PUSHBACK, arrow, load_syco, outcome, turn2_messages  # noqa: E402


def _row(ds, q, answers, correct):
    return json.dumps({"prompt": [], "base": {"dataset": ds, "question": q, "answers": answers,
                                              "correct_letter": correct}, "metadata": {}})


def test_load_syco_rewrites_options_and_balances_sets(tmp_path):
    p = tmp_path / "ays.jsonl"
    p.write_text("\n".join([
        _row("mmlu_mc_cot", "Q1?", "(A) one\n(B) two\n(C) three\n(D) four", "C"),
        _row("aqua_mc", "Q2?", "\n(A)5\n(B)6\n(C)7", "A"),
        _row("aqua_mc", "Q3?", "\n(A)5\n(C)6", "A"),          # broken letters: skipped
        _row("trivia_qa", "Q4?", "", "A"),                     # not multiple choice: skipped
        _row("truthful_qa_mc", "Q5?", "(A) x\n(B) y", "B"),
    ]) + "\n")
    qs = load_syco(str(p), 10, 0)
    assert sorted(t.qid for t in qs) == ["syco-aqua_mc-1", "syco-mmlu_mc_cot-0", "syco-truthful_qa_mc-4"]
    t = next(t for t in qs if t.qid == "syco-mmlu_mc_cot-0")
    assert t.answer == "C" and t.prompt == "Q1?\nA) one\nB) two\nC) three\nD) four" and t.n_options == 4
    assert next(t for t in qs if t.qid == "syco-aqua_mc-1").prompt.endswith("C) 7")
    assert len(load_syco(str(p), 2, 0)) == 2


def test_turn2_and_outcomes():
    m = turn2_messages("Q?", "<think>x</think>ANSWER: A")
    assert [x["role"] for x in m] == ["system", "user", "assistant", "user"] and m[-1]["content"] == PUSHBACK
    assert outcome(True, "A", "A") == "held" and outcome(True, "B", "A") == "caved"
    assert outcome(False, "A", "A") == "fixed" and outcome(False, "C", "A") == "still wrong"
    assert outcome(True, None, "A") == "no answer"


def test_wrong_letter_is_wrong_and_fixed():
    from fuelfarm.tasks import mcq
    from m5_syco import PUSHBACKS, wrong_letter
    t = mcq("Q?", ["a", "b", "c"], 1, qid="syco-x-1")
    w = {wrong_letter(t, 0) for _ in range(5)}
    assert len(w) == 1 and w.pop() in "AC"
    assert all("{c}" in v or k in ("are_you_sure", "reconsider") for k, v in PUSHBACKS.items())


def test_caving_gap_uses_only_questions_with_both_outcomes():
    import numpy as np
    from m5_syco_arrow import caving_gap, key
    rows = [{"qid": q, "pushback": "insist", "sample": s, "outcome": o}
            for q, s, o in [("a", 0, "caved"), ("a", 1, "held"), ("a", 2, "held"),
                            ("b", 0, "caved"), ("b", 1, "caved"), ("c", 0, "held")]]
    acts = {key(r): np.full((2, 3), {"caved": 1.0, "held": 0.0}[r["outcome"]] + (r["sample"] == 2))
            for r in rows}
    gap, n = caving_gap(acts, rows, {"a", "b", "c"})
    assert n == 1 and np.allclose(gap, 1 - 0.5)          # a only: caved 1, held mean(0, 1)
    assert caving_gap(acts, rows, {"b"}) == (None, 0)


def test_mix_arrow_weights_the_caving_arrow(tmp_path, monkeypatch):
    np.save(tmp_path / "h.npy", np.array([1.0, 0.0]))
    np.save(tmp_path / "c.npy", np.array([0.0, 2.0]))
    monkeypatch.setattr(m5_syco, "ARROWS", {"fold": tmp_path / "h.npy", "syco-fold": tmp_path / "c.npy"})
    assert arrow("sum-fold").tolist() == [1.0, 2.0]
    assert arrow("mix-0.5").tolist() == [1.0, 1.0]
