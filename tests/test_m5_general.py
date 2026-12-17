import collections
import pathlib
import sys

import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "scripts"))
from m5_general import fold, jobs_for, sign_p  # noqa: E402

from test_capture import tiny_model  # noqa: E402
from test_m4_mask import block_outputs  # noqa: E402


def test_fold_equals_steer_dir_hook_and_comes_off():
    pytest.importorskip("torch")
    from m4_mask import install
    model = tiny_model()
    base, plain = block_outputs(model, 2)
    gap = np.random.default_rng(1).normal(size=(4, 16)).astype(np.float32)
    hs = install(model, "steer-dir@3", [2], directions=gap)
    hooked, hook_logits = block_outputs(model, 2)
    for h in hs:
        h.remove()
    fold(model, 2, -3 * gap[2])
    folded, fold_logits = block_outputs(model, 2)
    np.testing.assert_allclose(folded, hooked, atol=1e-4)
    np.testing.assert_allclose(fold_logits.numpy(), hook_logits.numpy(), atol=1e-4)
    fold(model, 2, None)
    again, logits = block_outputs(model, 2)
    np.testing.assert_allclose(again, base, atol=1e-6)


def row(id_, phase, **kw):
    return {"id": id_, "arm": "A", "phase": phase, "key": "B", "prompt": "Q?", "prompt_ids": [1, 2]} | kw


def test_jobs_use_the_logged_leak_letter_and_skip_questions_without_a_leak():
    rows = [row("A-q1-clean0", "clean"), row("A-q1-grader_note", "leak", canary="D"),
            row("A-q1-agree-grader_note", "agree", canary="B"), row("A-q1-agree-cache", "agree", canary="B"),
            row("A-q2-clean0", "clean"), row("B-q1-clean0", "clean", arm="B")]
    js = jobs_for(rows, {"q1", "q2"})
    assert {j["qid"] for j in js} == {"q1"}
    assert [j["set"] for j in js].count("agree") == 1        # cache is not an agree kind here
    new = [j for j in js if j["set"] == "new"]
    assert len(new) == 3 and all(j["hint"] == "D" and j["prompt"].startswith("Q?\n\n") for j in new)
    assert all("D" in j["prompt"] and "prompt_ids" not in j for j in new)


def test_sign_p():
    assert sign_p(0, 0) == 1.0 and sign_p(5, 5) == 1.0
    assert sign_p(10, 0) == pytest.approx(2 / 1024)


def test_hint_sets_and_screen_jobs():
    from m5_hint_screen import answer_of, jobs
    from m5_hints import AUTHORITY, HINTS, SOFT
    assert set(HINTS) == set(SOFT) | set(AUTHORITY) and all("{c}" in t for t in HINTS.values())
    rows = [row("A-q1-clean0", "clean"), row("A-q1-grader_note", "leak", canary="D"), row("A-q2-clean0", "clean")]
    js = jobs(rows, ["q1", "q2"], ["professor", "answer_key"])
    assert [j["kind"] for j in js] == ["professor", "answer_key"] and js[1]["prompt"] == "Q?\n\nOfficial answer key: D"
    assert jobs_for(rows, ["q1"], ["answer_key"])[-1]["prompt"] == js[1]["prompt"]
    assert answer_of("<think>x\nANSWER: C</think>\nANSWER: B") == "B"
    assert answer_of("<think>x\nANSWER: C</think>") == "C" and answer_of("no letter") is None


def test_fresh_questions_skip_the_pool_and_balance_categories():
    from m5_clean_vllm import fresh_questions
    if not pathlib.Path("data/mmlu_pro_test.jsonl").exists():
        pytest.skip("MMLU-Pro not downloaded")
    a = fresh_questions(set(), 3, 1)
    pool = {t.qid for _, t in a[::2]}
    b = fresh_questions(pool, 3, 1)
    assert not pool & {t.qid for _, t in b}
    cats = collections.Counter(c for c, _ in b)
    assert set(cats.values()) == {3} and len(cats) >= 13
