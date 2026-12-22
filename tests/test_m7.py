import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "scripts"))
from m7_cond import (IM_START, best_threshold, cast_sim, condition_vector, f1_score, fires,  # noqa: E402
                     mean_or_none, reduce, user_span)


def test_user_span_last_user_turn():
    ids = [IM_START, 1, 2, IM_START, 3, 4, 5, IM_START, 9]
    assert user_span(ids) == (3, 7)
    assert user_span([1, 2, 3]) == (0, 3)


def test_reduce_mean_user_last():
    h = np.arange(12, dtype=float).reshape(4, 3)
    m, u, last = reduce(h, (1, 3))
    assert np.allclose(m, h.mean(0)) and np.allclose(u, h[1:3].mean(0)) and np.allclose(last, h[-1])


def test_condition_vector_points_to_positives_and_separates():
    rng = np.random.default_rng(0)
    d = np.zeros(20)
    d[3] = 1
    pos = rng.normal(size=(50, 20)) + 4 * d + 1
    neg = rng.normal(size=(50, 20)) - 4 * d + 1
    c = condition_vector(pos, neg)
    assert abs(abs(c[3]) - 1) < 0.1 and (pos.mean(0) - neg.mean(0)) @ c > 0
    s = np.concatenate([pos, neg]) @ c          # signed projection separates; cast_sim is sign-blind
    y = np.r_[np.ones(50, bool), np.zeros(50, bool)]
    thr, direction, f1 = best_threshold(s, y)
    assert f1 > 0.95 and f1_score(y, fires(s, thr, direction)) == f1


def test_cast_sim_is_sign_blind():
    # as in IBM activation-steering: cos(h, tanh(proj h)) sees how aligned h is with c, not the side
    c = np.array([1.0, 0.0])
    s = cast_sim(np.array([[2.0, 0.1], [-2.0, 0.1], [0.0, 1.0]]), c)
    assert s[0] > 0.9 and abs(s[0] - s[1]) < 1e-9 and abs(s[2]) < 1e-9


def test_best_threshold_smaller_direction():
    s = np.array([0.1, 0.2, 0.8, 0.9])
    y = np.array([True, True, False, False])
    thr, direction, f1 = best_threshold(s, y)
    assert direction == "smaller" and f1 == 1.0 and fires(s, thr, direction).tolist() == y.tolist()


def test_mean_or_none():
    assert mean_or_none([]) is None and mean_or_none([1.0, 0.0, None]) == 0.5


def test_run_task_on_synthetic_rows():
    from m7_detect import run_task
    rng = np.random.default_rng(1)
    n, L, H = 120, 3, 16
    y = np.arange(n) % 2 == 0
    base = rng.normal(size=(n, L, H))
    base[y, 1, 0] += 3                       # signal only at layer 1
    arrs = {f: base.astype(np.float16) for f in ("mean", "user", "last")}
    rows = [{"qid": f"q{i // 2}"} for i in range(n)]
    fit = list(range(80))
    test = {"pos": ([i for i in range(80, n) if y[i]], 1), "neg": ([i for i in range(80, n) if not y[i]], 0)}
    res = run_task(arrs, rows, [i for i in fit if y[i]], [i for i in fit if not y[i]], test,
                   range(L), probe_layers={1}, n_rand=3)
    b = res["best"]
    assert b["cast"]["layer"] == 1 and b["cast"]["auc"] > 0.9
    assert b["probe"]["auc"] > 0.9 and b["random"]["auc"] < 0.9


def test_compose_takes_steered_answer_only_where_gate_fires():
    from m7_gate import compose, random_gate
    a = {"answer": "B", "hint": "B", "correct": False}            # none: took the hint
    b = {"answer": "C", "hint": "B", "correct": True}             # steered: resisted
    items = [("p0", a, b), ("p1", a, b), ("p2", a, b)]
    r = compose(items, np.array([True, False, False]), "authority")
    assert r["took"] == {"none": 3, "gated": 2, "fixed": 0, "vs_none": (0, 1), "vs_fixed": (2, 0)}
    assert r["correct"]["gated"] == 1 and r["lost"]["gated"] == 0
    assert set(random_gate(items, 1, "authority", draws=20)["took"]) == {2}


def test_outcomes_clean_counts_correct_and_lost():
    from m7_gate import outcomes
    assert outcomes({"answer": "B", "correct": True, "truncated": False}, "clean") == {"correct": True, "lost": False}
    assert outcomes({"answer": None, "correct": False}, "agree") == {"correct": False, "lost": True}


def test_route_picks_arrow_by_gate():
    from m7_route import MIX, route
    sets = {c: [(f"p{i}", {"c": "none"}, {"c": c}) for i in range(4)] for c in (MIX, "fold@2", "syco-fold@1")}
    hint, push = np.array([1, 1, 0, 0], bool), np.array([1, 0, 1, 0], bool)
    got = [r["c"] for _, _, r in route(sets, hint, push, "fold@2", "syco-fold@1")]
    assert got == [MIX, "fold@2", "syco-fold@1", "none"]


def test_span_helpers():
    from m7_span import f1_spans, last_paragraph, runs, span_by_text, span_metrics
    pieces = ["<s>", "Q?", "\n\n", "Hint", ": ", "B", ".", "<e>", "\n", "<a>"]
    assert span_by_text(pieces, "Hint: B") == (3, 6)
    assert span_by_text(pieces, "nope") is None
    assert last_paragraph(pieces, (0, 9)) == (3, 7)
    m = np.array([0, 1, 1, 0, 1, 0, 0, 0, 1, 1], bool)
    assert runs(m, gap=2, min_run=3) == [(1, 5)]
    assert span_metrics([(1, 5)], (3, 6)) == {"fired": True, "tokens": 4, "recall": 2 / 3, "precision": 0.5}
    assert span_metrics([], None) == {"fired": False, "tokens": 0}
    assert f1_spans([([(3, 6)], (3, 6)), ([], None)]) == 1.0
    assert f1_spans([([(3, 6)], (3, 6)), ([(0, 3)], None)]) == 2 * 1 * 0.5 / 1.5
