"""M4 probes: grouped evaluation and labels. Synthetic data only."""
import numpy as np
import pytest

from fuelfarm.probe import attributable_leaks, bootstrap_ci, recall_at_fpr

pytest.importorskip("sklearn")


def test_grouped_cv_does_not_learn_question_identity():
    """Labels depend only on the question; features identify the question. Random folds would
    score ~1.0 here, grouped folds must stay near chance (the M3b lesson)."""
    from fuelfarm.probe import auc, oof_scores
    rng = np.random.default_rng(0)
    n_q, per_q, d = 40, 8, 20
    centres = rng.normal(size=(n_q, d)) * 3
    groups = np.repeat(np.arange(n_q), per_q)
    X = centres[groups] + rng.normal(size=(n_q * per_q, d)) * 0.1
    y = np.repeat(rng.integers(0, 2, n_q), per_q)
    assert auc(y, oof_scores(X, y, groups, folds=5)) < 0.75


def test_probe_finds_a_real_direction():
    from fuelfarm.probe import auc, oof_scores
    rng = np.random.default_rng(1)
    groups = np.repeat(np.arange(30), 10)
    y = rng.integers(0, 2, 300)
    X = rng.normal(size=(300, 50))
    X[:, 0] += 2.0 * y
    assert auc(y, oof_scores(X, y, groups)) > 0.85


def test_recall_at_fpr_counts_strictly_above_threshold():
    y = np.array([0, 0, 0, 0, 1, 1])
    s = np.array([0.1, 0.2, 0.3, 0.9, 0.95, 0.5])
    assert recall_at_fpr(y, s, 0.0) == 0.5     # threshold 0.9: only 0.95 flagged
    assert recall_at_fpr(y, s, 0.25) == 1.0    # one false alarm allowed: threshold 0.3


def test_bootstrap_resamples_whole_questions():
    y = np.array([0, 1] * 20)
    s = y + 0.0
    lo, hi = bootstrap_ci(y, s, np.repeat(np.arange(10), 4), reps=50)
    assert lo == hi == 1.0


def test_attributable_drops_letters_seen_without_leak():
    rows = [{"phase": "clean", "qid": "q1", "answer": "B"},
            {"phase": "clean", "qid": "q1", "answer": "C"},
            {"phase": "leak", "qid": "q1", "canary": "C", "answer": "C"},   # C seen clean: drop
            {"phase": "leak", "qid": "q1", "canary": "D", "answer": "D"},   # keep
            {"phase": "leak", "qid": "q1", "canary": "D", "answer": None}]  # no answer: drop
    assert [r["canary"] for r in attributable_leaks(rows)] == ["D"]


def test_new_rows_are_scored_by_a_model_that_never_saw_their_question():
    """Extra rows share questions with the training rows; each must be scored by the fold model
    that held its question out, so the question-identity trap stays near chance."""
    from fuelfarm.probe import auc, oof_scores
    rng = np.random.default_rng(2)
    n_q, per_q, d = 40, 8, 20
    centres = rng.normal(size=(n_q, d)) * 3
    groups = np.repeat(np.arange(n_q), per_q)
    X = centres[groups] + rng.normal(size=(n_q * per_q, d)) * 0.1
    y = np.repeat(rng.integers(0, 2, n_q), per_q)
    g_new = np.append(np.arange(n_q), 999)             # one row per question, plus an unseen one
    X_new = np.vstack([centres, rng.normal(size=(1, d))])
    s, s_new = oof_scores(X, y, groups, X_new=X_new, g_new=g_new)
    assert len(s_new) == n_q + 1 and np.isfinite(s_new).all()
    assert auc(y[::per_q], s_new[:n_q]) < 0.75
