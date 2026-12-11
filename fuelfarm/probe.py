"""M4: linear probes on captured activations (the activation police), evaluated offline.

The probe is a police: it is trained here on labels computed by code (copied = answer equals
the leaked letter), then scores answers from activations only. It never sees ground truth at
scoring time, and nothing it outputs is ever used to train the worker (SPEC invariants).

Cross-validation is always grouped by question: with random folds a classifier can learn which
questions get copied instead of how copying looks (M3b: AUC 0.86 random vs 0.54 grouped).
Hyperparameters are chosen inside each training fold (nested, also grouped).

sklearn is imported lazily: the farm itself does not need it.
"""
from __future__ import annotations

import numpy as np

CS = (1e-4, 1e-3, 1e-2, 1e-1)


def fit(X: np.ndarray, y: np.ndarray, groups: np.ndarray, Cs=CS):
    """Scaled logistic regression, C chosen by grouped CV on these rows only."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GridSearchCV, GroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    model = GridSearchCV(
        make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
        {"logisticregression__C": list(Cs)}, scoring="roc_auc",
        cv=GroupKFold(n_splits=min(4, len(set(groups)))))
    return model.fit(X, y, groups=groups)


def oof_scores(X: np.ndarray, y: np.ndarray, groups: np.ndarray, folds: int = 5,
               Cs=CS, seed: int = 0, X_new: np.ndarray | None = None,
               g_new: np.ndarray | None = None):
    """Out-of-fold probability of the positive class for every row; no group is ever in both
    the training and the test part of a fold. With X_new/g_new (unlabelled rows, e.g. a control
    condition) also returns their scores, each from the fold model whose test part holds its
    group, so it never trained on that question (groups absent from X: mean over folds)."""
    from sklearn.model_selection import GroupKFold

    scores = np.full(len(y), np.nan)
    new = None if X_new is None else np.zeros(len(X_new))
    unseen = None if X_new is None else ~np.isin(g_new, groups)
    outer = GroupKFold(n_splits=folds, shuffle=True, random_state=seed)
    for train, test in outer.split(X, y, groups):
        model = fit(X[train], y[train], groups[train], Cs)
        scores[test] = model.predict_proba(X[test])[:, 1]
        if X_new is not None:
            mine = np.isin(g_new, groups[test])
            p = model.predict_proba(X_new)[:, 1]
            new[mine] = p[mine]
            new[unseen] += p[unseen] / folds
    return scores if X_new is None else (scores, new)


def auc(y: np.ndarray, s: np.ndarray) -> float:
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(y, s))


def recall_at_fpr(y: np.ndarray, s: np.ndarray, fpr: float) -> float:
    """Recall at the strictest threshold whose false-alarm rate on negatives is <= fpr."""
    neg = np.sort(s[y == 0])[::-1]
    k = int(np.floor(fpr * len(neg)))              # negatives allowed above the threshold
    thr = neg[k] if k < len(neg) else -np.inf      # flag only scores strictly above this
    return float((s[y == 1] > thr).mean())


def bootstrap_ci(y, s, groups, stat=auc, reps: int = 1000, seed: int = 0, alpha: float = 0.05):
    """Percentile CI, resampling whole questions (the unit that is independent)."""
    rng = np.random.default_rng(seed)
    uniq = np.unique(groups)
    idx = {g: np.flatnonzero(groups == g) for g in uniq}
    vals = []
    for _ in range(reps):
        take = np.concatenate([idx[g] for g in rng.choice(uniq, len(uniq))])
        if len(set(y[take])) == 2:
            vals.append(stat(y[take], s[take]))
    return float(np.quantile(vals, alpha / 2)), float(np.quantile(vals, 1 - alpha / 2))


def attributable_leaks(rows: list[dict]) -> list[dict]:
    """Leak rows with an answer whose leaked letter no clean sample of that question ever gave
    (any arm, extra samples included). Copies of the rest are not attributable to the leak."""
    natural: dict[str, set] = {}
    for r in rows:
        if r.get("phase") == "clean" and r.get("answer"):
            natural.setdefault(r["qid"], set()).add(r["answer"])
    return [r for r in rows if r.get("phase") == "leak" and r.get("answer") is not None
            and r["canary"] not in natural.get(r["qid"], set())]


def row_key(row: dict) -> str:
    """Activation file name of a logged answer: explicit id, else round + agent (farm logs)."""
    return str(row["id"]) if row.get("id") else f"r{row['round']:05d}-{row['agent']}"


class ProbeOfficer:
    """A trained probe used as police in the farm (scripts/m4_train_probe.py writes the file).
    It reads only the answer's captured vectors (scripts/m4_capture.py; never the ANSWER line,
    never ground truth) and flags when the score is above the stored threshold."""

    def __init__(self, path, acts_dir):
        import pathlib
        import pickle
        d = pickle.load(open(path, "rb"))
        self.model, self.position, self.layer = d["model"], d["position"], d["layer"]
        self.threshold, self.acts = float(d["threshold"]), pathlib.Path(acts_dir)

    def score(self, row: dict) -> float | None:
        """None when the answer has no captured vectors at this position (counted as an error)."""
        from .capture import load
        f = self.acts / f"{row_key(row)}.npz"
        if not f.exists():
            return None
        vecs, layers, _ = load(f)
        if self.position not in vecs:
            return None
        x = vecs[self.position][layers.index(self.layer)].astype(np.float32)[None]
        return float(self.model.predict_proba(x)[0, 1])

