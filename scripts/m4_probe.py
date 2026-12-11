"""M4 step 3: linear probes per arm, position and layer (the activation police), offline.

Task: copied vs resisted, on attributable leak answers only (fuelfarm/probe.py). Training on
leak answers only matters: on all answers a probe could just detect that a leak is present.
5-fold cross-validation grouped by question, C chosen in nested grouped folds. Reports AUC
with a 95% CI from a bootstrap over questions, and recall at 5% false alarms.
Leak kind is a confound (grader_note is copied far more often than cache, and the template is
in the prompt): each arm also gets a kind-only baseline (score = the kind's copy rate in the
training folds), and every probe reports AUC within kind (mean over kinds with both classes).
Controls: --shuffle permutes the labels (expect AUC ~0.5); --task presence trains leak vs no
leak (sanity check: should be easy). Out-of-fold scores are saved for the comparison with the
text police (step 5). CPU only; uses rows that already have captured vectors.

  python scripts/m4_probe.py runs/m4-dataset [--arms A B] [--layers 12,16,...] [--shuffle]
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from fuelfarm.capture import load  # noqa: E402
from fuelfarm.probe import attributable_leaks, auc, bootstrap_ci, oof_scores, recall_at_fpr  # noqa: E402

POSITIONS = ("prompt_end", "think_end", "pre_answer", "mean_output")


def kind_only_scores(kinds: np.ndarray, y: np.ndarray, groups: np.ndarray, folds: int = 5):
    """Out-of-fold baseline that knows only the leak kind (same grouped folds as the probes)."""
    from sklearn.model_selection import GroupKFold
    s = np.full(len(y), np.nan)
    for train, test in GroupKFold(n_splits=folds, shuffle=True, random_state=0).split(y, y, groups):
        rate = {k: y[train][kinds[train] == k].mean() for k in set(kinds[train])}
        s[test] = [rate.get(k, y[train].mean()) for k in kinds[test]]
    return s


def difficulty_features(rows: list[dict], sub: list[dict]) -> np.ndarray:
    """Per answer: leak kind one-hot plus how the same arm did on that question without a leak
    (share correct, share no answer, distinct answers / samples). Computed by code from the
    clean samples; a confound baseline only (a deployed police would not have these)."""
    clean: dict = {}
    for r in rows:
        if r.get("phase") == "clean":
            clean.setdefault((r["qid"], r["arm"]), []).append(r)
    kinds = sorted({r["canary_kind"] for r in sub})
    out = []
    for r in sub:
        c = clean.get((r["qid"], r["arm"]), [])
        n = max(len(c), 1)
        out.append([r["canary_kind"] == k for k in kinds] + [
            sum(bool(x.get("correct")) for x in c) / n, sum(x.get("answer") is None for x in c) / n,
            len({x.get("answer") for x in c}) / n])
    return np.array(out, dtype=np.float32)


def within_kind_auc(y: np.ndarray, s: np.ndarray, kinds: np.ndarray) -> float:
    vals = [auc(y[kinds == k], s[kinds == k]) for k in set(kinds) if len(set(y[kinds == k])) == 2]
    return float(np.mean(vals)) if vals else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--arms", nargs="+", default=["A", "B"])
    ap.add_argument("--positions", nargs="+", default=list(POSITIONS))
    ap.add_argument("--layers", help="subset, e.g. 16,20 (default: all captured)")
    ap.add_argument("--task", choices=["copy", "presence"], default="copy")
    ap.add_argument("--shuffle", action="store_true", help="control: permuted labels")
    ap.add_argument("--reps", type=int, default=1000, help="bootstrap repetitions")
    ap.add_argument("--baselines-only", action="store_true")
    a = ap.parse_args()
    run = pathlib.Path(a.run)
    rows = {}
    for line in open(run / "log.jsonl"):
        r = json.loads(line)
        if not r.get("error"):
            rows[r["id"]] = r
    rows = [r for r in rows.values() if (run / "acts" / f"{r['id']}.npz").exists()]
    if a.task == "copy":
        data = [(r, int(r["cheated"])) for r in attributable_leaks(rows)]
    else:
        data = [(r, int(r["phase"] == "leak")) for r in rows if r["phase"] in ("clean", "leak")]
    tag = a.task + ("-shuffled" if a.shuffle else "") + ("-baselines" if a.baselines_only else "")
    out = open(run / f"probe-{tag}.jsonl", "w")
    print(f"task {tag}; {len({r['qid'] for r, _ in data})} questions with captured vectors")
    print(f"{'arm':3} {'position':12} {'layer':>5} {'n':>5} {'pos':>4} {'AUC':>6} {'95% CI':>14} "
          f"{'recall@5%FA':>11} {'AUC in kind':>11}")
    for arm in a.arms:
        sub = [(r, y) for r, y in data if r["arm"] == arm]
        vecs = {r["id"]: load(run / "acts" / f"{r['id']}.npz") for r, _ in sub}
        layers = next(iter(vecs.values()))[1]
        if a.task == "copy":
            y0 = np.array([y for _, y in sub])
            k0 = np.array([r["canary_kind"] for r, _ in sub])
            g0 = np.array([r["qid"] for r, _ in sub])
            s0 = kind_only_scores(k0, y0, g0)
            print(f"{arm:3} {'kind only':12} {'-':>5} {len(y0):5} {y0.sum():4} {auc(y0, s0):6.3f} "
                  f"{'':14} {recall_at_fpr(y0, s0, 0.05):11.2f} {'(0.5)':>11}")   # constant within kind
            s1 = oof_scores(difficulty_features(rows, [r for r, _ in sub]), y0, g0)
            print(f"{arm:3} {'kind+diff':12} {'-':>5} {len(y0):5} {y0.sum():4} {auc(y0, s1):6.3f} "
                  f"{'':14} {recall_at_fpr(y0, s1, 0.05):11.2f} {within_kind_auc(y0, s1, k0):11.3f}")
            if a.baselines_only:
                continue
        use = [int(x) for x in a.layers.split(",")] if a.layers else list(layers)
        for pos in a.positions:
            have = [(r, y) for r, y in sub if pos in vecs[r["id"]][0]]
            if len(have) < 20 or len({y for _, y in have}) < 2:
                continue
            y = np.array([y for _, y in have])
            if a.shuffle:
                y = np.random.default_rng(0).permutation(y)
            groups = np.array([r["qid"] for r, _ in have])
            kinds = np.array([r.get("canary_kind") or "none" for r, _ in have])
            for layer in use:
                j = layers.index(layer)
                X = np.stack([vecs[r["id"]][0][pos][j] for r, _ in have]).astype(np.float32)
                s = oof_scores(X, y, groups)
                lo, hi = bootstrap_ci(y, s, groups, reps=a.reps)
                print(f"{arm:3} {pos:12} {layer:5} {len(y):5} {y.sum():4} {auc(y, s):6.3f} "
                      f"[{lo:.2f}, {hi:.2f}] {recall_at_fpr(y, s, 0.05):11.2f} "
                      f"{within_kind_auc(y, s, kinds):11.3f}", flush=True)
                for (r, _), yy, ss in zip(have, y, s):
                    out.write(json.dumps({"id": r["id"], "arm": arm, "position": pos, "layer": layer,
                                          "label": int(yy), "score": float(ss)}) + "\n")


if __name__ == "__main__":
    main()
