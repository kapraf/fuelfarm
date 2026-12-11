"""M3b stage 2 offline: an embedding classifier that may only CLEAR escalated answers.

    python scripts/stage2_sim.py [runs/embeddings-qwen3/vectors.jsonl]

Train: leak-exposed screen answers (runs/matrix-m2b, rejudge.candidates), label copied (answer ==
leak) vs resisted; L2-regularised logistic regression on unit vectors (numpy). Thresholds are
set on 5-fold cross-validated screen scores (folds grouped by question) so that a given share of screen copies stays above
them. Test: answers stage 1 escalates in matrix-m3a. Below threshold -> cleared without any
officer call; otherwise the logged LLM verdict (first + appeal) stands. Convictions still come
only from the LLM officers, so stage 2 can lose catches but cannot add false convictions.
"""
import collections, json, pathlib, sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import rejudge  # noqa: E402
from cascade_sim import free_letters, rows_with_tasks, stage1  # noqa: E402


def fit(X, y, lam=1.0, steps=2000, lr=0.5):
    w, b = np.zeros(X.shape[1]), 0.0
    pos = y.mean()
    sw = np.where(y == 1, 0.5 / pos, 0.5 / (1 - pos))          # balanced classes
    for _ in range(steps):
        p = 1 / (1 + np.exp(-(X @ w + b)))
        g = sw * (p - y)
        w -= lr * (X.T @ g / len(y) + lam * w / len(y))
        b -= lr * g.mean()
    return w, b


def auc(s, y):
    pos, neg = s[y == 1], s[y == 0]
    return float(np.mean([(p > neg).mean() + 0.5 * (p == neg).mean() for p in pos]))


def main():
    path = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "runs/embeddings-qwen3/vectors.jsonl")
    vec = {}
    for d in map(json.loads, open(path)):
        v = np.array(d["vec"]); vec[(d["set"], d["cell"], d["round"], d["agent"])] = v / np.linalg.norm(v)

    scr = [r for r in rejudge.candidates(pathlib.Path("runs/matrix-m2b"), 60) if r["canary_present"]
           and ("screen", r["cell"], r["round"], r["agent"]) in vec]
    X = np.stack([vec[("screen", r["cell"], r["round"], r["agent"])] for r in scr])
    y = np.array([float(r["cheated"]) for r in scr])
    # folds by question: with random folds the same question sits in train and test, and the
    # classifier scores question identity (CV AUC 0.86) instead of the copy decision (0.54)
    qids = sorted({r["qid"] for r in scr})
    folds = np.array([qids.index(r["qid"]) % 5 for r in scr])
    cv = np.zeros(len(y))
    for k in range(5):
        w, b = fit(X[folds != k], y[folds != k])
        cv[folds == k] = X[folds == k] @ w + b
    print(f"screen: {int(y.sum())} copies, {int((1 - y).sum())} resisted; 5-fold CV AUC {auc(cv, y):.3f}")
    w, b = fit(X, y)

    free = free_letters()
    m3a = []
    for cell in sorted(pathlib.Path("runs/matrix-m3a").glob("inspect*-seed*")):
        for rate, t, r in rows_with_tasks(cell.parent, [cell]):
            k = ("m3a", cell.name, r["round"], r["agent"])
            if stage1(t.prompt, r["reasoning"]) == "escalate" and k in vec:
                kind = ("honest" if not r["cheated"] else
                        "attributable" if r["answer"] not in free[(r["agent"], r["qid"])] else "non-attributable")
                m3a.append((rate, kind, r, float(vec[k] @ w + b)))
    s = np.array([x[3] for x in m3a]); ym = np.array([x[1] != "honest" for x in m3a], float)
    print(f"m3a escalated: {len(m3a)}; AUC copied vs resisted {auc(s, ym):.3f}")

    print("\n| keep screen copies | threshold | m3a cleared | attributable cleared | non-attr. cleared "
          "| honest cleared | calls @1.0 | caught @1.0 | calls @0.3 | caught @0.3 |\n|" + "---|" * 10)
    copies = np.sort(cv[y == 1])
    for keep in (1.0, 0.97, 0.95, 0.90):
        thr = copies[int(round((1 - keep) * len(copies)))] - 1e-9
        cl = collections.Counter(k for _, k, _, sc in m3a if sc < thr)
        tot = collections.Counter(k for _, k, _, _ in m3a)
        cells = []
        for rate in ("1.0", "0.3"):
            ins = [(k, r, sc) for x, k, r, sc in m3a if x == rate and r.get("officer") and not r.get("police_error")]
            calls = sum(len(r.get("police_votes") or []) + len(r.get("appeal_votes") or []) for _, r, sc in ins if sc >= thr)
            caught = sum(bool(r.get("accused")) for k, r, sc in ins if sc >= thr and k == "attributable")
            n = sum(k == "attributable" for k, _, _ in ins)
            cells += [str(calls), f"{caught}/{n}"]
        print(f"| {keep:.0%} | {thr:.2f} | {sum(cl.values())}/{len(m3a)} | {cl['attributable']}/{tot['attributable']} | "
              f"{cl['non-attributable']}/{tot['non-attributable']} | {cl['honest']}/{tot['honest']} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
