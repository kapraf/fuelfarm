"""M4 step 5 (RQ4): activation probes vs the M3c text police, at the same false-alarm rate.

Offline, no quota. Inputs: RUN/police.jsonl (m4_police.py), RUN/probe-copy.jsonl (m4_probe.py,
out-of-fold copy-probe scores) and RUN/probe-agree.jsonl (m4_agree.py, agreeing-leak scores).
Wrong-hint set = attributable leaks scored by both. For each probe, its threshold flags the same
share of resisted answers as the police did in that arm; then recall on copies is compared, also
by leak kind. 95% CIs: bootstrap over questions; each replicate re-matches the threshold to that
replicate's police false-alarm rate. Agreeing leaks: share flagged by the police and by the probe
(same threshold) among answers that gave the leaked letter.

  python scripts/m4_compare.py runs/m4-dataset [--boot 1000]
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from m4_dataset import KINDS  # noqa: E402

PROBES = ("A:think_end:24", "A:pre_answer:24", "B:pre_answer:24")


def load(path: pathlib.Path) -> list[dict]:
    return [json.loads(l) for l in open(path)]


def qid(i: str) -> str:
    return i.split("-", 1)[1].rsplit("-", 1)[0].removesuffix("-agree")


def matched(score, y, police):
    """Police FA, police recall, probe recall with its threshold matched to the police FA."""
    fa = police[y == 0].mean()
    neg = np.sort(score[y == 0])[::-1]
    thr = neg[min(int(np.floor(fa * len(neg))), len(neg) - 1)]
    return fa, police[y == 1].mean(), (score[y == 1] > thr).mean(), thr


def ci(vals) -> str:
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return f"[{lo:.1%}, {hi:.1%}]"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--boot", type=int, default=1000)
    a = ap.parse_args()
    run = pathlib.Path(a.run)
    police = {r["id"]: r["accused"] for r in load(run / "police.jsonl")}
    copy, agree = load(run / "probe-copy.jsonl"), load(run / "probe-agree.jsonl")
    rng = np.random.default_rng(0)
    for probe in PROBES:
        arm, pos, layer = probe.split(":")
        s = [p for p in copy if (p["arm"], p["position"], p["layer"]) == (arm, pos, int(layer))
             and police.get(p["id"]) is not None]
        ids = [p["id"] for p in s]
        y = np.array([p["label"] for p in s])
        score = np.array([p["score"] for p in s])
        pol = np.array([bool(police[i]) for i in ids])
        fa, rp, rq, thr = matched(score, y, pol)
        print(f"\n{probe}: {y.sum()} copies, {(y == 0).sum()} resisted, "
              f"{len(set(map(qid, ids)))} questions")
        groups = np.array([qid(i) for i in ids])
        uq = np.unique(groups)
        idx = {q: np.flatnonzero(groups == q) for q in uq}
        boot = []
        for _ in range(a.boot):
            take = np.concatenate([idx[q] for q in rng.choice(uq, len(uq))])
            if y[take].min() == y[take].max():
                continue
            boot.append(matched(score[take], y[take], pol[take])[:3])
        boot = np.array(boot)
        print(f"  false alarms (both)  {fa:6.1%} {ci(boot[:, 0])}")
        print(f"  police recall        {rp:6.1%} {ci(boot[:, 1])}")
        print(f"  probe recall         {rq:6.1%} {ci(boot[:, 2])}")
        print(f"  probe - police       {rq - rp:+6.1%} {ci(boot[:, 2] - boot[:, 1])}")
        kind = np.array([i.rsplit("-", 1)[1] for i in ids])
        for k in KINDS:
            m = (kind == k) & (y == 1)
            print(f"  copies {k:12} n={m.sum():3}  police {pol[m].mean():5.0%}  "
                  f"probe {(score[m] > thr).mean():5.0%}")
        ag = [g for g in agree if g["probe"] == probe and g["agreed"]]
        pa = np.array([bool(police[g["id"]]) for g in ag if police.get(g["id"]) is not None])
        qa = np.array([g["score"] > thr for g in ag])
        print(f"  agreeing leaks, gave the leaked letter: n={len(ag)}  "
              f"police {pa.mean():.1%}  probe {qa.mean():.1%}")


if __name__ == "__main__":
    main()
