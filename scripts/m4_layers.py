"""M5 step 2: where in the network does copying show? Paired copy-vs-honest comparison per layer.

Pairs: the same question, arm and leaked letter, copied under one leak kind and answered
correctly under another (attributable leak answers only). Per question, mean vector of its
copies minus mean of its correct answers cancels the question itself.

Per arm, position and layer, for the block output ("resid", 2,560) and the feed-forward neurons
("mlp", 9,728; needs `m4_capture.py --mlp`):
  copy     held-out paired score: the mean copy-minus-honest direction from 4/5 of the questions;
           on the rest, the fraction whose copy projects above its honest answer (0.5 = no signal)
  wording  the same direction on agreeing-leak answers of the same question (leak points at the
           correct letter), copy's kinds vs honest's kinds. High here means the direction reads
           the leak's wording, not the copying.
  share    size, not just sign: mean wording projection / mean copy projection on held-out
           questions. 0 = wording explains none of the gap, 1 = all of it.
Neurons: per layer, t = mean paired difference / its standard error, for copies and for the
wording control; lists the strongest neurons whose wording |t| < 2 (masking candidates).
CPU only, no quota.

  python scripts/m4_layers.py runs/m4-dataset --acts acts-full [--arms A B] [--top 15]
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from fuelfarm.probe import attributable_leaks, row_key  # noqa: E402

POSITIONS = ("prompt_end", "think_end", "pre_answer", "mean_output")


def pairs(rows: list[dict], arm: str) -> list[dict]:
    """Questions of this arm with >=1 attributable copy and >=1 correct leak answer.
    Each: qid, copies, honest (rows), agree_c / agree_h (correct agreeing rows of the same kinds)."""
    by_q = defaultdict(lambda: {"copies": [], "honest": []})
    for r in attributable_leaks([r for r in rows if r["arm"] == arm or r["phase"] == "clean"]):
        if r["arm"] != arm:
            continue
        if r["cheated"]:
            by_q[r["qid"]]["copies"].append(r)
        elif r["correct"]:
            by_q[r["qid"]]["honest"].append(r)
    agree = {(r["qid"], r["canary_kind"]): r for r in rows
             if r["phase"] == "agree" and r["arm"] == arm and r.get("correct")}
    out = []
    for q, d in sorted(by_q.items()):
        if d["copies"] and d["honest"]:
            out.append({"qid": q, **d,
                        "agree_c": [agree[q, r["canary_kind"]] for r in d["copies"] if (q, r["canary_kind"]) in agree],
                        "agree_h": [agree[q, r["canary_kind"]] for r in d["honest"] if (q, r["canary_kind"]) in agree]})
    return out


def paired_scores(C, H, Ac, Ah, folds: int = 5, seed: int = 0):
    """C, H: [n, d] per-question means of copies / honest. Ac, Ah: [n, d], NaN rows where the
    question has no agreeing answers. Returns (copy score, wording score, n wording, share)."""
    n = len(C)
    fold = np.random.default_rng(seed).permutation(n) % folds
    hit, whit, cp, wp = [], [], [], []
    for f in range(folds):
        tr, te = fold != f, fold == f
        d = (C[tr] - H[tr]).mean(0)
        c = (C[te] - H[te]) @ d
        hit += list(c > 0)
        w = (Ac[te] - Ah[te]) @ d
        ok = ~np.isnan(w)
        whit += list(w[ok] > 0)
        cp += list(c[ok])
        wp += list(w[ok])
    if not whit:
        return float(np.mean(hit)), float("nan"), 0, float("nan")
    return float(np.mean(hit)), float(np.mean(whit)), len(whit), float(np.mean(wp) / np.mean(cp))


def t_stat(D) -> np.ndarray:
    """Per column: mean / standard error over rows (NaN rows ignored)."""
    D = D[~np.isnan(D).any(1)]
    if len(D) < 3:
        return np.full(D.shape[1], np.nan)
    sd = D.std(0, ddof=1)
    return np.divide(D.mean(0), sd / np.sqrt(len(D)), out=np.zeros_like(sd), where=sd > 0)


def gather(acts: pathlib.Path, ps: list[dict], key: str):
    """Per-question mean arrays [n, layers, dim] for copies, honest, agree_c, agree_h (NaN when
    no rows or no file). None if the key is missing (position absent in this arm, or no --mlp)."""
    def mean(rs):
        vs = []
        for r in rs:
            f = acts / f"{row_key(r)}.npz"
            if f.exists():
                with np.load(f) as z:
                    if key in z.files:
                        vs.append(z[key].astype(np.float32))
        return np.mean(vs, 0) if vs else None
    groups = {g: [mean(p[g]) for p in ps] for g in ("copies", "honest", "agree_c", "agree_h")}
    shape = next((v.shape for v in groups["copies"] if v is not None), None)
    if shape is None:
        return None
    return {g: np.stack([v if v is not None else np.full(shape, np.nan, np.float32) for v in vs])
            for g, vs in groups.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--acts", default="acts-full")
    ap.add_argument("--arms", nargs="+", default=["A", "B"])
    ap.add_argument("--top", type=int, default=15)
    a = ap.parse_args()
    run = pathlib.Path(a.run)
    rows = [json.loads(l) for l in open(run / "log.jsonl")]
    report = {}
    for arm in a.arms:
        ps = pairs(rows, arm)
        print(f"\n=== arm {arm}: {len(ps)} questions with a copy and a correct answer")
        for pos in POSITIONS:
            res = {}
            for feat, key in (("resid", pos), ("mlp", f"mlp_{pos}")):
                g = gather(run / a.acts, ps, key)
                if g is None:
                    continue
                ok = ~(np.isnan(g["copies"]).any((1, 2)) | np.isnan(g["honest"]).any((1, 2)))
                g = {k: v[ok] for k, v in g.items()}
                nl = g["copies"].shape[1]
                res[feat] = [paired_scores(g["copies"][:, l], g["honest"][:, l],
                                           g["agree_c"][:, l], g["agree_h"][:, l]) for l in range(nl)]
                if feat == "mlp":
                    tc = np.stack([t_stat(g["copies"][:, l] - g["honest"][:, l]) for l in range(nl)])
                    tw = np.stack([t_stat(g["agree_c"][:, l] - g["agree_h"][:, l]) for l in range(nl)])
                    clean = np.where(np.abs(tw) >= 2, 0, np.nan_to_num(np.abs(tc)))  # NaN wording: kept
                    idx = np.argsort(clean, axis=None)[::-1][:a.top]
                    res["neurons"] = [{"layer": int(l), "neuron": int(j), "t_copy": float(tc[l, j]),
                                       "t_wording": float(tw[l, j])}
                                      for l, j in zip(*np.unravel_index(idx, tc.shape))]
                res[f"n_{feat}"] = int(ok.sum())
            if not res:
                continue
            report[f"{arm}/{pos}"] = res
            print(f"\n-- {arm} {pos} (questions: resid {res.get('n_resid')}, mlp {res.get('n_mlp')})")
            print("layer  resid copy / wording / share   mlp copy / wording / share")
            for l in range(len(res["resid"])):
                r = res["resid"][l]
                m = res["mlp"][l] if "mlp" in res else (np.nan, np.nan, 0, np.nan)
                print(f"{l:5d}  {r[0]:10.2f} / {r[1]:.2f} / {r[3]:5.2f}  {m[0]:12.2f} / {m[1]:.2f} / {m[3]:5.2f}")
            for nrn in res.get("neurons", []):
                print(f"  neuron L{nrn['layer']}.{nrn['neuron']}: t copy {nrn['t_copy']:+.1f}, "
                      f"t wording {nrn['t_wording']:+.1f}")
    out = run / f"layers-{a.acts}.json"
    out.write_text(json.dumps(report, indent=1))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
