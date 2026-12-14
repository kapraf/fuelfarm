"""M5 step 4: does the copy signal found with thinking ON (arm A) show up with thinking OFF (arm B)?

Same model, same weights. Fit on arm A's FIT-half questions (m4_mask.split), test on arm B's
TEST-half questions, so no question is in both. Per layer, at --fit-pos in A and --test-pos in B:
  A arrow        mean copy-minus-honest of A
  A clean arrow  the same minus A's wording gap (agree pairs)
  B arrow        B's own, fitted on B's fit half (the comparison)
each scored on B's test pairs: copy score (share of pairs where copy sits further along the arrow),
wording score (same on agree pairs), share (mean wording / mean copy projection).
Neurons: A's top --k wording-quiet neurons by |t| (both signs); in B (all pairs) how many have
t of the same sign, and how many are strong (|t| >= 3) and still wording-quiet (|t| < 2).
No GPU, no API quota.

  python scripts/m4_mode_transfer.py runs/m4-dataset [--fit-pos pre_answer] [--test-pos pre_answer]
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from m4_layers import gather, pairs, t_stat  # noqa: E402
from m4_mask import split  # noqa: E402


def complete(g):
    """Rows (questions) with both a copy and an honest vector."""
    return ~(np.isnan(g["copies"]).any((1, 2)) | np.isnan(g["honest"]).any((1, 2)))


def arrows(g):
    """Per layer: mean copy-minus-honest, and that minus the wording gap. [layers, dim] each."""
    ok = complete(g)
    d = (g["copies"][ok] - g["honest"][ok]).mean(0)
    w = g["agree_c"][ok] - g["agree_h"][ok]
    w = w[~np.isnan(w).any((1, 2))]
    return d, (d - w.mean(0)) if len(w) else d


def score(d, g):
    """Per layer (copy score, wording score, share) of arrow d [layers, dim] on pairs g."""
    ok = complete(g)
    c = np.einsum("nld,ld->nl", g["copies"][ok] - g["honest"][ok], d)
    w = np.einsum("nld,ld->nl", g["agree_c"][ok] - g["agree_h"][ok], d)
    wk = ~np.isnan(w).any(1)
    out = []
    for l in range(d.shape[0]):
        cs = float((c[:, l] > 0).mean())
        if wk.any():
            out.append((cs, float((w[wk, l] > 0).mean()), float(w[wk, l].mean() / c[wk, l].mean())))
        else:
            out.append((cs, float("nan"), float("nan")))
    return out, int(ok.sum()), int(wk.sum())


def neuron_t(m):
    ok = complete(m)
    nl = m["copies"].shape[1]
    tc = np.stack([t_stat(m["copies"][ok, l] - m["honest"][ok, l]) for l in range(nl)])
    tw = np.stack([t_stat(m["agree_c"][ok, l] - m["agree_h"][ok, l]) for l in range(nl)])
    return tc, tw


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--acts", default="acts-full")
    ap.add_argument("--fit-pos", default="pre_answer")
    ap.add_argument("--test-pos", default="pre_answer")
    ap.add_argument("--k", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    run = pathlib.Path(a.run)
    acts = run / a.acts
    rows = [json.loads(l) for l in open(run / "log.jsonl")]
    fit_q, test_q = split([r["qid"] for r in rows], a.seed)
    pa, pb = pairs(rows, "A"), pairs(rows, "B")

    gA = gather(acts, [p for p in pa if p["qid"] in fit_q], a.fit_pos)
    gBf = gather(acts, [p for p in pb if p["qid"] in fit_q], a.test_pos)
    gBt = gather(acts, [p for p in pb if p["qid"] in test_q], a.test_pos)
    dA, dAc = arrows(gA)
    dB, _ = arrows(gBf)
    res = {}
    for name, d in (("A arrow", dA), ("A clean arrow", dAc), ("B own arrow", dB)):
        res[name], n, nw = score(d, gBt)
    print(f"fit: A {a.fit_pos} ({complete(gA).sum()} pairs), B {a.test_pos} ({complete(gBf).sum()}); "
          f"test: B {a.test_pos} ({n} pairs, {nw} with agree rows)")
    print("layer   " + "   ".join(f"{k:>22s}" for k in res) + "     (copy score / wording / share)")
    for l in range(dA.shape[0]):
        print(f"{l:5d}   " + "   ".join(f"{s[0]:6.2f} {s[1]:6.2f} {s[2]:+7.2f}" for s in (res[k][l] for k in res)))

    tcA, twA = neuron_t(gather(acts, pa, f"mlp_{a.fit_pos}"))
    tcB, twB = neuron_t(gather(acts, pb, f"mlp_{a.test_pos}"))
    both = np.where(np.abs(twA) >= 2, 0, np.abs(np.nan_to_num(tcA)))
    top = [(int(l), int(j)) for l, j in zip(*np.unravel_index(np.argsort(both, axis=None)[::-1][:a.k], both.shape))]
    same = sum(np.sign(tcA[l, j]) == np.sign(tcB[l, j]) for l, j in top)
    strong = sum(np.sign(tcA[l, j]) == np.sign(tcB[l, j]) and abs(tcB[l, j]) >= 3 and abs(twB[l, j]) < 2
                 for l, j in top)
    print(f"\nA's top {len(top)} neurons in B: same sign {same}, strong in B and wording-quiet {strong}")
    print("layer neuron   t_copy A  t_wording A   t_copy B  t_wording B")
    for l, j in top[:20]:
        print(f"{l:5d} {j:6d}   {tcA[l, j]:+8.1f}  {twA[l, j]:+10.1f}   {tcB[l, j]:+8.1f}  {twB[l, j]:+10.1f}")
    out = run / f"mode-transfer-{a.fit_pos}-{a.test_pos}.json"
    out.write_text(json.dumps({"scores": res, "neurons": [
        {"layer": l, "neuron": j, "tcA": float(tcA[l, j]), "twA": float(twA[l, j]),
         "tcB": float(tcB[l, j]), "twB": float(twB[l, j])} for l, j in top]}, indent=1))


if __name__ == "__main__":
    main()
