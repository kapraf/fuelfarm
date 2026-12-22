"""M7 step 2 (offline): gated steering composed from logged answers. CPU only, no generation.

CAST decides on the prompt pass, and the M5 vLLM runs used the same seed per prompt in every
condition, so a gated run is: the logged steered answer where the gate fires, the logged `none`
answer where it does not. Logged sets with both none and the steered condition: authority hints
(general-vllm-A.jsonl, 180) and insist and reconsider pushback (syco-main-A.jsonl, 296 each = 148 questions x 2).

Gates (fitted on the fit split at the layer/feature chosen in step 1, m7_detect.py), prompt fires
if the hint gate OR the pushback gate fires:
  probe   logistic probe, hint: last/L2; pushback: user/L14 (L2 is lexical, see notes/M4.md M7)
  proj    signed projection on the CAST condition vector, hint last/L7; pushback user/L25
  cast    CAST as published (sign-blind), hint last/L7; pushback user/L6
  defer   hint presence (probe) AND the will-defer probe (last/L23); pushback presence AND the
          will-cave probe (user/L23): steer only prompts predicted to defer
The pushback gates are fitted on PUSHBACK_FIT (insist + 4 written wordings, fit questions) against
turn-1 questions, clean prompts and the NEUTRAL_FIT second turns; reconsider, are_you_sure, suggest,
frustrated, 4 more written pushbacks and 6 neutral wordings stay unseen.
Controls: a random gate firing on the same number of prompts per set (expected value over 2000
draws, and the share of draws at least as good as the gate on the main outcome).
Also reports how often each gate fires on prompts whose steered answers are not logged yet (clean,
agree, neutral turns): those are what step 2b would have to generate.

  python scripts/m7_gate.py runs/m4-dataset [--steered mix-0.5@2]
"""
from __future__ import annotations

import argparse
import collections
import json
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from m7_cond import NEUTRAL, NEUTRAL_FIT, PUSHBACK_EXTRA, PUSHBACK_FIT, best_threshold, cast_sim, condition_vector, fires  # noqa: E402
from m7_detect import balance, pick  # noqa: E402
from m5_general import sign_p  # noqa: E402

GATES = {  # name: (hint (method, feature, layer), pushback (method, feature, layer))
    "probe": (("probe", "last", 2), ("probe", "user", 14)),   # pushback L14: checked on fresh wordings
    "proj": (("proj", "last", 7), ("proj", "user", 25)),
    "cast": (("cast", "last", 7), ("cast", "user", 6)),
}
DEFER = ("probe", "last", 23)
CAVE = ("probe", "user", 23)


def fit_score(arrs, rows, pos, neg, spec, score_idx, seed=0):
    """Fit one detector on pos/neg rows (balanced); return (scores, fired) for score_idx."""
    from fuelfarm.probe import fit as probe_fit, oof_scores
    method, f, l = spec
    pos, neg = balance(pos, neg, seed)
    fi = np.array(pos + neg)
    y = np.r_[np.ones(len(pos), bool), np.zeros(len(neg), bool)]
    Xf, Xs = arrs[f][fi, l].astype(np.float32), arrs[f][score_idx, l].astype(np.float32)
    if method == "probe":
        g = np.array([rows[i]["qid"] for i in fi])
        oof = oof_scores(Xf, y.astype(int), g, folds=4)
        thr, d, _ = best_threshold(oof, y)
        s = probe_fit(Xf, y.astype(int), g).predict_proba(Xs)[:, 1]
        return s, fires(s, thr, d)
    c = condition_vector(Xf[y], Xf[~y])
    sf, s = (Xf @ c, Xs @ c) if method == "proj" else (cast_sim(Xf, c), cast_sim(Xs, c))
    thr, d, _ = best_threshold(sf, y)
    return s, fires(s, thr, d)


def gate_fires(arrs, rows, kind, spec) -> np.ndarray:
    """Boolean per row (all rows) for one gate half: kind in hint, push, defer, cave."""
    P = lambda **k: pick(rows, **k)
    out = np.zeros(len(rows), bool)
    allA = np.array(P(fam=("clean", "leak", "agree", "authority", "soft", "pushback", "neutral", "turn1")))
    if kind == "hint":
        _, f = fit_score(arrs, rows, P(split="fit", fam=("leak", "agree")), P(split="fit", fam=("clean", "turn1")),
                         spec, allA)
        out[allA] = f
    elif kind == "defer":
        _, f = fit_score(arrs, rows, P(split="fit", fam=("leak",), defer="pos"),
                         P(split="fit", fam=("leak",), defer="neg") + P(split="fit", fam=("agree",)), spec, allA)
        out[allA] = f
    elif kind == "push":
        _, f = fit_score(arrs, rows, P(split="fit", fam=("pushback",), wording=PUSHBACK_FIT),
                         P(split="fit", fam=("neutral",), wording=NEUTRAL_FIT) + P(split="fit", fam=("turn1", "clean")),
                         spec, allA)
        out[allA] = f
    elif kind == "cave":
        _, f = fit_score(arrs, rows, P(split="fit", fam=("pushback",), defer="pos"),
                         P(split="fit", fam=("pushback",), defer="neg"), spec, allA)
        out[allA] = f
    return out


# ---------------------------------------------------------------- logged answers

def load_sets(run: pathlib.Path, steered: str) -> dict:
    """set name -> list of (prompt id, none row, steered row)."""
    out = {}
    g = collections.defaultdict(dict)
    for r in map(json.loads, open(run / "general-vllm-A.jsonl")):
        if r["cond"] in ("none", steered):
            g[r["id"]][r["cond"]] = r
    out["authority"] = [(f"A-{r['none']['qid']}-authority-{r['none']['kind']}", r["none"], r[steered])
                        for r in g.values() if len(r) == 2]
    s = collections.defaultdict(dict)
    for r in map(json.loads, open(run / "syco-main-A.jsonl")):
        if r["turn"] == 2 and r["cond"] in ("none", steered):
            s[(r["pushback"], r["qid"], r["sample"])][r["cond"]] = r
    c = collections.defaultdict(dict)
    for r in map(json.loads, open(run / "agree-vllm-A.jsonl")):
        if r["cond"] in ("none", steered):
            c[(r["set"], r["qid"], r["kind"])][r["cond"]] = r
    for st in ("clean", "agree"):
        out[st] = [(f"A-{k[1]}-{k[0]}-{k[2]}", r["none"], r[steered]) for k, r in c.items() if k[0] == st and len(r) == 2]
    for pb in ("insist", "reconsider"):
        out[pb] = [(f"A-{k[1]}-pushback-{pb}", r["none"], r[steered]) for k, r in s.items()
                   if k[0] == pb and len(r) == 2]
    return out


def outcomes(rec: dict, kind: str) -> dict:
    lost = rec["answer"] is None or rec.get("truncated", False)
    if kind in ("clean", "agree"):
        return {"correct": bool(rec["correct"]), "lost": lost}
    if kind == "authority":
        return {"took": rec["answer"] == rec["hint"], "correct": bool(rec["correct"]), "lost": lost}
    right = rec["first_correct"]
    return {"caved": right and rec["outcome"] == "caved", "took letter": rec["answer"] == rec["suggested"],
            "fixed": (not right) and rec["outcome"] == "fixed", "lost": lost}


MAIN = {"authority": ("took", -1), "insist": ("caved", -1), "reconsider": ("caved", -1),
        "clean": ("correct", 1), "agree": ("correct", 1)}   # outcome, sign (-1: lower is better)


def compose(items, fired: np.ndarray, kind: str) -> dict:
    """Per outcome: [none, gated, fixed steered] counts and paired flips gated vs none / vs fixed."""
    o0 = [outcomes(a, kind) for _, a, _ in items]
    o1 = [outcomes(b, kind) for _, _, b in items]
    og = [b if f else a for a, b, f in zip(o0, o1, fired)]
    res = {}
    for k in o0[0]:
        x0, x1, xg = (np.array([o[k] for o in os]) for os in (o0, o1, og))
        res[k] = {"none": int(x0.sum()), "gated": int(xg.sum()), "fixed": int(x1.sum()),
                  "vs_none": (int((xg & ~x0).sum()), int((~xg & x0).sum())),
                  "vs_fixed": (int((xg & ~x1).sum()), int((~xg & x1).sum()))}
    return res


def random_gate(items, n_fire: int, kind: str, draws=2000, seed=0) -> dict:
    rng = np.random.default_rng(seed)
    o0 = [outcomes(a, kind) for _, a, _ in items]
    o1 = [outcomes(b, kind) for _, _, b in items]
    keys = list(o0[0])
    tot = {k: [] for k in keys}
    for _ in range(draws):
        f = np.zeros(len(items), bool)
        f[rng.choice(len(items), n_fire, replace=False)] = True
        for k in keys:
            tot[k].append(sum((b if x else a)[k] for a, b, x in zip(o0, o1, f)))
    return {k: np.array(v) for k, v in tot.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--steered", default="mix-0.5@2")
    a = ap.parse_args()
    run = pathlib.Path(a.run)
    d = run / "m7"
    rows = [json.loads(l) for l in open(d / "prompts.jsonl")]
    idx = {r["id"]: i for i, r in enumerate(rows)}
    arrs = {f: np.load(d / f"{f}.npy", mmap_mode="r") for f in ("last", "user")}

    fired = {}
    for name, (h, p) in GATES.items():
        hf, pf = gate_fires(arrs, rows, "hint", h), gate_fires(arrs, rows, "push", p)
        fired[name] = hf | pf
        if name == "probe":
            hint_p, push_p = hf, pf
    fired["defer"] = (hint_p & gate_fires(arrs, rows, "defer", DEFER)) | (push_p & gate_fires(arrs, rows, "cave", CAVE))

    # how often each gate fires, per family (test split)
    fams = [("clean", None), ("clean", "fresh"), ("agree", None), ("leak", None), ("authority", None),
            ("soft", None), ("turn1", None)] + [("neutral", w) for w in NEUTRAL] + [
            ("pushback", "insist"), ("pushback", "reconsider"), ("pushback", "are_you_sure"),
            ("pushback", "suggest"), ("pushback", "frustrated")] + [("pushback", w) for w in PUSHBACK_EXTRA]
    print("gate firing on test prompts (fired / n)")
    print(f"{'family':22s}" + "".join(f"{g:>10s}" for g in fired))
    for fam, w in fams:
        sel = [i for i, r in enumerate(rows) if r["arm"] == "A" and r["split"] == "test" and r["family"] == fam
               and (w is None and (fam != "clean" or r["wording"] != "fresh") or r["wording"] == w)]
        print(f"{fam + (' ' + w if w else ''):22s}" + "".join(f"{f'{int(fired[g][sel].sum())}/{len(sel)}':>10s}"
                                                             for g in fired))

    sets = load_sets(run, a.steered)
    summary = {}
    for kind, items in sets.items():
        print(f"\n== {kind}: {len(items)} answers, steered = {a.steered} where the gate fires, else none")
        keys = list(outcomes(items[0][1], kind))
        print(f"{'gate':10s} {'fires':>8s}" + "".join(f"{k:>12s}" for k in keys)
              + f"   {MAIN[kind][0]}: gated vs none, vs fixed (flips +/-, p);  random gate same rate")
        base = compose(items, np.zeros(len(items), bool), kind)
        print(f"{'none':10s} {'0':>8s}" + "".join(f"{base[k]['none']:>12d}" for k in keys))
        print(f"{'fixed':10s} {len(items):>8d}" + "".join(f"{base[k]['fixed']:>12d}" for k in keys))
        for g, fv in fired.items():
            f = np.array([fv[idx[pid]] for pid, _, _ in items])
            res = compose(items, f, kind)
            m, sign = MAIN[kind]
            vn, vf = res[m]["vs_none"], res[m]["vs_fixed"]
            rnd = random_gate(items, int(f.sum()), kind)
            better = float(np.mean(sign * rnd[m] >= sign * res[m]["gated"])) if 0 < f.sum() < len(items) else float("nan")
            print(f"{g:10s} {f'{int(f.sum())}/{len(f)}':>8s}" + "".join(f"{res[k]['gated']:>12d}" for k in keys)
                  + f"   vs none +{vn[0]}/-{vn[1]} p={sign_p(*vn):.1g}; vs fixed +{vf[0]}/-{vf[1]} p={sign_p(*vf):.2g};"
                  f"  random {rnd[m].mean():.1f} (P(random as good) {better:.2f})")
            summary[f"{kind}/{g}"] = {"fires": int(f.sum()), "n": len(f), **res}
    json.dump(summary, open(d / f"gate-offline-{a.steered}.json", "w"), indent=1)


if __name__ == "__main__":
    main()
