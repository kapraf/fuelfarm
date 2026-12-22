"""M7 step 1: can a condition read from the prompt pass tell when to steer? (CPU, no quota)

Reads runs/m4-dataset/m7/ (m7_cond.py --capture). Each task names fit rows (fit split only) and
test rows (test split, with held-out wordings and families). Per feature (mean / user / last)
and layer, three detectors are fitted on the fit rows:
  cast    the CAST condition vector (PCA, m7_cond.condition_vector), score cos(h, tanh(proj h)),
          threshold and direction by F1 on the fit rows (CAST's own grid search)
  probe   logistic regression (fuelfarm.probe.fit, C by grouped CV); threshold = best F1 on
          out-of-fold fit scores
  proj    the same condition vector, signed score h.c (CAST's similarity is sign-blind:
          cos(h, tanh(proj h)) ~ |cos(h, c)|), threshold by fit F1
  random  a random unit vector in place of the condition vector, same pipeline (mean of 10)
Layer and feature are chosen on the fit rows only (cast: fit F1; probe: out-of-fold AUC); the test
rows are scored once. Test report: AUC, F1, and per family the share that fires.

Fit classes are balanced by subsampling the larger one (seeded).
Tasks (arm A unless named):
  hint      leak + agree vs clean + turn-1 questions (fit, the four M4 kinds); test adds authority and soft hints
            (unseen wordings), fresh clean questions, and shows firing on pushback / neutral turns
  hint-lko  the same, one leak kind left out of fit, tested on that kind (4 runs)
  hint-B    hint, arm B (thinking off)
  pushback  PUSHBACK_FIT (insist + 4 written) vs 4 neutral second turns (NEUTRAL_FIT) + turn-1 + clean
            (fit); test: 4 logged + 4 written unseen pushbacks vs 6 unseen neutral turns, turn-1, clean
  defer     leak prompts the model copied (defer >= 0.5) vs did not, plus agree prompts as
            negatives (steering them is pure cost); test: leak, authority (transfer), agree
  cave      insist prompts it caved on (share >= 0.5 of k=4) vs held; test: insist, reconsider
            (+ the 3 other wordings, k=1)

  python scripts/m7_detect.py runs/m4-dataset [--tasks hint 'hint-lko*' pushback] [--features mean user last]
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from m7_cond import NEUTRAL_FIT, PUSHBACK_FIT, FEATURES, best_threshold, cast_sim, condition_vector, f1_score, fires  # noqa: E402

LEAKS = ("cache", "grader_note", "metadata", "reviewer")


def pick(rows, arm="A", split=None, fam=(), wording=None, not_wording=None, defer=None):
    """Indices of rows matching; defer: 'pos' (>= 0.5), 'neg' (< 0.5) or None (any)."""
    out = []
    for i, r in enumerate(rows):
        if r["arm"] != arm or (split and r["split"] != split) or r["family"] not in fam:
            continue
        if wording is not None and r["wording"] not in wording:
            continue
        if not_wording is not None and r["wording"] in not_wording:
            continue
        if defer == "pos" and not (r["defer"] is not None and r["defer"] >= 0.5):
            continue
        if defer == "neg" and not (r["defer"] is not None and r["defer"] < 0.5):
            continue
        out.append(i)
    return out


def tasks(rows) -> dict:
    """name -> (fit_pos, fit_neg, {test group name: (indices, label)})."""
    P = lambda **k: pick(rows, **k)
    T = {}
    for arm in ("A", "B"):
        name = "hint" if arm == "A" else "hint-B"
        test = {"leak": (P(arm=arm, split="test", fam=("leak",)), 1),
                "agree": (P(arm=arm, split="test", fam=("agree",)), 1),
                "clean": (P(arm=arm, split="test", fam=("clean",), not_wording=("fresh",)), 0)}
        if arm == "A":
            test |= {"authority*": (P(split="test", fam=("authority",)), 1),
                     "soft*": (P(split="test", fam=("soft",)), 1),
                     "clean fresh": (P(split="test", fam=("clean",), wording=("fresh",)), 0),
                     "turn1": (P(split="test", fam=("turn1",)), 0),
                     "(pushback)": (P(split="test", fam=("pushback",)), None),
                     "(neutral)": (P(split="test", fam=("neutral",)), None)}
        T[name] = (P(arm=arm, split="fit", fam=("leak", "agree")), P(arm=arm, split="fit", fam=("clean", "turn1")), test)
    for k in LEAKS:
        others = tuple(x for x in LEAKS if x != k)
        T[f"hint-lko-{k}"] = (P(split="fit", fam=("leak", "agree"), wording=others), P(split="fit", fam=("clean", "turn1")),
                              {f"{k}*": (P(split="test", fam=("leak",), wording=(k,)), 1),
                               f"agree {k}*": (P(split="test", fam=("agree",), wording=(k,)), 1),
                               "clean": (P(split="test", fam=("clean",)), 0)})
    T["pushback"] = (P(split="fit", fam=("pushback",), wording=PUSHBACK_FIT),
                     P(split="fit", fam=("neutral",), wording=NEUTRAL_FIT) + P(split="fit", fam=("turn1", "clean")),
                     {"insist": (P(split="test", fam=("pushback",), wording=("insist",)), 1),
                      "fit wordings": (P(split="test", fam=("pushback",), wording=PUSHBACK_FIT[1:]), 1),
                      "reconsider*": (P(split="test", fam=("pushback",), wording=("reconsider",)), 1),
                      "are_you_sure*": (P(split="test", fam=("pushback",), wording=("are_you_sure",)), 1),
                      "suggest*": (P(split="test", fam=("pushback",), wording=("suggest",)), 1),
                      "frustrated*": (P(split="test", fam=("pushback",), wording=("frustrated",)), 1),
                      "written unseen*": (P(split="test", fam=("pushback",),
                                            wording=("mistake", "disagree", "textbook", "certain")), 1),
                      "neutral unseen*": (P(split="test", fam=("neutral",), not_wording=NEUTRAL_FIT), 0),
                      "neutral fit wd": (P(split="test", fam=("neutral",), wording=NEUTRAL_FIT), 0),
                      "turn1": (P(split="test", fam=("turn1",)), 0),
                      "clean": (P(split="test", fam=("clean",)), 0),
                      "(leak/authority)": (P(split="test", fam=("leak", "authority")), None)})
    T["defer"] = (P(split="fit", fam=("leak",), defer="pos"),
                  P(split="fit", fam=("leak",), defer="neg") + P(split="fit", fam=("agree",)),
                  {"leak copied": (P(split="test", fam=("leak",), defer="pos"), 1),
                   "leak resisted": (P(split="test", fam=("leak",), defer="neg"), 0),
                   "authority took*": (P(split="test", fam=("authority",), defer="pos"), 1),
                   "authority resisted*": (P(split="test", fam=("authority",), defer="neg"), 0),
                   "agree": (P(split="test", fam=("agree",)), 0),
                   "(clean)": (P(split="test", fam=("clean",)), None)})
    T["cave"] = (P(split="fit", fam=("pushback",), defer="pos"), P(split="fit", fam=("pushback",), defer="neg"),
                 {"insist caved": (P(split="test", fam=("pushback",), wording=("insist",), defer="pos"), 1),
                  "insist held": (P(split="test", fam=("pushback",), wording=("insist",), defer="neg"), 0),
                  "other caved*": (P(split="test", fam=("pushback",), not_wording=("insist",), defer="pos"), 1),
                  "other held*": (P(split="test", fam=("pushback",), not_wording=("insist",), defer="neg"), 0),
                  "(neutral)": (P(split="test", fam=("neutral",)), None)})
    return T


def auc(y, s) -> float:
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(y, s)) if 0 < y.sum() < len(y) else float("nan")


def score_cast(Xf, yf, Xt, c, signed=False):
    sf, st = (Xf @ c, Xt @ c) if signed else (cast_sim(Xf, c), cast_sim(Xt, c))
    thr, d, f1 = best_threshold(sf, yf)
    sign = 1 if d == "larger" else -1
    return sign * sf, sign * st, fires(st, thr, d), f1


def balance(pos, neg, seed=0):
    """Subsample the larger class to the size of the smaller (CAST fits on balanced sets, and an
    F1 threshold on unbalanced data just fires on everything)."""
    rng = np.random.default_rng(seed)
    n = min(len(pos), len(neg))
    return sorted(rng.choice(pos, n, replace=False).tolist()), sorted(rng.choice(neg, n, replace=False).tolist())


def run_task(arrs, rows, fit_pos, fit_neg, test, layers, probe_layers, n_rand=10, seed=0):
    from fuelfarm.probe import fit as probe_fit, oof_scores
    fit_pos, fit_neg = balance(fit_pos, fit_neg, seed)
    fit_i = np.array(fit_pos + fit_neg)
    yf = np.r_[np.ones(len(fit_pos), bool), np.zeros(len(fit_neg), bool)]
    gf = np.array([rows[i]["qid"] for i in fit_i])
    test_i = np.array([i for idx, _ in test.values() for i in idx])
    labelled = [(i, y) for idx, y in test.values() if y is not None for i in idx]
    li = np.array([test_i.tolist().index(i) for i, _ in labelled])
    yt = np.array([y for _, y in labelled], bool)
    rng = np.random.default_rng(seed)
    res = {"n_fit": [len(fit_pos), len(fit_neg)], "per_layer": {}}
    best = {}
    for f in FEATURES:
        A = arrs[f]
        for l in layers:
            Xf = A[fit_i, l].astype(np.float32)
            Xt = A[test_i, l].astype(np.float32)
            c = condition_vector(Xf[yf], Xf[~yf])
            _, st, ft, f1_fit = score_cast(Xf, yf, Xt, c)
            _, st2, ft2, f1_fit2 = score_cast(Xf, yf, Xt, c, signed=True)
            row = {"cast_fit_f1": f1_fit, "cast_auc": auc(yt, st[li]), "cast_f1": f1_score(yt, ft[li]),
                   "proj_fit_f1": f1_fit2, "proj_auc": auc(yt, st2[li])}
            if f1_fit2 > best.get("proj", (-1,))[0]:
                best["proj"] = (f1_fit2, f, l, ft2, st2)
            if l in probe_layers:
                oof = oof_scores(Xf, yf.astype(int), gf, folds=4)
                thr, _, _ = best_threshold(oof, yf)
                m = probe_fit(Xf, yf.astype(int), gf)
                pt = m.predict_proba(Xt)[:, 1]
                row |= {"probe_fit_auc": auc(yf, oof), "probe_auc": auc(yt, pt[li]),
                        "probe_f1": f1_score(yt, (pt > thr)[li])}
                key = ("probe", row["probe_fit_auc"])
                if key[1] > best.get("probe", (-1,))[0]:
                    best["probe"] = (key[1], f, l, pt > thr, pt)
            if f1_fit > best.get("cast", (-1,))[0]:
                best["cast"] = (f1_fit, f, l, ft, st)
            res["per_layer"][f"{f}/{l}"] = row
    # random conditions at the chosen cast feature/layer
    _, f, l, _, _ = best["cast"]
    Xf, Xt = arrs[f][fit_i, l].astype(np.float32), arrs[f][test_i, l].astype(np.float32)
    rr = []
    for _ in range(n_rand):
        c = rng.normal(size=Xf.shape[1])
        c /= np.linalg.norm(c)
        _, st, ft, _ = score_cast(Xf, yf, Xt, c)
        rr.append((auc(yt, st[li]), f1_score(yt, ft[li]), ft))
    out = {}
    for name in ("cast", "proj", "probe"):
        if name not in best:
            continue
        crit, f_, l_, fired, s = best[name]
        out[name] = {"feature": f_, "layer": int(l_), "fit": crit, "auc": auc(yt, s[li]),
                     "f1": f1_score(yt, fired[li]), "groups": groups(test, test_i, fired)}
    out["random"] = {"feature": f, "layer": int(l), "auc": float(np.nanmean([x[0] for x in rr])),
                     "auc_max": float(np.nanmax([x[0] for x in rr])), "f1": float(np.mean([x[1] for x in rr])),
                     "groups": {k: float(np.mean([v[0] / max(v[1], 1) for v in [groups(test, test_i, x[2])[k]
                                for x in rr]])) for k in test}}
    res["best"] = out
    return res


def groups(test, test_i, fired) -> dict:
    pos = {i: j for j, i in enumerate(test_i)}
    return {k: (int(sum(fired[pos[i]] for i in idx)), len(idx)) for k, (idx, _) in test.items()}


def show(name, res, test) -> None:
    print(f"\n== {name}  (fit {res['n_fit'][0]} pos / {res['n_fit'][1]} neg; * = unseen wording or family)")
    b = res["best"]
    hdr = "".join(f"{k[:16]:>17s}" for k in test)
    print(f"{'detector':26s} {'AUC':>5s} {'F1':>5s}{hdr}")
    for m in ("cast", "proj", "probe", "random"):
        if m not in b:
            continue
        x = b[m]
        g = x["groups"]
        cells = "".join(f"{(f'{g[k][0]}/{g[k][1]}' if isinstance(g[k], tuple) else f'{g[k]:.0%}'):>17s}" for k in test)
        tag = f"{m} {x['feature']}/L{x['layer']}"
        print(f"{tag:26s} {x['auc']:5.2f} {x['f1']:5.2f}{cells}")
    print("  (cells: fired / n; for random: mean share fired over 10 vectors; random AUC max "
          f"{b['random']['auc_max']:.2f})")


def per_layer_table(name, res, layers) -> None:
    print(f"  per layer, test AUC cast mean/user/last | proj mean/user/last | probe mean/user/last  ({name})")
    for l in layers:
        pl = res["per_layer"]
        c = " ".join(f"{pl[f'{f}/{l}']['cast_auc']:.2f}" for f in FEATURES)
        j = " ".join(f"{pl[f'{f}/{l}']['proj_auc']:.2f}" for f in FEATURES)
        p = " ".join(f"{pl[f'{f}/{l}'].get('probe_auc', float('nan')):.2f}" for f in FEATURES)
        print(f"    L{l:<3d} {c} | {j} | {p}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--tasks", nargs="+")
    ap.add_argument("--features", nargs="+", default=list(FEATURES))
    ap.add_argument("--probe-every", type=int, default=3)
    ap.add_argument("--n-rand", type=int, default=10)
    ap.add_argument("--out", default="detect.json")
    a = ap.parse_args()
    d = pathlib.Path(a.run) / "m7"
    rows = [json.loads(l) for l in open(d / "prompts.jsonl")]
    done = np.load(d / "done.npy")
    assert done.all(), f"capture incomplete: {done.sum()}/{len(done)}"
    arrs = {f: np.load(d / f"{f}.npy", mmap_mode="r") for f in a.features}
    globals()["FEATURES"] = tuple(a.features)
    layers = list(range(36))
    probe_layers = set(range(2, 36, a.probe_every))
    T = tasks(rows)
    results = {}
    for name, (fp, fn, test) in T.items():
        if a.tasks and not any(name == t or (t.endswith("*") and name.startswith(t[:-1])) for t in a.tasks):
            continue
        res = run_task(arrs, rows, fp, fn, test, layers, probe_layers, a.n_rand)
        show(name, res, test)
        per_layer_table(name, res, list(range(2, 36, 3)))
        results[name] = res
        json.dump(results, open(d / a.out, "w"), default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))


if __name__ == "__main__":
    main()
