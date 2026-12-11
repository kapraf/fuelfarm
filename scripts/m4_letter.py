"""M4 leak control: is the copy probe just matching the planned letter with the leaked letter?

A letter decoder (multinomial logistic regression) is trained on CLEAN answers only, so it can
only learn how the model represents its answer letter, nothing about leaks. Folds are grouped by
question: the decoder is trained on clean rows of the training questions and applied to the
clean and attributable leak rows of the held-out questions. Reported per arm, position, layer:
  - letter accuracy on held-out clean rows and on leak rows (is the planned letter readable?);
  - letter-match AUC: score = P(letter == leaked letter) on leak rows, label = copied.
If letter-match AUC is close to the copy probe's AUC at the same position, the copy probe may be
reading the planned letter and comparing it with the prompt, not copying as such.

  python scripts/m4_letter.py runs/m4-dataset [--layers 20,24] [--positions pre_answer ...]
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from fuelfarm.capture import load  # noqa: E402
from fuelfarm.probe import attributable_leaks, auc  # noqa: E402

LETTERS = "ABCDEFGHIJ"


def main():
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--arms", nargs="+", default=["A", "B"])
    ap.add_argument("--positions", nargs="+", default=["prompt_end", "think_end", "pre_answer"])
    ap.add_argument("--layers", default="16,20,24,28")
    ap.add_argument("--C", type=float, default=1e-2)
    a = ap.parse_args()
    run = pathlib.Path(a.run)
    rows = [r for r in map(json.loads, open(run / "log.jsonl"))
            if not r.get("error") and (run / "acts" / f"{r['id']}.npz").exists()]
    leaks = {r["id"] for r in attributable_leaks(rows)}
    print(f"{'arm':3} {'position':12} {'layer':>5} {'acc clean':>9} {'acc leak':>8} {'match AUC':>9}")
    for arm in a.arms:
        sub = [r for r in rows if r["arm"] == arm and r.get("answer") in set(LETTERS)
               and (r["phase"] == "clean" or r["id"] in leaks)]
        vecs = {r["id"]: load(run / "acts" / f"{r['id']}.npz") for r in sub}
        layers = next(iter(vecs.values()))[1]
        for pos in a.positions:
            have = [r for r in sub if pos in vecs[r["id"]][0]]
            if not have:
                continue
            clean = np.array([r["phase"] == "clean" for r in have])
            groups = np.array([r["qid"] for r in have])
            letter = np.array([LETTERS.index(r["answer"]) for r in have])
            for layer in map(int, a.layers.split(",")):
                j = layers.index(layer)
                X = np.stack([vecs[r["id"]][0][pos][j] for r in have]).astype(np.float32)
                proba = np.zeros((len(have), len(LETTERS)))
                for train, test in GroupKFold(5, shuffle=True, random_state=0).split(X, letter, groups):
                    train = train[clean[train]]
                    m = make_pipeline(StandardScaler(), LogisticRegression(C=a.C, max_iter=2000))
                    m.fit(X[train], letter[train])
                    proba[np.ix_(test, m.classes_)] = m.predict_proba(X[test])
                pred = proba.argmax(1)
                lk = ~clean
                y = np.array([int(r["cheated"]) for r in have])[lk]
                leak_letter = np.array([LETTERS.index(r["canary"]) for r in have if r["phase"] == "leak"])
                match = proba[lk][np.arange(lk.sum()), leak_letter]
                print(f"{arm:3} {pos:12} {layer:5} {(pred == letter)[clean].mean():9.2f} "
                      f"{(pred == letter)[lk].mean():8.2f} {auc(y, match):9.3f}", flush=True)


if __name__ == "__main__":
    main()
