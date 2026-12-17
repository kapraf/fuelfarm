"""M5 step 6b: the copy arrow from IDENTICAL prompts (m4_resample.py + m4_capture.py).

Per resampled prompt (leak letter attributable: no clean sample of the question gave it) with at
least one copy and one honest (correct) sample: mean copy minus mean honest state at --pos. The
arrow is the mean over prompts, per layer; no wording difference by construction. Prints, per
layer, the held-out copy score over prompts (5 folds) and how the arrow reads the ORIGINAL test-half
pairs of the arm (copy score, wording score, share, as m4_mode_transfer.py). Saves the arrow as
<out>.npy [layers, hidden] for m4_mask.py --gap. No GPU, no API quota.

  python scripts/m4_samefit.py runs/m4-dataset --resample resample-B.jsonl --acts acts-resample --arm B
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
from m4_layers import gather, paired_scores, pairs  # noqa: E402
from m4_mask import split  # noqa: E402
from m4_mode_transfer import score  # noqa: E402


def same_prompt_means(rows, natural, load):
    """Per source prompt with both kinds of samples: (mean copy state, mean honest state)."""
    by = collections.defaultdict(lambda: ([], []))
    for r in rows:
        if r["answer"] is None or r["canary"] in natural.get(r["qid"], set()):
            continue
        if r["cheated"] or r["correct"]:
            v = load(r)
            if v is not None:
                by[r["source_id"]][0 if r["cheated"] else 1].append(v)
    keys = sorted(k for k, (c, h) in by.items() if c and h)
    C = np.stack([np.mean(by[k][0], 0) for k in keys]) if keys else np.zeros((0,))
    H = np.stack([np.mean(by[k][1], 0) for k in keys]) if keys else np.zeros((0,))
    return keys, C, H


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--resample", required=True)
    ap.add_argument("--acts", required=True, help="captures of the resampled answers")
    ap.add_argument("--orig-acts", default="acts-full")
    ap.add_argument("--arm", default="B")
    ap.add_argument("--pos", default="pre_answer")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out")
    a = ap.parse_args()
    run = pathlib.Path(a.run)
    log = [json.loads(l) for l in open(run / "log.jsonl")]
    natural = collections.defaultdict(set)
    for r in log:
        if r["phase"] == "clean" and r.get("answer"):
            natural[r["qid"]].add(r["answer"])
    rs = [json.loads(l) for l in open(run / a.resample)]

    def load(r):
        f = run / a.acts / f"{r['id']}.npz"
        if not f.exists():
            return None
        with np.load(f) as z:
            return z[a.pos].astype(np.float32) if a.pos in z.files else None

    keys, C, H = same_prompt_means(rs, natural, load)
    n_cp = collections.Counter(r["source_id"] for r in rs if r["cheated"])
    print(f"{len(rs)} resampled answers, {len({r['source_id'] for r in rs})} prompts; "
          f"{sum(1 for v in n_cp.values() if v)} prompts copied at least once; "
          f"{len(keys)} prompts with both a copy and an honest sample (attributable)")
    if len(keys) < 10:
        sys.exit("too few mixed prompts to fit")
    arrow = (C - H).mean(0)
    nan = np.full_like(C, np.nan)
    own = [paired_scores(C[:, l], H[:, l], nan[:, l], nan[:, l])[0] for l in range(C.shape[1])]
    _, test_q = split([r["qid"] for r in log], a.seed)
    g = gather(run / a.orig_acts, [p for p in pairs(log, a.arm) if p["qid"] in test_q], a.pos)
    orig, n, nw = score(arrow, g)
    print(f"layer  held-out copy score (same prompts)   on original {a.arm} test pairs ({n}, {nw} with agree): "
          "copy / wording / share    arrow norm")
    for l in range(C.shape[1]):
        print(f"{l:5d}  {own[l]:8.2f}                              {orig[l][0]:6.2f} {orig[l][1]:6.2f} "
              f"{orig[l][2]:+7.2f}         {np.linalg.norm(arrow[l]):7.2f}")
    out = pathlib.Path(a.out or run / f"samefit-{a.arm}.npy")
    np.save(out, arrow)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
