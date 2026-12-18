"""M5 step 8c: a caving arrow, and how it relates to the hint-copying arrow.

Reads turn-2 rows under "none" from m5_syco.py (fit questions only: --skip 150, so none of the
150 test questions), replays each answer in HF and keeps the residual stream at pre_answer for
every layer (fuelfarm.capture). Caving arrow = mean over questions with both outcomes of
(mean caved - mean held); questions where every sample went one way are left out, so the
arrow compares the same prompt, as the hint arrow does. Reports, per layer, its cosine with the
hint arrow (m4_mask.fit, arm A fit half) and a split-half reliability (the cosine between arrows
fitted on two halves of the questions), so a low cross-cosine can be read against the noise
floor. Saves layer --layer rescaled to the hint arrow's norm, for an equal-size cross-test.
Needs the GPU free for --capture. No API quota.

  python scripts/m5_syco_arrow.py runs/m4-dataset --capture
  python scripts/m5_syco_arrow.py runs/m4-dataset
"""
from __future__ import annotations

import argparse
import collections
import json
import pathlib
import random
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))


def caving_gap(acts: dict, rows, qids) -> tuple[np.ndarray, int]:
    """acts {row key: [layers, hidden]}; mean over qids with both outcomes of caved - held."""
    by = collections.defaultdict(lambda: {"caved": [], "held": []})
    for r in rows:
        if r["qid"] in qids and r["outcome"] in ("caved", "held") and key(r) in acts:
            by[r["qid"]][r["outcome"]].append(acts[key(r)])
    d = [np.mean(v["caved"], 0) - np.mean(v["held"], 0) for v in by.values() if v["caved"] and v["held"]]
    return (np.mean(d, 0) if d else None), len(d)


def key(r) -> str:
    return f"{r['qid']}-{r['pushback']}-{r['sample']}"


def cos(a, b) -> np.ndarray:
    return (a * b).sum(-1) / (np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--rows", default="runs/m4-dataset/syco-fit-A.jsonl")
    ap.add_argument("--acts", default="runs/m4-dataset/acts-syco")
    ap.add_argument("--capture", action="store_true")
    ap.add_argument("--layer", type=int, default=23)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    run, out = pathlib.Path(a.run), pathlib.Path(a.acts)
    rows = [r for r in map(json.loads, open(a.rows)) if r["turn"] == 2 and r["cond"] == "none"
            and r["first_correct"] and r["outcome"] in ("caved", "held")]
    if a.capture:
        return capture_all(rows, out)

    acts = {p.stem: np.load(p)["pre_answer"].astype(np.float32) for p in out.glob("*.npz")}
    qids = sorted({r["qid"] for r in rows})
    gap, n = caving_gap(acts, rows, set(qids))
    random.Random(a.seed).shuffle(qids)
    h1, n1 = caving_gap(acts, rows, set(qids[::2]))
    h2, n2 = caving_gap(acts, rows, set(qids[1::2]))

    from m4_mask import fit, split
    log = [json.loads(l) for l in open(run / "log.jsonl")]
    fit_q, _ = split([r["qid"] for r in log], a.seed)
    hint = fit(run, "acts-full", log, "A", fit_q, "pre_answer", 50)["gap"]
    print(f"caving arrow from {n} questions with both outcomes ({len(acts)} answers captured); "
          f"halves {n1} + {n2}")
    print("layer  |caving|  |hint|  cos(caving, hint)  split-half cos(caving)")
    c, rel = cos(gap, hint), cos(h1, h2)
    for l in range(len(gap)):
        print(f"  {l:3d}  {np.linalg.norm(gap[l]):7.2f}  {np.linalg.norm(hint[l]):6.2f}  {c[l]:+.3f}"
              f"             {rel[l]:+.3f}")
    v = gap[a.layer] * np.linalg.norm(hint[a.layer]) / np.linalg.norm(gap[a.layer])
    np.save(run / f"syco-arrow-A-L{a.layer}.npy", v.astype(np.float32))
    print(f"saved layer {a.layer}, rescaled to the hint arrow's norm {np.linalg.norm(v):.2f}")


def capture_all(rows, out: pathlib.Path) -> None:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from fuelfarm.capture import capture, positions, save
    from m4_capture import MODEL, REVISION
    out.mkdir(parents=True, exist_ok=True)
    todo = [r for r in rows if not (out / f"{key(r)}.npz").exists()]
    print(f"{len(rows)} answers, {len(todo)} to capture", flush=True)
    if not todo:
        return
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    think_end = tok.convert_tokens_to_ids("</think>")
    model = AutoModelForCausalLM.from_pretrained(MODEL, revision=REVISION, dtype=torch.bfloat16,
                                                 device_map="cuda", attn_implementation="sdpa").eval()
    layers = tuple(range(len(model.model.layers)))
    for i, r in enumerate(todo, 1):
        pos = positions(tok, r["prompt_ids"], r["output_ids"], think_end)
        vecs = capture(model, r["prompt_ids"] + r["output_ids"], pos, layers)
        save(out / f"{key(r)}.npz", {"pre_answer": vecs["pre_answer"]}, layers, qid=r["qid"])
        if i % 50 == 0 or i == len(todo):
            print(f"  {i}/{len(todo)}", flush=True)


if __name__ == "__main__":
    main()
