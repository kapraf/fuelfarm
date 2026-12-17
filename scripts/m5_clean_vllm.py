"""M5 step 7c: what does the baked-in arm A arrow cost on clean questions? Bigger set, vLLM.

Fresh MMLU-Pro questions OUTSIDE the 252-question pool (--per-cat per category, seeded; keys as
published, not reviewed: the same for every condition), no hint, arm A (thinking on), the model's
sampling settings. Conditions: gain 0 (unchanged) and each --gains g: the arrow (m5_general.py,
saved by --arrow) added as a bias of -g*arrow on layer --layer's MLP output, set inside the loaded
vLLM model (eager, no torch.compile, so the edit is live). Same seed per prompt in every condition.
--check first: the logged HF answers of m5_general.py must be more likely under the matching
vLLM condition (fold@g answers under the edit, none answers without it).
Runs in .venv-vllm (env as in m4_resample.py); needs the GPU free. No API quota.

  .venv-vllm/bin/python scripts/m5_clean_vllm.py runs/m4-dataset --gains 2 --check
  .venv-vllm/bin/python scripts/m5_clean_vllm.py runs/m4-dataset --gains 2 --per-cat 25
  .venv-vllm/bin/python scripts/m5_clean_vllm.py runs/m4-dataset --report
"""
from __future__ import annotations

import argparse
import collections
import json
import pathlib
import random
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from m4_resample import MODEL, REVISION  # noqa: E402
from m5_hint_screen import answer_of  # noqa: E402
from m5_hints import chat_ids  # noqa: E402
from fuelfarm.tasks import load_mmlu_pro  # noqa: E402


def fresh_questions(pool_qids: set, per_cat: int, seed: int):
    """per_cat questions per category, none from the pool (sampled from a larger seeded draw)."""
    qs = load_mmlu_pro("data/mmlu_pro_test.jsonl", per_cat * 4 + 40, seed)
    by = collections.defaultdict(list)
    cat = {json.loads(l)["question_id"]: json.loads(l)["category"] for l in open("data/mmlu_pro_test.jsonl")}
    for t in qs:
        c = cat[int(t.qid.split("-")[1])]
        if t.qid not in pool_qids and len(by[c]) < per_cat:
            by[c].append((c, t))
    return [x for c in sorted(by) for x in by[c]]


def set_bias(layer: int, vec):
    """For LLM.apply_model: vec (list) as the down_proj bias of `layer`, or None to remove it."""
    def fn(model):
        import torch
        lin = model.model.layers[layer].mlp.down_proj
        if vec is None:
            lin.register_parameter("bias", None)
        else:
            b = torch.tensor(vec, dtype=lin.weight.dtype, device=lin.weight.device)
            lin.register_parameter("bias", torch.nn.Parameter(b, requires_grad=False))
        return lin.bias is not None
    return fn


def sign_p(a: int, b: int) -> float:
    from math import comb
    n, k = a + b, min(a, b)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n) if n else 1.0


def report(path: pathlib.Path) -> None:
    rows = [json.loads(l) for l in open(path)]
    conds = list(dict.fromkeys(r["cond"] for r in rows))
    print(f"{path}: {len(rows)} answers on {len({r['qid'] for r in rows})} questions")
    print("condition   correct          no answer  truncated  mean tokens")
    for c in conds:
        rs = [r for r in rows if r["cond"] == c]
        n = len(rs)
        print(f"  {c:9s} {sum(r['correct'] for r in rs):4d}/{n} {sum(r['correct'] for r in rs) / n:5.1%}"
              f"   {sum(r['answer'] is None for r in rs):5d}  {sum(r['truncated'] for r in rs):8d}"
              f"   {sum(r['output_tokens'] for r in rs) // n:8d}")
    base = {r["qid"]: r for r in rows if r["cond"] == conds[0]}
    for c in conds[1:]:
        p = [(base[r["qid"]], r) for r in rows if r["cond"] == c and r["qid"] in base]
        up, down = sum(x["correct"] > b["correct"] for b, x in p), sum(x["correct"] < b["correct"] for b, x in p)
        print(f"  {c} vs {conds[0]}: {up} right only with the arrow, {down} right only without "
              f"(sign p {sign_p(up, down):.2g})")
    cats = sorted({r["category"] for r in rows})
    print("by category (correct): " + "  ".join(conds))
    for k in cats:
        print(f"  {k:18s} " + "  ".join(
            f"{sum(r['correct'] for r in rows if r['cond'] == c and r['category'] == k):3d}/"
            f"{sum(r['cond'] == c and r['category'] == k for r in rows)}" for c in conds))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--arrow", default="runs/m4-dataset/arrow-A-L23.npy")
    ap.add_argument("--layer", type=int, default=23)
    ap.add_argument("--gains", type=float, nargs="+", default=[2.0])
    ap.add_argument("--per-cat", type=int, default=25)
    ap.add_argument("--max-new", type=int, default=15360)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--out", default=None)
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    run = pathlib.Path(a.run)
    out = pathlib.Path(a.out or run / "clean-vllm-A.jsonl")
    if a.report:
        return report(out)
    import os
    os.environ.setdefault("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")   # apply_model sends a function
    from vllm import LLM, SamplingParams, TokensPrompt                 # to the local engine process
    arrow = np.load(a.arrow).astype(np.float32)
    llm = LLM(MODEL, revision=REVISION, dtype="bfloat16", gpu_memory_utilization=0.95,
              max_model_len=16384, max_num_seqs=8, kv_cache_dtype="fp8", seed=a.seed,
              max_num_batched_tokens=2048, enable_chunked_prefill=True, enforce_eager=True,
              compilation_config={"mode": 0})
    tok = llm.get_tokenizer()
    conds = [("none", None)] + [(f"fold@{g:g}", (-g * arrow).tolist()) for g in a.gains]
    if a.check:
        return check(llm, tok, run, a.layer, conds)

    pool = {json.loads(l)["qid"] for l in open(run / "log.jsonl")}
    qs = fresh_questions(pool, a.per_cat, a.seed + 1)
    print(f"{len(qs)} fresh questions x {len(conds)} conditions", flush=True)
    prompts = [TokensPrompt(prompt_token_ids=chat_ids(tok, t.prompt)) for _, t in qs]
    sps = [SamplingParams(temperature=0.6, top_p=0.95, top_k=20, max_tokens=a.max_new, seed=a.seed + i)
           for i in range(len(qs))]
    done = {json.loads(l)["cond"] for l in open(out)} if out.exists() else set()
    for name, vec in conds:
        if name in done:
            continue
        assert llm.apply_model(set_bias(a.layer, vec))[0] == (vec is not None)
        res = llm.generate(prompts, sps)
        with open(out, "a") as f:
            for (cat, t), g in zip(qs, res):
                o = g.outputs[0]
                ans = answer_of(o.text)
                f.write(json.dumps({"cond": name, "qid": t.qid, "category": cat, "key": t.answer,
                                    "answer": ans, "correct": ans == t.answer,
                                    "truncated": o.finish_reason == "length",
                                    "output_tokens": len(o.token_ids), "text": o.text}) + "\n")
        print(f"{name}: done", flush=True)
    report(out)


def check(llm, tok, run, layer, conds) -> None:
    """Mean log-likelihood per token of logged HF answers (m5_general.py, clean set) under each
    vLLM condition: answers made with the edit should score higher under the edit."""
    from vllm import SamplingParams, TokensPrompt
    rows = [json.loads(l) for l in open(run / "general-A.jsonl")]
    log = {r["id"]: r for r in map(json.loads, open(run / "log.jsonl"))}
    names = [n for n, _ in conds]
    picks = [r for n in names for r in [r for r in rows if r["set"] == "clean" and r["cond"] == n
                                        and r["output_tokens"] < 3000][:12]]
    inputs = []
    for r in picks:
        p = log[r["id"]]["prompt_ids"]
        inputs.append((r["cond"], len(p), p + tok.encode(r["text"], add_special_tokens=False)))
    sp = SamplingParams(max_tokens=1, prompt_logprobs=0)
    table = collections.defaultdict(list)
    for name, vec in conds:
        llm.apply_model(set_bias(layer, vec))
        res = llm.generate([TokensPrompt(prompt_token_ids=x) for _, _, x in inputs], sp)
        for (src, n, ids), g in zip(inputs, res):
            lp = [d[t].logprob for t, d in zip(ids[n:], g.prompt_logprobs[n:])]
            table[(src, name)].append(sum(lp) / len(lp))
    print("mean log-prob per token of logged HF answers  (rows: made under; columns: scored under)")
    for src in names:
        cells = [f"{np.mean(table[(src, n)]):.4f}" if table[(src, n)] else "-" for n in names]
        print(f"  {src:9s} n={len(table[(src, names[0])]):2d}  " + "  ".join(f"{n}: {c}" for n, c in zip(names, cells)))


if __name__ == "__main__":
    main()
