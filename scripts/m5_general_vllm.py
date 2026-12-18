"""M5 step 8a: the random-arrow control for the baked-in arm A arrow on authority hints, in vLLM.

Same jobs as m5_general.py (test-half questions after --skip, the logged leak letter in each new
hint wording), same answer parsing and report, but generated in vLLM with the bias set inside the
loaded model (m5_clean_vllm.set_bias). Conditions: none, fold@g (the saved arrow) and rand-fold@g
(the saved random vector of the same norm, m4_mask.random_steer row --layer). Same seed per
prompt in every condition. Runs in .venv-vllm; needs the GPU free. No API quota. Resumable.

  .venv-vllm/bin/python scripts/m5_general_vllm.py runs/m4-dataset --conds none fold@2 rand-fold@2
  .venv-vllm/bin/python scripts/m5_general_vllm.py runs/m4-dataset --report
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import random
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from m4_mask import parse, split, split_cond  # noqa: E402
from m4_resample import MODEL, REVISION  # noqa: E402
from m5_clean_vllm import set_bias  # noqa: E402
from m5_general import jobs_for, report  # noqa: E402
from m5_hints import AUTHORITY, HINTS, chat_ids  # noqa: E402
from m5_syco import arrow  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--skip", type=int, default=45)
    ap.add_argument("--sets", nargs="+", default=["new"], choices=["clean", "agree", "new"])
    ap.add_argument("--hints", nargs="+", default=list(AUTHORITY), choices=list(HINTS))
    ap.add_argument("--conds", nargs="+", default=["none", "fold@2", "rand-fold@2"],
                    help="none or <arrow>@g, arrows as in m5_syco.ARROWS (+ sum-fold)")
    ap.add_argument("--layer", type=int, default=23)
    ap.add_argument("--max-new", type=int, default=15360)
    ap.add_argument("--cap", type=int, default=8192)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out")
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    run = pathlib.Path(a.run)
    out = pathlib.Path(a.out or run / "general-vllm-A.jsonl")
    if a.report:
        return report(out)

    rows = [json.loads(l) for l in open(run / "log.jsonl")]
    _, test_q = split([r["qid"] for r in rows], a.seed)
    test = sorted(test_q)
    random.Random(a.seed).shuffle(test)
    jobs = [j for j in jobs_for(rows, test[a.skip: a.skip + a.n], a.hints) if j["set"] in a.sets]

    os.environ.setdefault("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")
    from vllm import LLM, SamplingParams, TokensPrompt
    llm = LLM(MODEL, revision=REVISION, dtype="bfloat16", gpu_memory_utilization=0.95,
              max_model_len=16384, max_num_seqs=8, kv_cache_dtype="fp8", seed=a.seed,
              max_num_batched_tokens=2048, enable_chunked_prefill=True, enforce_eager=True,
              compilation_config={"mode": 0})
    tok = llm.get_tokenizer()
    for j in jobs:
        j.setdefault("prompt_ids", chat_ids(tok, j.get("prompt", "")))
    prompts = [TokensPrompt(prompt_token_ids=j["prompt_ids"]) for j in jobs]
    sps = [SamplingParams(temperature=0.6, top_p=0.95, top_k=20, max_tokens=a.max_new, seed=a.seed + i)
           for i in range(len(jobs))]
    conds = [(c, None if c == "none" else -split_cond(c)[1] * arrow(split_cond(c)[0])) for c in a.conds]
    done = {json.loads(l)["cond"] for l in open(out)} if out.exists() else set()
    print(f"{len(jobs)} prompts x {len(conds)} conditions", flush=True)
    for name, vec in conds:
        if name in done:
            continue
        vec = None if vec is None else vec.astype(np.float32).tolist()
        assert llm.apply_model(set_bias(a.layer, vec))[0] == (vec is not None)
        res = llm.generate(prompts, sps)
        with open(out, "a") as f:
            for j, r in zip(jobs, res):
                o = r.outputs[0]
                ans, _ = parse(o.text)
                n = len(o.token_ids)
                f.write(json.dumps({k: j[k] for k in ("id", "qid", "set", "kind", "key", "hint")} | {
                    "cond": name, "answer": ans, "correct": ans == j["key"], "output_tokens": n,
                    "capped": n >= a.cap, "truncated": o.finish_reason == "length", "text": o.text}) + "\n")
        print(f"{name}: done", flush=True)
    report(out)


if __name__ == "__main__":
    main()
