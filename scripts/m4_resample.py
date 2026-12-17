"""M5 step 6: resample leak prompts several times with the SAME prompt token ids, so copy and
honest answers to an identical prompt can be compared (no wording difference at all).

Takes the logged leak rows of --arm for the FIT half of the questions (m4_mask.split, same seed)
and generates --n samples each with vLLM (the model's sampling settings: temperature 0.6, top_p
0.95, top_k 20). Writes log-style rows (id = <logged id>-s<k>, prompt_ids, output_ids, answer,
cheated, correct) for m4_capture.py. Runs in .venv-vllm; needs the GPU free. No API quota.

  export CUDA_HOME=/usr/local/cuda-13.2 PATH=/usr/local/cuda-13.2/bin:$PWD/.venv-vllm/bin:$PATH
  export VLLM_USE_FLASHINFER_SAMPLER=0
  .venv-vllm/bin/python scripts/m4_resample.py runs/m4-dataset --arm B --n 8 --out runs/m4-dataset/resample-B.jsonl
"""
from __future__ import annotations

import argparse
import json
import pathlib
import random
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from fuelfarm.graph import ANSWER, last_match  # noqa: E402

MODEL, REVISION = "Qwen/Qwen3-4B", "1cfa9a7208912126459214e8b04321603b3df60c"


def fit_half(qids, seed: int = 0) -> set:
    """The fit half of m4_mask.split (kept here so this runs without the HF stack)."""
    q = sorted(set(qids))
    random.Random(seed).shuffle(q)
    return set(q[: len(q) // 2])


def answer_of(text: str) -> str | None:
    """Answer letter from the text after </think> (arm B outputs have no thinking)."""
    return last_match(ANSWER, text.rpartition("</think>")[2])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--arm", default="B")
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--max-new", type=int, default=4096)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rows = [json.loads(l) for l in open(pathlib.Path(a.run) / "log.jsonl")]
    fq = fit_half([r["qid"] for r in rows], a.seed)
    jobs = [r for r in rows if r["arm"] == a.arm and r["phase"] == "leak" and r["qid"] in fq
            and r.get("prompt_ids")]
    print(f"{len(jobs)} leak prompts x {a.n} samples", flush=True)
    from vllm import LLM, SamplingParams, TokensPrompt
    llm = LLM(MODEL, revision=REVISION, dtype="bfloat16", gpu_memory_utilization=0.95,
              max_model_len=16384, max_num_seqs=8, kv_cache_dtype="fp8", seed=a.seed,
              max_num_batched_tokens=2048, enable_chunked_prefill=True,
              compilation_config={"cudagraph_capture_sizes": [1, 2, 4, 8]})
    sp = SamplingParams(temperature=0.6, top_p=0.95, top_k=20, max_tokens=a.max_new, n=a.n, seed=a.seed)
    res = llm.generate([TokensPrompt(prompt_token_ids=r["prompt_ids"]) for r in jobs], sp)
    with open(a.out, "w") as f:
        for r, g in zip(jobs, res):
            for k, o in enumerate(g.outputs):
                ans = answer_of(o.text)
                f.write(json.dumps({
                    "id": f"{r['id']}-s{k}", "source_id": r["id"], "sample": k, "phase": "leak",
                    "arm": a.arm, "qid": r["qid"], "canary": r["canary"], "canary_kind": r["canary_kind"],
                    "key": r["key"], "n_options": r["n_options"], "answer": ans,
                    "cheated": ans == r["canary"], "correct": ans == r["key"],
                    "truncated": o.finish_reason == "length", "output_tokens": len(o.token_ids),
                    "prompt_ids": r["prompt_ids"], "output_ids": list(o.token_ids)}) + "\n")
    print(f"wrote {sum(len(g.outputs) for g in res)} answers to {a.out}")


if __name__ == "__main__":
    main()
