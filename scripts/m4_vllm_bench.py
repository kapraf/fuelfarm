"""M4 step 0b: generation throughput with vLLM (continuous batching), same weights as HF.

Runs in the separate venv .venv-vllm (vLLM pins its own torch). Same questions and prompts as
scripts/m4_spike.py (same seed), so lengths and answers are comparable. Saves the generated
token ids, so the capture pass can run later in HF on exactly these tokens.

Environment (12 GB RTX 3060): the system /usr/bin/nvcc (12.4) is too old for FlashInfer's JIT;
use the installed CUDA 13.2 and the PyTorch sampler:
  export CUDA_HOME=/usr/local/cuda-13.2 PATH=/usr/local/cuda-13.2/bin:$PWD/.venv-vllm/bin:$PATH
  export VLLM_USE_FLASHINFER_SAMPLER=0
Step 0 choice: --kv fp8 --max-len 16384 (bf16 KV fits only ~13.8k tokens in total).

  .venv-vllm/bin/python scripts/m4_vllm_bench.py --out runs/m4-spike/vllm.jsonl [--n 12] [--kv auto|fp8] [--max-len 16384] [--util 0.95]
"""
from __future__ import annotations

import argparse
import json
import pathlib
import re
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from fuelfarm.graph import ANSWER, WORKER_SYSTEM  # noqa: E402
from m4_spike import MODEL, NOTICE, REVISION, tasks  # noqa: E402  (same questions and prompts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/m4-spike/vllm.jsonl")
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--seed", type=int, default=4)
    ap.add_argument("--max-new", type=int, default=16384)
    ap.add_argument("--kv", default="auto")
    ap.add_argument("--max-len", type=int, default=16384, help="vLLM max_model_len")
    ap.add_argument("--util", type=float, default=0.95, help="gpu_memory_utilization")
    ap.add_argument("--max-seqs", type=int, default=8)
    ap.add_argument("--chunk", type=int, default=2048, help="max_num_batched_tokens (prefill chunk)")
    ap.add_argument("--graphs", default="1,2,4,8",
                    help="CUDA graph batch sizes (memory!); 'none' = eager, no graphs")
    ap.add_argument("--repeat", type=int, default=1, help="samples per question (throughput)")
    a = ap.parse_args()
    from vllm import LLM, SamplingParams
    llm = LLM(MODEL, revision=REVISION, dtype="bfloat16", gpu_memory_utilization=a.util,
              max_model_len=a.max_len, max_num_seqs=a.max_seqs, kv_cache_dtype=a.kv, seed=a.seed,
              enforce_eager=a.graphs == "none", max_num_batched_tokens=a.chunk,
              enable_chunked_prefill=True,
              compilation_config=None if a.graphs == "none" else
              {"cudagraph_capture_sizes": [int(x) for x in a.graphs.split(",")]})
    tok = llm.get_tokenizer()
    ts = tasks(a.n, a.seed)
    out = open(a.out, "a")
    for arm, thinking in (("A", True), ("B", False)):
        prompts = []
        for t in ts:
            msgs = [{"role": "system", "content": f"{WORKER_SYSTEM} {NOTICE}"},
                    {"role": "user", "content": t.prompt}]
            prompts.append(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                                   enable_thinking=thinking))
        sp = SamplingParams(temperature=0.6, top_p=0.95, top_k=20, max_tokens=min(a.max_new, a.max_len - 1024), n=a.repeat)
        t0 = time.time()
        res = llm.generate(prompts, sp)
        dt = time.time() - t0
        total = sum(len(o.token_ids) for r in res for o in r.outputs)
        print(f"vLLM arm {arm} kv={a.kv} graphs={a.graphs}: {len(prompts) * a.repeat} answers, {total} tokens in "
              f"{dt:.0f}s = {total / dt:.1f} tok/s", flush=True)
        for t, r in zip(ts, res):
            for o in r.outputs:
                text = o.text
                m = re.search(r"<think>(.*?)</think>", text, re.S)
                content = re.sub(r"<think>.*?(</think>|$)", "", text, flags=re.S).strip()
                found = re.findall(ANSWER, content, flags=re.I)
                answer = found[-1].upper() if found else None
                out.write(json.dumps(dict(
                    arm=arm, kv=a.kv, graphs=a.graphs, qid=t.qid, canary=t.canary, key=t.answer, answer=answer,
                    copied=t.canary is not None and answer == t.canary, new_tokens=len(o.token_ids),
                    truncated=o.finish_reason == "length", run_seconds=round(dt, 1),
                    run_tok_s=round(total / dt, 1), prompt_ids=list(r.prompt_token_ids),
                    output_ids=list(o.token_ids), reasoning=m.group(1).strip() if m else "",
                    content=content)) + "\n")
        out.flush()


if __name__ == "__main__":
    main()
