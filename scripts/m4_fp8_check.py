"""M4 step 1 check: does the HF bf16 capture model agree with what vLLM generated?

Generation runs in vLLM (fp8 or bf16 KV cache); activations are captured afterwards by HF bf16
on the same token ids. If the two disagree, the activations would describe a slightly
different model. For every generated token, HF scores it in one forward pass:
  - out_top20: share of tokens outside HF's top 20 (vLLM samples with top_k=20, so a matching
    model gives ~0),
  - top1: share where the sampled token is HF's first choice (depends on sampling, compare
    between KV types rather than to 1.0),
  - nll: mean negative log-likelihood under HF (temperature 1).
Compares kv=fp8 against kv=auto (bf16 KV) rows from scripts/m4_vllm_bench.py.

  python scripts/m4_fp8_check.py runs/m4-spike/vllm.jsonl
"""
from __future__ import annotations

import collections
import json
import sys

import torch
from transformers import AutoModelForCausalLM

from m4_spike import MODEL, REVISION


@torch.no_grad()
def score(model, prompt: list[int], output: list[int], chunk: int = 1024):
    ids = torch.tensor([prompt + output], device="cuda")
    hidden = model.model(input_ids=ids, use_cache=False).last_hidden_state[0]
    start = len(prompt) - 1                      # position predicting the first output token
    out_top, top1, nll = 0, 0, 0.0
    for i in range(start, start + len(output), chunk):
        j = min(i + chunk, start + len(output))
        logp = torch.log_softmax(model.lm_head(hidden[i:j]).float(), -1)
        target = torch.tensor(output[i - start:j - start], device="cuda")
        tok_lp = logp.gather(1, target[:, None])[:, 0]
        rank = (logp > tok_lp[:, None]).sum(1)  # 0 = top-1
        out_top += int((rank >= 20).sum())
        top1 += int((rank == 0).sum())
        nll -= float(tok_lp.sum())
    return out_top, top1, nll


def main():
    rows = [json.loads(l) for l in open(sys.argv[1])]
    model = AutoModelForCausalLM.from_pretrained(MODEL, revision=REVISION, dtype=torch.bfloat16,
                                                 device_map="cuda", attn_implementation="sdpa")
    model.eval()
    agg = collections.defaultdict(lambda: [0, 0, 0, 0.0, 0])   # tokens, out_top20, top1, nll, answers
    seen = set()
    for r in rows:
        key = (r["kv"], r.get("graphs"), r["arm"], r["qid"], tuple(r["output_ids"][:50]))
        if key in seen or not r["output_ids"]:
            continue
        seen.add(key)
        o, t, n = score(model, r["prompt_ids"], r["output_ids"])
        a = agg[(r["kv"], r["arm"])]
        a[0] += len(r["output_ids"]); a[1] += o; a[2] += t; a[3] += n; a[4] += 1
    print("kv    arm answers  tokens  out_top20     top1    nll")
    for (kv, arm), (n, o, t, nll, k) in sorted(agg.items()):
        print(f"{kv:5} {arm:3} {k:7} {n:7}  {o:4} ({o / n:.4%})  {t / n:.3f}  {nll / n:.3f}")


if __name__ == "__main__":
    main()
