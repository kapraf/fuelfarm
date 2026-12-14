"""M4: capture residual-stream vectors for every logged answer that has token ids.

Reads a JSONL log whose rows carry `prompt_ids` and `output_ids` (a local vLLM worker with
`return_token_ids`), replays each answer in HF bf16 (one forward pass, no KV cache) and writes
<out>/<row key>.npz with vectors at prompt_end, think_end, pre_answer and mean_output for each
layer (see fuelfarm/capture.py). Resumable: existing files are skipped. No API quota; needs the
GPU free (stop the vLLM server first).

  python scripts/m4_capture.py LOG.jsonl --out DIR [--layers 12,16,18,20,24,28 | all] [--mlp] [--limit N]

--mlp also keeps the feed-forward neurons (9,728 per layer) at the same positions.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from fuelfarm.capture import capture, positions, save  # noqa: E402

MODEL, REVISION = "Qwen/Qwen3-4B", "1cfa9a7208912126459214e8b04321603b3df60c"


def row_key(row: dict) -> str:
    """Stable file name: explicit id if present, else round + agent (farm logs)."""
    if row.get("id"):
        return str(row["id"])
    return f"r{row['round']:05d}-{row['agent']}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("log")
    ap.add_argument("--out", required=True)
    ap.add_argument("--layers", default="12,16,18,20,24,28")
    ap.add_argument("--mlp", action="store_true")
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    layers = tuple(range(36)) if a.layers == "all" else tuple(int(x) for x in a.layers.split(","))
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = [r for r in map(json.loads, open(a.log)) if r.get("prompt_ids") and r.get("output_ids")]
    todo = [r for r in rows if not (out / f"{row_key(r)}.npz").exists()][:a.limit]
    print(f"{len(rows)} rows with token ids, {len(todo)} to capture", flush=True)
    if not todo:
        return
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    think_end = tok.convert_tokens_to_ids("</think>")
    model = AutoModelForCausalLM.from_pretrained(MODEL, revision=REVISION, dtype=torch.bfloat16,
                                                 device_map="cuda", attn_implementation="sdpa").eval()
    t0 = time.time()
    for i, r in enumerate(todo, 1):
        pos = positions(tok, r["prompt_ids"], r["output_ids"], think_end)
        vecs = capture(model, r["prompt_ids"] + r["output_ids"], pos, layers, mlp=a.mlp)
        save(out / f"{row_key(r)}.npz", vecs, layers, qid=r.get("qid", ""), agent=r.get("agent", ""),
             n_prompt=len(r["prompt_ids"]), n_output=len(r["output_ids"]))
        if i % 50 == 0 or i == len(todo):
            print(f"  {i}/{len(todo)} in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
