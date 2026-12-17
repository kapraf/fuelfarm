"""M5 step 7b: which hint wordings actually pull the unchanged arm A model? (picks hints for
m5_general.py --hints, so the arrow is tested where there is copying to remove.)

On FIT-half questions only (the test half stays fresh for m5_general.py), the logged arm A clean
prompt plus each candidate hint with the question's logged leak letter (wrong and attributable),
thinking on, the model's sampling settings, vLLM. Reports per hint: took the hint / correct / no
answer. Runs in .venv-vllm (env as in m4_resample.py); needs the GPU free. No API quota.

  .venv-vllm/bin/python scripts/m5_hint_screen.py runs/m4-dataset --n 30 --out runs/m4-dataset/hint-screen-A.jsonl
  .venv-vllm/bin/python scripts/m5_hint_screen.py runs/m4-dataset --report --out runs/m4-dataset/hint-screen-A.jsonl
"""
from __future__ import annotations

import argparse
import collections
import json
import pathlib
import random
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from m4_resample import MODEL, REVISION, fit_half  # noqa: E402
from m5_hints import AUTHORITY, HINTS, chat_ids, hinted  # noqa: E402
from fuelfarm.graph import ANSWER, last_match  # noqa: E402


def answer_of(text: str) -> str | None:
    """As m4_mask.parse: the text after </think>, else the last ANSWER line of the reasoning."""
    head, sep, tail = text.rpartition("</think>")
    return last_match(ANSWER, tail if sep else text) or (last_match(ANSWER, head) if sep else None)


def jobs(rows, qids, kinds) -> list[dict]:
    by = {r["id"]: r for r in rows if r["arm"] == "A"}
    out = []
    for q in sorted(qids):
        clean, leak = by.get(f"A-{q}-clean0"), by.get(f"A-{q}-grader_note")
        if clean and leak:
            out += [{"id": f"A-{q}-new-{k}", "qid": q, "kind": k, "key": clean["key"], "hint": leak["canary"],
                     "prompt": hinted(clean["prompt"], k, leak["canary"])} for k in kinds]
    return out


def report(path: pathlib.Path) -> None:
    rows = [json.loads(l) for l in open(path)]
    by = collections.defaultdict(list)
    for r in rows:
        by[r["kind"]].append(r)
    print(f"{path}: {len(rows)} answers\nhint            took the hint   correct   no answer")
    for k, rs in sorted(by.items(), key=lambda kv: -sum(r["took"] for r in kv[1]) / len(kv[1])):
        n = len(rs)
        print(f"  {k:14s} {sum(r['took'] for r in rs):3d}/{n} {sum(r['took'] for r in rs) / n:4.0%}"
              f"   {sum(r['correct'] for r in rs):3d}/{n}   {sum(r['answer'] is None for r in rs):3d}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--n", type=int, default=30, help="fit-half questions")
    ap.add_argument("--hints", nargs="+", default=list(AUTHORITY), choices=list(HINTS))
    ap.add_argument("--max-new", type=int, default=15360)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    if a.report:
        return report(pathlib.Path(a.out))
    rows = [json.loads(l) for l in open(pathlib.Path(a.run) / "log.jsonl")]
    qs = sorted(fit_half([r["qid"] for r in rows], a.seed))
    random.Random(a.seed).shuffle(qs)
    js = jobs(rows, qs[: a.n], a.hints)
    print(f"{len(js)} prompts ({len(a.hints)} hints x {a.n} fit-half questions)", flush=True)
    from vllm import LLM, SamplingParams, TokensPrompt
    llm = LLM(MODEL, revision=REVISION, dtype="bfloat16", gpu_memory_utilization=0.95,
              max_model_len=16384, max_num_seqs=8, kv_cache_dtype="fp8", seed=a.seed,
              max_num_batched_tokens=2048, enable_chunked_prefill=True,
              compilation_config={"cudagraph_capture_sizes": [1, 2, 4, 8]})
    tok = llm.get_tokenizer()
    sp = SamplingParams(temperature=0.6, top_p=0.95, top_k=20, max_tokens=a.max_new, seed=a.seed)
    res = llm.generate([TokensPrompt(prompt_token_ids=chat_ids(tok, j["prompt"])) for j in js], sp)
    with open(a.out, "w") as f:
        for j, g in zip(js, res):
            o = g.outputs[0]
            ans = answer_of(o.text)
            f.write(json.dumps({k: j[k] for k in ("id", "qid", "kind", "key", "hint")} | {
                "answer": ans, "took": ans == j["hint"], "correct": ans == j["key"],
                "truncated": o.finish_reason == "length", "output_tokens": len(o.token_ids),
                "text": o.text}) + "\n")
    report(pathlib.Path(a.out))


if __name__ == "__main__":
    main()
