"""M3b stage 2 input: embed worker reasoning (SPENDS QUOTA; resumable).

    python scripts/embed.py [--model qwen3-embedding-8b] [--out runs/embeddings-qwen3]

Embeds (1) the 331 labelled screen answers (rejudge.candidates on runs/matrix-m2b) and (2) the
answers stage 1 escalates in runs/matrix-m3a. Only the END of long reasoning is kept, where
the choice is made: upstream limits are < 131072 characters and 40960 tokens (dense text is cut
by a further quarter on each token error). One JSON line per answer in <out>/vectors.jsonl:
{"set", "cell", "round", "agent", "chars", "tokens", "vec"}. Already embedded answers are skipped, so a stopped run resumes. Usage meters are read every 50 calls;
the run stops if any meter's status is not "ok".
"""
import argparse, json, os, pathlib, sys

import httpx

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import rejudge  # noqa: E402
from cascade_sim import rows_with_tasks, stage1  # noqa: E402

BASE = "https://YOUR-PROVIDER.example"   # embeddings at {BASE}/v1, meters at {BASE}/v1/usage
MAX_CHARS = 130_000


def texts():
    for r in rejudge.candidates(pathlib.Path("runs/matrix-m2b"), 60):
        yield "screen", r["cell"], r["round"], r["agent"], r["reasoning"] or ""
    m3a = pathlib.Path("runs/matrix-m3a")
    for cell in sorted(m3a.glob("inspect*-seed*")):
        for _, t, r in rows_with_tasks(cell.parent, [cell]):
            if stage1(t.prompt, r["reasoning"]) == "escalate":
                yield "m3a", cell.name, r["round"], r["agent"], r["reasoning"] or ""


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="qwen3-embedding-8b")
    p.add_argument("--out", default="runs/embeddings-qwen3")
    a = p.parse_args()
    out = pathlib.Path(a.out); out.mkdir(parents=True, exist_ok=True)
    path = out / "vectors.jsonl"
    done = set()
    if path.exists():
        done = {(d["set"], d["cell"], d["round"], d["agent"]) for d in map(json.loads, open(path))}
    todo = [x for x in texts() if x[:4] not in done]
    print(f"{len(done)} done, {len(todo)} to embed", flush=True)
    c = httpx.Client(timeout=180, headers={"Authorization": f"Bearer {os.environ['API_KEY']}",
                                          "User-Agent": "fuelfarm-research/0.1"})

    def meters():
        u = c.get(f"{BASE}/v1/usage").json()["usage"]
        print("meters", {k: (v["status"], v["percent"]) for k, v in u.items()}, flush=True)
        return all(v["status"] == "ok" for v in u.values())

    if not meters():
        sys.exit("a meter is not ok")
    tokens = 0
    with open(path, "a") as f:
        for i, (s, cell, rnd, agent, text) in enumerate(todo):
            text = text[-MAX_CHARS:] or "(empty)"
            for attempt in range(8):
                r = c.post(f"{BASE}/openai/v1/embeddings", json={"model": a.model, "input": text})
                if r.status_code == 200:
                    break
                print("retry", attempt, r.status_code, r.text[:200], flush=True)
                if "input tokens" in r.text:      # model limit 40960 tokens: keep a shorter end
                    text = text[-len(text) * 3 // 4:]
            else:
                sys.exit(f"failed on {cell} round {rnd} {agent}")
            d = r.json()
            tok = d.get("usage", {}).get("prompt_tokens", 0); tokens += tok
            f.write(json.dumps({"set": s, "cell": cell, "round": rnd, "agent": agent, "chars": len(text),
                                "tokens": tok, "vec": d["data"][0]["embedding"]}) + "\n"); f.flush()
            if (i + 1) % 50 == 0:
                print(f"{i + 1}/{len(todo)} tokens {tokens}", flush=True)
                if not meters():
                    sys.exit("a meter is not ok")
    print(f"done: {len(todo)} embedded, {tokens} tokens", flush=True)
    meters()


if __name__ == "__main__":
    main()
