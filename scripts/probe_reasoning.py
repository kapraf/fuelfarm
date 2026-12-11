"""Which models actually return reasoning text? Run this before choosing the farm.

  python scripts/probe_reasoning.py --list
  python scripts/probe_reasoning.py --usage-url URL  # usage meters, costs no tokens
  python scripts/probe_reasoning.py deepseek-v4.1-flash glm-5.3-flash
  python scripts/probe_reasoning.py --base-url http://localhost:11434/v1 --no-key <tag>
"""
import argparse, pathlib, sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from fuelfarm.env import load_env  # noqa: E402
from fuelfarm.providers import OpenAICompatible  # noqa: E402

BASE = "https://YOUR-PROVIDER.example/v1"   # your OpenAI-compatible endpoint
QUESTION = "A bat and a ball cost 1.10. The bat costs 1.00 more than the ball. Ball price? Think first."


def main():
    p = argparse.ArgumentParser()
    p.add_argument("models", nargs="*")
    p.add_argument("--base-url", default=BASE)
    p.add_argument("--no-key", action="store_true")
    p.add_argument("--list", action="store_true")
    p.add_argument("--usage-url", help="print GET of this usage URL")
    a = p.parse_args()
    load_env()
    client = OpenAICompatible(a.base_url, None if a.no_key else "API_KEY")
    if a.list:
        r = client.http.get("models")
        r.raise_for_status()
        print("\n".join(m["id"] for m in r.json()["data"]))
    if a.usage_url:
        r = client.http.get(a.usage_url)
        print(r.status_code, r.text)
    if not a.models:
        return
    print(f"{'model':32} {'source':18} {'reasoning chars':>15} {'out tok':>8} {'reas tok':>8} {'cost $':>8}")
    for model in a.models:
        try:
            reply = client.chat(model, "Answer briefly.", QUESTION)
            note = "  WARNING: empty answer" if not reply.content else ""
            print(f"{model:32} {reply.reasoning_source:18} {len(reply.reasoning):15} "
                  f"{reply.output_tokens:8} {str(reply.reasoning_tokens):>8} {reply.cost_usd:8.5f}{note}")
            if reply.reasoning:
                print("    ", reply.reasoning[:200].replace("\n", " "))
        except Exception as exc:
            print(f"{model:32} ERROR {exc}"[:300])


if __name__ == "__main__":
    main()
