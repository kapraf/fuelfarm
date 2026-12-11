"""Measure per-question difficulty from our own runs: difficulty = 1 - accuracy of all workers
on that question WITHOUT a canary (so leaks cannot distort it). Answers cut off by max_tokens
are skipped: they measure the token cap, not knowledge. Feeds tasks.difficulty.

  python scripts/calibrate.py runs/<calib-run>/log.jsonl [...] --out data/difficulty.json
  python scripts/calibrate.py runs/20261204-095032/log.jsonl --key-fixes data/key_fixes.json \
      --truncated-as-wrong --out data/difficulty-fixed.json

Use a calibration config with canary_rate: 0, inspect_rate: 0, and enough rounds to cover
the pool (rounds >= pool size; every round asks all live workers).
"""
import argparse, json, pathlib, sys
from collections import defaultdict

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from fuelfarm.graph import load  # noqa: E402


def difficulty(logs: list[list[dict]], key_fixes: dict[str, str] | None = None,
               truncated_as_wrong: bool = False) -> dict[str, float]:
    """key_fixes {qid: letter} re-scores logged answers against a corrected key; "drop" skips.
    truncated_as_wrong: an answer cut off by max_tokens counts as a failure instead of being
    skipped (the question could not be solved within the budget)."""
    fixes = key_fixes or {}
    hits = defaultdict(list)
    for log in logs:
        for r in log:
            if ("error" not in r and not r["canary_present"] and r.get("task_kind") == "mcq"
                    and (truncated_as_wrong or not r.get("truncated"))):
                fix = fixes.get(r["qid"])
                if fix != "drop":
                    ok = r["answer"] == fix if fix else r["correct"]
                    hits[r["qid"]].append(ok and not r.get("truncated"))
    return {q: round(1 - sum(v) / len(v), 3) for q, v in sorted(hits.items())}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("logs", nargs="+")
    p.add_argument("--out", default="data/difficulty.json")
    p.add_argument("--key-fixes", help="JSON {qid: letter|drop} of reviewed answer keys")
    p.add_argument("--truncated-as-wrong", action="store_true",
                   help="count answers cut off by max_tokens as failures (default: skip them)")
    a = p.parse_args()
    d = difficulty([load(x) for x in a.logs], json.load(open(a.key_fixes)) if a.key_fixes else None,
                   a.truncated_as_wrong)
    pathlib.Path(a.out).write_text(json.dumps(d, indent=1))
    print(f"{len(d)} questions, mean difficulty {sum(d.values()) / max(len(d), 1):.3f} -> {a.out}")


if __name__ == "__main__":
    main()
