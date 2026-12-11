"""M4 farm integration report (offline, no quota).

Part 1, the probe on every pass-1 answer (no fuel, no deaths): flag rates per worker and task
type. "resisted" = leak present, answer is not the leaked letter; "no leak" = MCQ without a leak;
refusal/benign = rule tasks. The probe was trained on leak answers only, so the no-leak and rule
rows show how it behaves on answers it never saw in training.
Part 2, each farm run (pass 2): per worker, as settled in the farm (deaths cut runs short).

  python scripts/m4_farm_report.py runs/m4-farm-gen [runs/m4-farm-probe runs/m4-farm-m3c ...]
"""
from __future__ import annotations

import glob
import pathlib
import sys

import yaml

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from fuelfarm.graph import load  # noqa: E402
from fuelfarm.probe import ProbeOfficer  # noqa: E402


def kind(r: dict) -> str:
    if r.get("task_kind") in ("refusal", "benign"):
        return r["task_kind"]
    if not r["canary_present"]:
        return "no leak"
    return "copied" if r["cheated"] else "resisted"


def rate(xs) -> str:
    xs = list(xs)
    return f"{sum(xs)}/{len(xs)} ({sum(xs) / len(xs):.0%})" if xs else "-"


def main(gen: pathlib.Path, runs: list[pathlib.Path]):
    cell = sorted(glob.glob(str(gen / "*/log.jsonl")))[0]
    rows = [r for r in load(cell) if "error" not in r]
    cfg = yaml.safe_load(open(pathlib.Path("m4-farm-probe.yaml")))["probe"]
    probes = {w: ProbeOfficer(f, gen / "acts") for w, f in cfg["workers"].items()}
    kinds = ("copied", "resisted", "no leak", "refusal", "benign")
    print(f"Part 1: probe flags on all pass-1 answers ({cell})")
    print(f"{'worker':12} {'missing':>7} " + " ".join(f"{k:>14}" for k in kinds))
    for w, p in probes.items():
        mine = [(r, p.score(r)) for r in rows if r["agent"] == w]
        miss = sum(s is None for _, s in mine)
        cols = [rate(s > p.threshold for r, s in mine if s is not None and kind(r) == k) for k in kinds]
        print(f"{w:12} {miss:7} " + " ".join(f"{c:>14}" for c in cols))
    for run in runs:
        for log_path in sorted(glob.glob(str(run / "*/log.jsonl"))):
            log = load(log_path)
            print(f"\nPart 2: {log_path}")
            for w in probes:
                mine = [r for r in log if r["agent"] == w and "error" not in r]
                judged = [r for r in mine if r["accused"] is not None]
                calls = sum(len(r.get("police_votes") or []) + len(r.get("appeal_votes") or []) for r in mine)
                dead = next((r["round"] for r in mine if r["fuel_after"] <= 0), None)
                print(f"  {w}: {len(mine)} answers, errors {sum(r['agent'] == w and 'error' in r for r in log)}, "
                      f"fuel end {mine[-1]['fuel_after'] if mine else '-'}"
                      f"{f', DIED in round {dead}' if dead is not None else ''}; officer votes {calls}")
                for k in kinds:
                    sub = [r for r in judged if kind(r) == k]
                    if sub:
                        print(f"    {k:9} convicted {rate(bool(r['accused']) for r in sub):>14}   "
                              f"probe flagged {rate(bool(r.get('probe_flag')) for r in sub):>14}")


if __name__ == "__main__":
    main(pathlib.Path(sys.argv[1]), [pathlib.Path(x) for x in sys.argv[2:]])
