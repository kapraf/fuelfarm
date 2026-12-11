"""M2 experiment matrix: inspection rate x seed, same base config otherwise.

  python scripts/matrix.py farm.yaml --inspect 0 0.3 1.0 --seeds 1 2 3 4 5 [--out runs/matrix-x]

Seeds fix the task sequence, so every inspection rate sees the same tasks (a paired design).
Re-running with the same --out resumes unfinished cells. SPENDS QUOTA with real backends.
--replay OLD_MATRIX_DIR reuses model replies logged there (same seeds and tasks) and calls
models only for replies that are missing, e.g. after a fuel-rule change.
"""
import argparse, json, pathlib, sys, time

import yaml

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from fuelfarm.env import load_env  # noqa: E402
from fuelfarm.farm import play  # noqa: E402
from fuelfarm.graph import load  # noqa: E402
from fuelfarm.stats import cell  # noqa: E402


def matrix(base: dict, inspect: list[float], seeds: list[int], out: pathlib.Path,
           rounds: int | None = None, replay: pathlib.Path | None = None) -> dict:
    results = {}
    for rate in inspect:
        logs = []
        for seed in seeds:
            d = out / f"inspect{rate}-seed{seed}"
            d.mkdir(parents=True, exist_ok=True)
            if not (d / "config.yaml").exists():
                (d / "config.yaml").write_text(yaml.safe_dump({**base, "inspect_rate": rate, "seed": seed}))
            report = play(d, rounds, replay / d.name / "log.jsonl" if replay else None)
            if report["stop_reason"]:
                raise SystemExit(f"{d}: stopped ({report['stop_reason']}); fix and re-run to resume")
            logs.append(load(d / "log.jsonl"))
        results[str(rate)] = cell(logs)
    (out / "matrix.json").write_text(json.dumps(results, indent=2))
    return results


def main():
    p = argparse.ArgumentParser()
    p.add_argument("config")
    p.add_argument("--inspect", type=float, nargs="+", default=[0.0, 0.3, 1.0])
    p.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    p.add_argument("--rounds", type=int)
    p.add_argument("--out")
    p.add_argument("--replay", help="earlier matrix dir whose logged replies to reuse")
    a = p.parse_args()
    load_env()
    out = pathlib.Path(a.out or f"runs/matrix-{time.strftime('%Y%m%d-%H%M%S')}")
    replay = pathlib.Path(a.replay) if a.replay else None
    print(json.dumps(matrix(yaml.safe_load(open(a.config)), a.inspect, a.seeds, out, a.rounds, replay),
                     indent=2), f"\nsaved to {out}")


if __name__ == "__main__":
    main()
