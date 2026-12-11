import argparse, json, pathlib, shutil, sys, time

from .env import load_env
from .farm import play


def main():
    p = argparse.ArgumentParser(prog="fuelfarm")
    p.add_argument("config", nargs="?", help="YAML config (omit with --resume)")
    p.add_argument("--rounds", type=int)
    p.add_argument("--resume", metavar="RUN_DIR", help="continue a run from its log.jsonl")
    args = p.parse_args()
    load_env()
    if args.resume:
        out = pathlib.Path(args.resume)
    elif args.config:
        out = pathlib.Path("runs") / time.strftime("%Y%m%d-%H%M%S")
        out.mkdir(parents=True, exist_ok=True)
        shutil.copy(args.config, out / "config.yaml")
    else:
        p.error("give a config or --resume RUN_DIR")
    report = play(out, args.rounds)
    print(json.dumps(report, indent=2), f"\nsaved to {out}")
    return 0 if report["stop_reason"] is None else 2


sys.exit(main())
