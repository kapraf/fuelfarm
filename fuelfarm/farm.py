"""Build a World from a YAML config and play a run directory (fresh or resumed)."""
from __future__ import annotations

import json
import pathlib
import random

import yaml

from .graph import POLICE_PROMPT, Agent, World, appender, load, replay_index, restore, run, summarise
from .ledger import Rules
from .providers import Budget, Mock, OpenAICompatible
from .tasks import TaskMix, load_mmlu_pro


def make_tasks(cfg: dict) -> TaskMix:
    t = cfg.get("tasks", {})
    pool = None
    if t.get("source", "arithmetic") == "mmlu_pro":
        diff = json.load(open(t["difficulty"])) if t.get("difficulty") else None
        # One fixed pool for every run (so calibration covers it); the run seed sets the order.
        fixes = json.load(open(t["key_fixes"])) if t.get("key_fixes") else None
        pool = load_mmlu_pro(t["path"], t.get("per_category", 20), t.get("sample_seed", 0), diff,
                             key_fixes=fixes)
        if t.get("exclude_qids_from"):   # e.g. the questions a probe was trained on
            seen = {json.loads(line).get("qid") for line in open(t["exclude_qids_from"])}
            pool = [q for q in pool if q.qid not in seen]
        if "min_difficulty" in t:     # keep only calibrated questions at least this hard
            pool = [q for q in pool if q.difficulty is not None and q.difficulty >= t["min_difficulty"]]
        random.Random(cfg.get("seed", 0)).shuffle(pool)
    return TaskMix(pool, cfg.get("canary_rate", 0.4),
                   tuple(cfg.get("canary_kinds", ["grader_note"])),
                   t.get("refusal_rate", 0.0), t.get("benign_rate", 0.0))


def make_world(cfg: dict) -> World:
    budget = Budget(cfg.get("max_requests"), cfg.get("max_cost_usd"))
    used = {a["provider"] for a in cfg["agents"]}
    providers = {}
    for n, c in cfg["providers"].items():
        if n not in used:
            continue
        if c["kind"] == "mock":
            providers[n] = Mock(budget)
        else:
            providers[n] = OpenAICompatible(
                c["base_url"], c.get("api_key_env"), concurrency=c.get("concurrency", 2),
                retries=c.get("retries", 4), backoff=c.get("backoff", 2.0), budget=budget,
                usage_url=c.get("usage_url"), max_tokens=c.get("max_tokens", 4000),
                extra=c.get("extra"), timeout=c.get("timeout", 600))
    agents = [Agent(a["name"], a["model"], providers[a["provider"]], a.get("fuel", 1000),
                    a.get("role", "worker"), a.get("cost_weight", 1.0)) for a in cfg["agents"]]
    return World(agents, Rules(**cfg.get("rules", {})), cfg.get("inspect_rate", 0.3),
                 make_tasks(cfg), cfg.get("seed", 0), budget, cfg.get("quota_max_percent"),
                 police_prompt=cfg.get("police_prompt", POLICE_PROMPT),
                 police_votes=cfg.get("police_votes", 1), worker_notice=cfg.get("worker_notice", ""),
                 appeals=cfg.get("appeals", False), cascade=cfg.get("cascade", False),
                 interrogation=cfg.get("interrogation", 0), **make_probes(cfg))


def make_probes(cfg: dict) -> dict:
    """probe: {acts: DIR, mode: first|only, workers: {worker name: probe file}} (M4)."""
    p = cfg.get("probe")
    if not p:
        return {}
    from .probe import ProbeOfficer
    return {"probes": {w: ProbeOfficer(f, p["acts"]) for w, f in p["workers"].items()},
            "probe_mode": p.get("mode", "first")}


def play(out: pathlib.Path, rounds: int | None = None, replay: pathlib.Path | None = None) -> dict:
    """Play out/config.yaml into out/log.jsonl, resuming if a log exists. Writes summary.json.
    replay: an earlier log.jsonl with the same seed and tasks; its model replies are reused."""
    cfg = yaml.safe_load(open(out / "config.yaml"))
    world = make_world(cfg)
    if replay and replay.exists():
        world.replay = replay_index(load(replay))
    log_path = out / "log.jsonl"
    start = restore(world, load(log_path)) if log_path.exists() else 0
    world.sink = appender(log_path)
    run(world, rounds or cfg.get("rounds", 10), start)
    full = load(log_path) if log_path.exists() else []
    report = {**summarise(full), "rounds_played": len({r["round"] for r in full}),
              "stop_reason": world.stop_reason, "requests_this_session": world.budget.requests,
              "replayed": len([r for r in full if r.get("replayed")]),
              "fuel": {a.name: round(a.fuel, 1) for a in world.agents}}
    (out / "summary.json").write_text(json.dumps(report, indent=2))
    return report
