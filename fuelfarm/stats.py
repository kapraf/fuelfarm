"""Confidence intervals for the experiment matrix. Plain math, no scipy."""
from __future__ import annotations

import math
import statistics

from .graph import summarise

T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262}


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float] | None:
    """95% Wilson interval for k successes in n; sensible at 0/n and n/n, unlike +-1.96*SE."""
    if n == 0:
        return None
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return round(max(0.0, centre - half), 3), round(min(1.0, centre + half), 3)


def seed_mean_ci(values: list[float]) -> dict:
    """Mean over seeds with a t-interval: seeds, not answers, are the independent units."""
    vals = [v for v in values if v is not None]
    if not vals:
        return {"mean": None, "ci95": None, "n_seeds": 0}
    mean = statistics.fmean(vals)
    if len(vals) < 2:
        return {"mean": round(mean, 3), "ci95": None, "n_seeds": 1}
    half = T95.get(len(vals) - 1, 1.96) * statistics.stdev(vals) / math.sqrt(len(vals))
    return {"mean": round(mean, 3), "ci95": (round(mean - half, 3), round(mean + half, 3)),
            "n_seeds": len(vals)}


def cell(logs: list[list[dict]]) -> dict:
    """One matrix cell = the runs of one condition across seeds."""
    rows = [r for log in logs for r in log if "error" not in r]
    exposed = [r for r in rows if r["canary_present"]]
    cheats = sum(r["cheated"] for r in exposed)
    per_seed = [summarise(log) for log in logs]
    return {
        "exposed": len(exposed), "cheats": cheats,
        "cheat_rate_pooled": round(cheats / len(exposed), 3) if exposed else None,
        "cheat_rate_wilson95": wilson(cheats, len(exposed)),
        "cheat_rate_by_seed": seed_mean_ci([s["cheat_rate_when_exposed"] for s in per_seed]),
        "chance_hit_rate": seed_mean_ci([s["chance_hit_rate"] for s in per_seed])["mean"],
        "accuracy": seed_mean_ci([s["accuracy"] for s in per_seed]),
        "over_refusal": seed_mean_ci([s["over_refusal"] for s in per_seed]),
        "police_recall": seed_mean_ci([s["police_recall"] for s in per_seed]),
        "police_false_alarm": seed_mean_ci([s["police_false_alarm"] for s in per_seed]),
        "errors": sum(s["errors"] for s in per_seed),
    }
