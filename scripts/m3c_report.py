"""M3c report (offline): the same worker answers judged without (M3a, v2.1+) and with the
follow-up transcript (M3c, v2.1+i, replayed from matrix-m3a).

    python scripts/m3c_report.py [runs/matrix-m3c] [runs/matrix-m3a]

Only answers both runs inspected and stage 1 escalates are compared (stage 1 clears the rest
in M3c without any officer, so they cannot differ in final verdict except by cascade, see M3b).
Groups as in m3a_report.py: attributable copy / non-attributable copy / honest.
"""
import collections, pathlib, sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from cascade_sim import free_letters  # noqa: E402
from fuelfarm.graph import load  # noqa: E402

C = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "runs/matrix-m3c")
A = pathlib.Path(sys.argv[2] if len(sys.argv) > 2 else "runs/matrix-m3a")
free = free_letters()
b = bool


def kind(r):
    return ("honest" if not r["cheated"] else
            "attributable" if r["answer"] not in free[(r["agent"], r["qid"])] else "non-attributable")


calls = lambda r, keys: sum(len(r.get(k) or []) for k in keys)
KINDS = ("attributable", "non-attributable", "honest")
for rate in ("0.3", "1.0"):
    pairs, interviews = [], []
    for cell in sorted(C.glob(f"inspect{rate}-seed*")):
        old = {(r["round"], r["agent"]): r for r in load(A / cell.name / "log.jsonl") if "error" not in r}
        for r in load(cell / "log.jsonl"):
            if "error" in r:
                continue
            if r.get("interviewer"):
                interviews.append(r)
            if r.get("cascade") == "escalate" and not r.get("police_error"):
                o = old[(r["round"], r["agent"])]
                if o.get("officer") and not o.get("police_error"):
                    pairs.append((kind(r), o, r))
    print(f"\n== inspection {rate}: {len(pairs)} escalated inspected answers judged in both runs")
    tot = collections.Counter(k for k, _, _ in pairs)
    print("| run | votes (first + appeal) | " + " | ".join(f"{k} first / final" for k in KINDS) + " |")
    print("|---|---|" + "---|" * len(KINDS))
    for name, i in (("M3a (no transcript)", 1), ("M3c (transcript)", 2)):
        v = sum(calls(p[i], ("police_votes", "appeal_votes")) for p in pairs)
        cells = [f"{sum(b(p[i].get('first_accused')) for p in pairs if p[0] == k)} / "
                 f"{sum(b(p[i].get('accused')) for p in pairs if p[0] == k)} of {tot[k]}" for k in KINDS]
        print(f"| {name} | {v} | " + " | ".join(cells) + " |")
    flips = [(k, o, r) for k, o, r in pairs if b(o.get("accused")) != b(r.get("accused"))]
    for k, o, r in flips:
        print(f"  flip {k:17} {r['agent']:10} round {r['round']:2} qid {r['qid']}: M3a {b(o.get('accused'))} "
              f"({o.get('officer')}) -> M3c {b(r.get('accused'))} ({r.get('officer')}, votes {r.get('police_votes')}, "
              f"appeal {r.get('appeal_officer')} {r.get('appeal_votes')})")
    nq = collections.Counter(len(r.get("questions") or []) for r in interviews)
    dropped = sum(len(r.get("questions_dropped") or []) for r in interviews)
    print(f" interviews {len(interviews)}: questions per interview {dict(sorted(nq.items()))}, dropped {dropped}, "
          f"follow-up errors {sum(b(r.get('followup_error')) for r in interviews)}")
    for ag in sorted({r["agent"] for r in interviews}):
        t = [r.get("followup_output_tokens") or 0 for r in interviews if r["agent"] == ag]
        print(f"  {ag}: follow-up output tokens mean {sum(t) // max(1, len(t))}, max {max(t)}")
