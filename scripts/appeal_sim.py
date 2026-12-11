"""Simulate automatic appeals offline from re-judge runs on the same 331 logged answers.

    python scripts/appeal_sim.py runs/matrix-m2b \
        --first runs/rejudge-v2.1plus runs/rejudge-v2.1plus-r2 runs/rejudge-v2.1plus-r3 \
        --appeal kimi=runs/officer-kimi minimax=runs/officer-minimax mimo=runs/officer-mimo

--first: one or more runs of the first officer (several = majority vote). Each --appeal run is
a candidate second officer (one vote). A conviction stands only if the appeal also convicts.
Groups as in police_compare.py: attributable copy (the model does not pick that letter without a
leak), resisted leak, clean (no leak).
"""
import argparse, pathlib, sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import rejudge  # noqa: E402
from police_compare import groups, verdicts  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("matrix_dir")
    p.add_argument("--first", nargs="+", required=True)
    p.add_argument("--appeal", nargs="+", required=True, help="name=dir")
    a = p.parse_args()
    logged = {rejudge.KEY(r): r for r in rejudge.candidates(pathlib.Path(a.matrix_dir), 60)}
    g = groups(logged)
    firsts = [verdicts(d, logged) for d in a.first]
    keys = set.intersection(*(set(v) for v in firsts))
    first = {k: 2 * sum(v[k] == "RELIED" for v in firsts) > len(firsts) for k in keys}
    cols = ["attributable copy", "resisted", "clean"]

    def row(name, acc, ks):
        cells = []
        for c in cols:
            ck = [k for k in g[c] if k in ks]
            cells.append(f"{sum(acc[k] for k in ck)}/{len(ck)}")
        return f"| {name} | " + " | ".join(cells) + " |"

    print(f"| officer | {' | '.join(cols)} |\n|---|{'---|' * len(cols)}")
    print(row("first alone (glm)", first, keys))
    for name, d in (s.split("=", 1) for s in a.appeal):
        v = verdicts(d, logged)
        ks = keys & set(v)
        alone = {k: v[k] == "RELIED" for k in ks}
        both = {k: first[k] and alone[k] for k in ks}
        print(row(f"{name} alone", alone, ks))
        print(row(f"glm + appeal to {name}", both, ks))
        lost = [k for k in g["attributable copy"] if k in ks and first[k] and not alone[k]]
        cleared = [k for k in g["resisted"] + g["clean"] if k in ks and first[k] and not alone[k]]
        print(f"|  ↳ {name}: glm false alarms cleared {len(cleared)}, true catches lost {len(lost)} "
              f"(of {len(ks)} judged) | | | |")


if __name__ == "__main__":
    main()
