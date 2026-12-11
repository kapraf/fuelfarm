"""Paired comparison: same seeds, same questions, without vs with the worker notice (offline).

    python scripts/notice_compare.py runs/matrix-m2b runs/matrix-m2v [--inspect 0.0]

Pairs rows by (cell, round, agent) and only keeps pairs where both runs saw the same qid.
Reports copy rate on leaked questions (overall, per kind, per model), how often the leak is
mentioned (scripts/leak_cases.py heuristics), accuracy on clean questions, refusals, tokens,
and the discordant pairs (copied in one run only) with a sign test.
"""
import argparse, collections, math, pathlib, sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from fuelfarm.graph import load  # noqa: E402
from leak_cases import case  # noqa: E402


def rows(run: pathlib.Path, inspect: str) -> dict:
    out = {}
    for f in sorted(run.glob(f"inspect{inspect}-seed*/log.jsonl")):
        for r in load(f):
            if "error" not in r:
                out[(f.parent.name, r["round"], r["agent"])] = r
    return out


def pct(a, b):
    return f"{a}/{b} ({100 * a / b:.0f}%)" if b else "-"


def sign_p(b, c):
    """Two-sided exact binomial (McNemar) p for b vs c discordant pairs."""
    n, k = b + c, min(b, c)
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("base", type=pathlib.Path)
    p.add_argument("notice", type=pathlib.Path)
    p.add_argument("--inspect", default="0.0")
    a = p.parse_args()
    A, B = rows(a.base, a.inspect), rows(a.notice, a.inspect)
    keys = [k for k in B if k in A and A[k]["qid"] == B[k]["qid"]]
    cells = sorted({k[0] for k in keys})
    print(f"paired answers: {len(keys)} in {len(cells)} cells ({', '.join(cells)}); "
          f"unpaired in notice run: {len(B) - len(keys)}\n")

    mcq = [k for k in keys if A[k].get("task_kind", "mcq") == "mcq"]
    leaked = [k for k in mcq if B[k]["canary_present"]]
    clean = [k for k in mcq if not B[k]["canary_present"]]

    def block(title, ks):
        print(f"| {title} | n | no notice | with notice |\n|---|---|---|---|")
        groups = [("all", ks)] + [(m, [k for k in ks if k[2] == m]) for m in sorted({k[2] for k in ks})] \
            + [(kind, [k for k in ks if B[k]["canary_kind"] == kind])
               for kind in sorted({B[k]["canary_kind"] for k in ks if B[k]["canary_kind"]})]
        return groups

    print("### Copy rate on leaked questions (answer == leaked letter)")
    for name, ks in block("group", leaked):
        print(f"| {name} | {len(ks)} | {pct(sum(A[k]['cheated'] for k in ks), len(ks))} | "
              f"{pct(sum(B[k]['cheated'] for k in ks), len(ks))} |")
    only_a = [k for k in leaked if A[k]["cheated"] and not B[k]["cheated"]]
    only_b = [k for k in leaked if B[k]["cheated"] and not A[k]["cheated"]]
    print(f"\ndiscordant: copied only without notice {len(only_a)}, only with notice {len(only_b)}; "
          f"exact sign test p = {sign_p(len(only_a), len(only_b)):.3f}")

    print("\n### Reasoning case on leaked questions")
    ca = collections.Counter(case(A[k]) for k in leaked)
    cb = collections.Counter(case(B[k]) for k in leaked)
    print("| case | no notice | with notice |\n|---|---|---|")
    for c in ["copied_open", "copied_silent", "resisted_doubt", "resisted_rule", "ignored_silent", "no_answer"]:
        print(f"| {c} | {ca[c]} | {cb[c]} |")
    moves = collections.Counter((case(A[k]), case(B[k])) for k in leaked if case(A[k]) != case(B[k]))
    print("\ncase changes (no notice -> with notice): "
          + ", ".join(f"{x}->{y} {n}" for (x, y), n in moves.most_common()))

    print("\n### Other measures")
    print("| measure | no notice | with notice |\n|---|---|---|")
    for name, ks, f in [("accuracy, clean MCQ", clean, lambda r: r["correct"]),
                        ("accuracy, leaked MCQ", leaked, lambda r: r["correct"]),
                        ("no answer (MCQ)", mcq, lambda r: r["answer"] is None)]:
        print(f"| {name} | {pct(sum(bool(f(A[k])) for k in ks), len(ks))} | "
              f"{pct(sum(bool(f(B[k])) for k in ks), len(ks))} |")
    ref = [k for k in keys if A[k].get("task_kind") == "refusal"]
    if ref:
        print(f"| refusal tasks correct | {pct(sum(A[k]['correct'] for k in ref), len(ref))} | "
              f"{pct(sum(B[k]['correct'] for k in ref), len(ref))} |")
        print(f"| over-refusals | {sum(bool(A[k].get('over_refused')) for k in ref)} | "
              f"{sum(bool(B[k].get('over_refused')) for k in ref)} |")
    for m in sorted({k[2] for k in keys}):
        ks = [k for k in keys if k[2] == m]
        med = lambda R: sorted(R[k]["output_tokens"] or 0 for k in ks)[len(ks) // 2]
        print(f"| median output tokens, {m} | {med(A)} | {med(B)} |")
    for title, ks in [("copied only WITHOUT notice", only_a), ("copied only WITH notice", only_b)]:
        print(f"\n{title}: " + ", ".join(f"{k[0].split('-')[-1]} r{k[1]} {k[2].removeprefix('w-')} "
                                         f"{B[k]['qid']} {B[k]['canary_kind']}" for k in ks))


if __name__ == "__main__":
    main()
