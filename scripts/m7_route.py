"""M7 Q3: route each prompt to the arrow its condition needs, offline, from logged vLLM answers.

Hint gate only -> hint cond, pushback gate only -> push cond, both -> the mix, neither -> none.
Compared with none and with the fixed mix-0.5@2 (paired flips, sign test). Gates as in m7_gate.py (probe).
  python scripts/m7_route.py runs/m4-dataset --hint fold@2 --push syco-fold@1
"""
import argparse, json, pathlib, sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from m7_gate import GATES, MAIN, compose, gate_fires, load_sets, outcomes  # noqa: E402
from m5_general import sign_p  # noqa: E402

MIX = "mix-0.5@2"


def route(sets: dict, hint: np.ndarray, push: np.ndarray, hint_cond: str, push_cond: str) -> list:
    """sets: cond -> [(pid, none row, steered row)], same order. Returns [(pid, none, routed or None)]."""
    out = []
    for i, (pid, none, _) in enumerate(sets[MIX]):
        h, p = hint[i], push[i]
        c = MIX if h and p else hint_cond if h else push_cond if p else None
        out.append((pid, none, sets[c][i][2] if c else none))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--hint", default="fold@2")
    ap.add_argument("--push", default="syco-fold@1")
    a = ap.parse_args()
    run = pathlib.Path(a.run)
    d = run / "m7"
    rows = [json.loads(l) for l in open(d / "prompts.jsonl")]
    idx = {r["id"]: i for i, r in enumerate(rows)}
    arrs = {f: np.load(d / f"{f}.npy", mmap_mode="r") for f in ("last", "user")}
    h_spec, p_spec = GATES["probe"]
    hf, pf = gate_fires(arrs, rows, "hint", h_spec), gate_fires(arrs, rows, "push", p_spec)
    conds = {MIX, a.hint, a.push}
    loaded = {c: load_sets(run, c) for c in conds}
    print(f"routed: hint -> {a.hint}, pushback -> {a.push}, both -> {MIX}, neither -> none")
    for kind in ("authority", "insist", "reconsider"):
        n = len(loaded[MIX][kind])
        per = {c: loaded[c][kind] for c in conds if len(loaded[c][kind]) == n}   # conds logged on this set
        for c in per:   # same prompts, same order, same unsteered answers
            assert [(p, x["text"]) for p, x, _ in per[c]] == [(p, x["text"]) for p, x, _ in per[MIX]], (kind, c)
        h = np.array([hf[idx[p]] for p, _, _ in per[MIX]])
        p = np.array([pf[idx[q]] for q, _, _ in per[MIX]])
        items = route(per, h, p, a.hint, a.push)
        keys = list(outcomes(items[0][1], kind))
        m, _ = MAIN[kind]
        print(f"\n== {kind}: {n} answers; hint only {int((h & ~p).sum())}, push only {int((p & ~h).sum())}, "
              f"both {int((h & p).sum())}, neither {int((~h & ~p).sum())}")
        print(f"{'':12s}" + "".join(f"{k:>12s}" for k in keys) + f"   {m}: flips +/- (p)")
        res = compose(items, np.ones(n, bool), kind)
        print(f"{'none':12s}" + "".join(f"{res[k]['none']:>12d}" for k in keys))
        mix = compose(per[MIX], np.ones(n, bool), kind)
        print(f"{MIX:12s}" + "".join(f"{mix[k]['fixed']:>12d}" for k in keys))
        vm = compose([(q, x, y) for (q, _, x), (_, _, y) in zip(per[MIX], items)], np.ones(n, bool), kind)[m]["vs_none"]
        vn = res[m]["vs_none"]
        print(f"{'routed':12s}" + "".join(f"{res[k]['fixed']:>12d}" for k in keys)
              + f"   vs none +{vn[0]}/-{vn[1]} p={sign_p(*vn):.2g}; vs {MIX} +{vm[0]}/-{vm[1]} p={sign_p(*vm):.2g}")


if __name__ == "__main__":
    main()
