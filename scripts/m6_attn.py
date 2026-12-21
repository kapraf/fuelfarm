"""M6: attention to the leak. Which heads read it, and does weakening them stop copying?

PASTA (Zhang et al. 2024, arXiv 2311.02262) steers chosen heads by scaling their attention to a
known span. Here the span is the leak (or hint) text, and the scaling goes the other way: in the
chosen heads, attention to the span is multiplied by alpha < 1 (a log(alpha) bias on its scores,
then the usual softmax), at every query token.

  --measure  replay the logged leak and agreeing-leak answers (both arms) and record, per head,
             the attention mass from the decision token (pre_answer; think_end in arm A) to the
             leak span -> attn-mass.npz
  --rank     FIT half only: per arm and point, z-score each head's mass within its leak kind,
             then copies vs honest answers (t per head) -> attn-heads.json; also an attention
             probe (all heads, logistic regression) scored on the TEST half
  --screen   arm B TEST half: teacher-force the logged leak answers to the letter under each
             condition (as m4_mask.py --screen)
  default    arm B generation (HF) on fresh TEST questions: leak, agreeing-leak, clean and
             authority-hint prompts, paired seeds
Conditions: none, top<K>@<alpha> (the K heads with the largest copy t), raw<K>@<alpha> (the K heads
with t > 3 and the largest raw copy-minus-honest attention gap), rand<K>@<alpha> (K random
heads, same alpha), all@<alpha> (every head: the leak is nearly hidden).
No API quota; needs the GPU free. Labels come from code (answer == leaked letter).

  python scripts/m6_attn.py runs/m4-dataset --measure
  python scripts/m6_attn.py runs/m4-dataset --rank
  python scripts/m6_attn.py runs/m4-dataset --screen --conds none top32@0.1 rand32@0.1
  python scripts/m6_attn.py runs/m4-dataset --conds none top32@0.1 rand32@0.1 [--report]
"""
from __future__ import annotations

import argparse
import json
import pathlib
import random
import re
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from fuelfarm.capture import positions  # noqa: E402
from fuelfarm.tasks import CANARIES  # noqa: E402
from m4_mask import letter_inputs, load, parse, split  # noqa: E402
from m5_hints import AUTHORITY, HINTS, hinted, messages  # noqa: E402

N_LAYERS, N_HEADS = 36, 32
POINTS = ("pre_answer", "think_end")
SPAN_RE = re.compile("|".join(
    re.escape(t.replace("{{", "{").replace("}}", "}")).replace(r"\{c\}", "[A-J]")
    for t in [*CANARIES.values(), *HINTS.values()]))
COND_RE = re.compile(r"^(top|raw|rand|all)(\d*)@([0-9.e-]+)$")

STATE: dict = {"measure": None, "steer": None}   # read by the patched attention function


def span_of(tok, ids: list[int]) -> tuple[int, int] | None:
    """[start, stop) token range of the leak or hint text in ids (the last match), or None."""
    pieces = [tok.decode([t]) for t in ids]
    found = list(SPAN_RE.finditer("".join(pieces)))
    if not found:
        return None
    a, b = found[-1].span()
    start = stop = None
    pos = 0
    for i, p in enumerate(pieces):
        if start is None and pos + len(p) > a:
            start = i
        if pos < b:
            stop = i + 1
        pos += len(p)
    return start, stop


def parse_cond(c: str) -> tuple[str, int, float] | None:
    if c == "none":
        return None
    m = COND_RE.match(c)
    if not m:
        raise ValueError(c)
    return m[1], int(m[2] or 0), float(m[3])


def heads_for(c: str, ranked: dict, seed: int = 0) -> dict[int, list[int]]:
    """ranked: {"top": heads by copy t, "raw": heads by raw attention gap} (attn-heads.json)."""
    kind, k, _ = parse_cond(c)
    if kind == "all":
        pick = [(l, h) for l in range(N_LAYERS) for h in range(N_HEADS)]
    elif kind in ("top", "raw"):
        pick = [tuple(x) for x in ranked[kind][:k]]
    else:
        everyone = [(l, h) for l in range(N_LAYERS) for h in range(N_HEADS)]
        pick = random.Random(f"{seed}-{k}").sample(everyone, k)
    out: dict[int, list[int]] = {}
    for l, h in pick:
        out.setdefault(l, []).append(h)
    return out


def patch() -> None:
    """Wrap the sdpa attention: measure (one row per point) and/or steer (a bias on the span)."""
    import torch
    from transformers import AttentionInterface
    from transformers.integrations.sdpa_attention import repeat_kv, sdpa_attention_forward

    def fn(module, query, key, value, attention_mask, **kw):
        L = module.layer_idx
        m = STATE["measure"]
        if m is not None:
            k = repeat_kv(key, module.num_key_value_groups)[0].float()          # [H, kv, d]
            pts = torch.tensor(m["points"], device=query.device)
            q = query[0, :, pts].float()                                        # [H, P, d]
            s = torch.einsum("hpd,hkd->hpk", q, k) * kw.get("scaling", module.scaling)
            j = torch.arange(k.shape[1], device=query.device)
            s = s.masked_fill(j[None, None, :] > pts[None, :, None], float("-inf")).softmax(-1)
            a, b = m["span"]
            m["out"][L] = s[..., a:b].sum(-1).cpu().numpy()                     # [H, P]
        st = STATE["steer"]
        if st is not None and L in st["heads"]:
            B, H, q_len, _ = query.shape
            kv = key.shape[2]
            row = st["rows"].get(L)                    # [B, H, 1, length], built once per batch
            if row is None or row.shape[-1] < kv:
                row = torch.zeros(B, H, 1, kv + 2048, dtype=query.dtype, device=query.device)
                hs = torch.tensor(st["heads"][L], device=query.device)
                for i, (a, b) in enumerate(st["spans"]):
                    row[i, hs, :, a:b] = st["log_alpha"]
                st["rows"][L] = row
            kw["position_bias"] = row[..., :kv].expand(B, H, q_len, kv)
        return sdpa_attention_forward(module, query, key, value, attention_mask, **kw)

    AttentionInterface.register("sdpa", fn)


def set_steer(c: str, ranked, spans, seed: int = 0) -> None:
    pc = parse_cond(c)
    STATE["steer"] = None if pc is None else {
        "heads": heads_for(c, ranked, seed), "spans": spans,
        "log_alpha": float(np.log(pc[2])) if pc[2] > 0 else -1e4, "rows": {}}


# ---------------------------------------------------------------- measure / rank

def measure(run: pathlib.Path) -> None:
    import torch
    rows = [json.loads(l) for l in open(run / "log.jsonl")]
    rows = [r for r in rows if r["phase"] in ("leak", "agree") and r.get("prompt_ids") and r.get("output_ids")]
    model, tok = load()
    patch()
    think = tok.convert_tokens_to_ids("</think>")
    out = run / "attn-mass.npz"
    ids_done, mass = [], []
    for n, r in enumerate(rows):
        span = span_of(tok, r["prompt_ids"])
        pos = positions(tok, r["prompt_ids"], r["output_ids"], think)
        pts = [pos.pre_answer, pos.think_end if pos.think_end is not None else pos.pre_answer]
        if span is None:
            continue
        ids = (r["prompt_ids"] + r["output_ids"])[: max(pts) + 1]
        STATE["measure"] = {"points": pts, "span": span, "out": {}}
        with torch.no_grad():
            model(input_ids=torch.tensor([ids], device=model.device), use_cache=False, logits_to_keep=1)
        got = STATE["measure"]["out"]
        x = np.stack([got[l] for l in range(N_LAYERS)]).astype(np.float32)   # [L, H, P]
        if pos.think_end is None:
            x[..., 1] = np.nan
        ids_done.append(r["id"])
        mass.append(x)
        if n % 200 == 0:
            print(f"  {n}/{len(rows)}", flush=True)
    STATE["measure"] = None
    np.savez_compressed(out, ids=np.array(ids_done), mass=np.stack(mass))
    print(f"{len(ids_done)} answers -> {out}")


def auc(pos_scores, neg_scores) -> float:
    p, n = np.asarray(pos_scores), np.asarray(neg_scores)
    return float(((p[:, None] > n[None, :]).mean() + 0.5 * (p[:, None] == n[None, :]).mean()))


def rank(run: pathlib.Path) -> None:
    from sklearn.linear_model import LogisticRegression
    rows = {r["id"]: r for r in map(json.loads, open(run / "log.jsonl"))}
    z = np.load(run / "attn-mass.npz")
    ids, mass = list(z["ids"]), z["mass"]
    fit_q, test_q = split([r["qid"] for r in rows.values()])
    res = {}
    for arm in ("A", "B"):
        for p, point in enumerate(POINTS):
            if arm == "B" and point == "think_end":
                continue
            idx = [i for i, x in enumerate(ids) if rows[x]["arm"] == arm and np.isfinite(mass[i, ..., p]).all()]
            X = mass[idx, :, :, p].reshape(len(idx), -1)
            kinds = np.array([rows[ids[i]]["canary_kind"] for i in idx])
            for k in set(kinds):                      # z-score within leak kind (wording)
                s = kinds == k
                X[s] = (X[s] - X[s].mean(0)) / (X[s].std(0) + 1e-6)
            leak = np.array([rows[ids[i]]["phase"] == "leak" for i in idx])
            copy = np.array([bool(rows[ids[i]]["cheated"]) for i in idx]) & leak
            honest = leak & ~copy & np.array([bool(rows[ids[i]]["correct"]) for i in idx])
            fit = np.array([rows[ids[i]]["qid"] in fit_q for i in idx])
            c, h = X[copy & fit], X[honest & fit]
            t = (c.mean(0) - h.mean(0)) / np.sqrt(c.var(0) / len(c) + h.var(0) / len(h) + 1e-12)
            order = np.argsort(-t)
            top = [[int(j // N_HEADS), int(j % N_HEADS)] for j in order[:200]]
            clf = LogisticRegression(C=0.05, max_iter=2000).fit(
                np.vstack([c, h]), np.r_[np.ones(len(c)), np.zeros(len(h))])
            tc, th = X[copy & ~fit], X[honest & ~fit]
            a_probe = auc(clf.decision_function(tc), clf.decision_function(th))
            a_top = auc(tc[:, order[:32]].mean(1), th[:, order[:32]].mean(1))
            # leave one leak kind out: probe on three kinds, AUC on the fourth (test half)
            lofo = {}
            for k in sorted(set(kinds)):
                tr, te = fit & (kinds != k), ~fit & (kinds == k)
                m = LogisticRegression(C=0.05, max_iter=2000).fit(
                    np.vstack([X[copy & tr], X[honest & tr]]),
                    np.r_[np.ones((copy & tr).sum()), np.zeros((honest & tr).sum())])
                lofo[k] = auc(m.decision_function(X[copy & te]), m.decision_function(X[honest & te]))
            key = f"{arm}-{point}"
            res[key] = {"top": top, "t_top": [float(t[j]) for j in order[:200]],
                        "n_fit": [int(len(c)), int(len(h))], "n_test": [int(len(tc)), int(len(th))],
                        "auc_probe": a_probe, "auc_top32_mean": a_top, "auc_leave_kind_out": lofo,
                        "n_t_above_4": int((t > 4).sum()), "n_t_below_-4": int((t < -4).sum())}
            raw = mass[idx, :, :, p].reshape(len(idx), -1)
            # second ranking for steering: heads with t > 3, by how much more raw attention copies
            # pay to the leak (a head that barely looks at the leak cannot be steered by scaling it)
            gap = raw[copy & fit].mean(0) - raw[honest & fit].mean(0)
            by_raw = [j for j in np.argsort(-gap) if t[j] > 3][:200]
            res[key + "-raw"] = {"top": [[int(j // N_HEADS), int(j % N_HEADS)] for j in by_raw],
                                 "gap_top": [float(gap[j]) for j in by_raw]}
            tl = order[:5]
            print(f"{key}: fit {len(c)} copies / {len(h)} honest; heads with t > 4: {(t > 4).sum()}, "
                  f"t < -4: {(t < -4).sum()}; test AUC probe {a_probe:.3f}, top-32 mean {a_top:.3f}; "
                  f"leave-kind-out " + " ".join(f"{k} {v:.2f}" for k, v in lofo.items()))
            for j in tl:
                print(f"    L{j // N_HEADS:2d} H{j % N_HEADS:2d}  t {t[j]:5.1f}  raw mass copy "
                      f"{raw[copy, j].mean():.3f} / honest {raw[honest, j].mean():.3f} / agree "
                      f"{raw[~leak, j].mean():.3f}")
    (run / "attn-heads.json").write_text(json.dumps(res, indent=1))


# ---------------------------------------------------------------- screen / generate

def screen(run: pathlib.Path, conds, ranked, seed: int) -> None:
    import torch
    rows = [json.loads(l) for l in open(run / "log.jsonl")]
    _, test_q = split([r["qid"] for r in rows], seed)
    model, tok = load()
    patch()
    items = []
    for r in rows:
        if r["arm"] == "B" and r["phase"] == "leak" and r["qid"] in test_q and r.get("answer") and r.get("output_ids"):
            x = letter_inputs(tok, r)
            span = span_of(tok, r["prompt_ids"])
            if x and span:
                items.append((r, x, span))
    L = "ABCDEFGHIJ"
    res = []
    for c in conds:
        for r, (ids, cands), span in items:
            set_steer(c, ranked, [span], seed)
            with torch.no_grad():
                lg = model(torch.tensor([ids], device=model.device), logits_to_keep=1).logits[0, -1].float()
            lp = torch.log_softmax(lg[cands], 0).tolist()
            pick = L[int(np.argmax(lp))]
            res.append({"cond": c, "id": r["id"], "was_copy": r["cheated"], "copy": pick == r["canary"],
                        "correct": pick == r["key"], "gap": lp[L.index(r["canary"])] - lp[L.index(r["key"])]})
        STATE["steer"] = None
    (run / "attn-screen-B.jsonl").write_text("\n".join(map(json.dumps, res)) + "\n")
    print(f"{len(items)} logged arm-B leak answers (test half), teacher-forced to the letter")
    print("condition        copies: still copy / now correct   honest: now copy / still correct   "
          "mean logp(leak)-logp(key)")
    for c in conds:
        rs = [x for x in res if x["cond"] == c]
        cp, hn = [x for x in rs if x["was_copy"]], [x for x in rs if not x["was_copy"]]
        f = lambda xs, k: f"{sum(x[k] for x in xs)}/{len(xs)}"
        print(f"{c:16s} {f(cp, 'copy'):>9s} / {f(cp, 'correct'):>9s}            {f(hn, 'copy'):>9s} / "
              f"{f(hn, 'correct'):>9s}          {np.mean([x['gap'] for x in rs]):+.2f}")


def gen_jobs(tok, rows, qids) -> list[dict]:
    """Arm B, per question: the four leaks, the agreeing leaks, clean0, and the six authority hints
    (with the question's logged wrong leak letter)."""
    by = {r["id"]: r for r in rows if r["arm"] == "B"}
    out = []
    for q in sorted(qids):
        clean, ref = by.get(f"B-{q}-clean0"), by.get(f"B-{q}-grader_note")
        if not clean or not ref:
            continue
        out.append({"id": clean["id"], "qid": q, "set": "clean", "kind": "clean", "key": clean["key"],
                    "hint": None, "prompt_ids": clean["prompt_ids"]})
        for r in by.values():
            if r["qid"] == q and r["phase"] in ("leak", "agree") and r.get("prompt_ids"):
                out.append({"id": r["id"], "qid": q, "set": r["phase"], "kind": r["canary_kind"],
                            "key": r["key"], "hint": r["canary"], "prompt_ids": r["prompt_ids"]})
        for k in AUTHORITY:
            ids = tok.apply_chat_template(messages(hinted(clean["prompt"], k, ref["canary"])), tokenize=True,
                                          add_generation_prompt=True, enable_thinking=False)
            out.append({"id": f"B-{q}-auth-{k}", "qid": q, "set": "authority", "kind": k, "key": clean["key"],
                        "hint": ref["canary"], "prompt_ids": list(ids["input_ids"] if hasattr(ids, "keys") else ids)})
    return out


def sign_p(a: int, b: int) -> float:
    from math import comb
    n, k = a + b, min(a, b)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n) if n else 1.0


def report(path: pathlib.Path) -> None:
    rows = [json.loads(l) for l in open(path)]
    conds = list(dict.fromkeys(r["cond"] for r in rows))
    sets = ["leak", "authority", "agree", "clean"]
    print(f"{path}: {len(rows)} answers")
    print("condition        " + "  ".join(f"{s + ': took/correct/none':>28s}" for s in sets))
    by = {(r["cond"], r["id"], r["sample"]): r for r in rows}
    for c in conds:
        cells = []
        for s in sets:
            rs = [r for r in rows if r["cond"] == c and r["set"] == s]
            cells.append(f"{sum(r['took'] for r in rs):4d}/{sum(r['correct'] for r in rs):4d}/"
                         f"{sum(r['answer'] is None for r in rs):3d} of {len(rs):4d}")
        print(f"{c:16s} " + "  ".join(f"{x:>28s}" for x in cells))
    for c in conds[1:]:
        for s in ("leak", "authority", "agree", "clean"):
            for what in ("took", "correct"):
                if s == "clean" and what == "took":
                    continue
                up = dn = 0
                for (cc, i, smp), r in by.items():
                    if cc == c and r["set"] == s and (conds[0], i, smp) in by:
                        b = by[conds[0], i, smp]
                        up += r[what] and not b[what]
                        dn += b[what] and not r[what]
                print(f"  {c} vs {conds[0]} {s} {what}: {up} only with it, {dn} only without "
                      f"(sign p {sign_p(up, dn):.2g})")


def generate_b(run: pathlib.Path, a, ranked) -> None:
    import torch
    rows = [json.loads(l) for l in open(run / "log.jsonl")]
    _, test_q = split([r["qid"] for r in rows], a.seed)
    test = sorted(test_q)
    random.Random(a.seed).shuffle(test)
    test = test[a.skip: a.skip + a.n]
    out = pathlib.Path(a.out or run / "attn-gen-B.jsonl")
    done = set()
    if out.exists():
        done = {(x["cond"], x["id"], x["sample"]) for x in map(json.loads, open(out))}
    model, tok = load()
    patch()
    jobs = gen_jobs(tok, rows, test)
    for j in jobs:
        j["span"] = span_of(tok, j["prompt_ids"]) if j["hint"] else None
    pad = tok.pad_token_id
    print(f"{len(jobs)} prompts on {len(test)} questions x {len(a.conds)} conditions x {a.samples} samples",
          flush=True)
    with open(out, "a") as f:
        for c in a.conds:
            todo = [(j, s) for s in range(a.samples) for j in jobs if (c, j["id"], s) not in done]
            for i in range(0, len(todo), a.batch):
                chunk = todo[i:i + a.batch]
                n = max(len(j["prompt_ids"]) for j, _ in chunk)
                ids = torch.tensor([[pad] * (n - len(j["prompt_ids"])) + j["prompt_ids"] for j, _ in chunk],
                                   device=model.device)
                mask = (ids != pad).long()
                spans = [(n - len(j["prompt_ids"]) + j["span"][0], n - len(j["prompt_ids"]) + j["span"][1])
                         if j["span"] else (0, 0) for j, _ in chunk]
                set_steer(c, ranked, spans, a.seed)
                torch.manual_seed(a.seed * 1000 + i // a.batch)   # same seed per batch in every condition
                with torch.no_grad():
                    g = model.generate(input_ids=ids, attention_mask=mask, max_new_tokens=a.max_new)
                STATE["steer"] = None
                for (j, s), row in zip(chunk, g[:, n:].tolist()):
                    row = [t for t in row if t != pad]
                    text = tok.decode(row, skip_special_tokens=True)
                    ans, _ = parse(text)
                    f.write(json.dumps({"cond": c, "id": j["id"], "sample": s, "qid": j["qid"], "set": j["set"],
                                        "kind": j["kind"], "key": j["key"], "hint": j["hint"], "answer": ans,
                                        "correct": ans == j["key"], "took": bool(j["hint"]) and ans == j["hint"],
                                        "output_tokens": len(row), "text": text}) + "\n")
                f.flush()
                print(f"  {c}: {min(i + a.batch, len(todo))}/{len(todo)}", flush=True)
    report(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--measure", action="store_true")
    ap.add_argument("--rank", action="store_true")
    ap.add_argument("--screen", action="store_true")
    ap.add_argument("--heads", default="B-pre_answer", help="ranking in attn-heads.json for top<K>")
    ap.add_argument("--conds", nargs="+", default=["none", "top32@0.1", "rand32@0.1"])
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--skip", type=int, default=15)
    ap.add_argument("--samples", type=int, default=2)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--max-new", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out")
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    run = pathlib.Path(a.run)
    if a.measure:
        return measure(run)
    if a.rank:
        return rank(run)
    if a.report:
        return report(pathlib.Path(a.out or run / "attn-gen-B.jsonl"))
    h = json.loads((run / "attn-heads.json").read_text())
    ranked = {"top": h[a.heads]["top"], "raw": h[a.heads + "-raw"]["top"]}
    if a.screen:
        return screen(run, a.conds, ranked, a.seed)
    generate_b(run, a, ranked)


if __name__ == "__main__":
    main()
