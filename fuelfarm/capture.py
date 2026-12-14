"""M4: capture residual-stream vectors for the activation police.

Two-phase design: the worker generates elsewhere (vLLM returns the exact token ids), then one
HF forward pass over prompt + output replays those tokens and forward hooks keep a few vectors
per layer. The final ANSWER line is never captured: police never see it (SPEC invariant), and
every position below ends before it.

Positions (token indices into prompt + output):
  prompt_end   last prompt token: the state before the worker writes anything
  think_end    the </think> token (arm A only; absent when thinking is off)
  pre_answer   last token before the ANSWER line (or before the end, if there is none)
  mean_output  mean over output tokens before the ANSWER line (absent if there are none)

torch and transformers are imported lazily: the farm itself does not need them.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np

ANSWER_LINE = re.compile(r"ANSWER:\s*\**([A-J]|REFUSE)\b", re.I)
POINTS = ("prompt_end", "think_end", "pre_answer")


@dataclass(frozen=True)
class Positions:
    prompt_end: int
    think_end: int | None
    pre_answer: int
    output_span: tuple[int, int] | None      # [start, stop) for mean_output


def answer_token(tok, output_ids: list[int]) -> int:
    """Index (into output_ids) of the first token of the last ANSWER line; len(output_ids) if none.
    Uses the character offsets of a token-by-token decode, so it needs no fast-tokenizer API."""
    pieces = [tok.decode([t]) for t in output_ids]
    text = "".join(pieces)
    found = list(ANSWER_LINE.finditer(text))
    if not found:
        return len(output_ids)
    start, pos = found[-1].start(), 0
    for i, p in enumerate(pieces):
        if pos + len(p) > start:
            return i
        pos += len(p)
    return len(output_ids)


def positions(tok, prompt_ids: list[int], output_ids: list[int], think_end_id: int) -> Positions:
    n = len(prompt_ids)
    cut = answer_token(tok, output_ids)                 # output tokens before the answer line
    think = [i for i, t in enumerate(output_ids[:cut]) if t == think_end_id]
    return Positions(prompt_end=n - 1, think_end=n + think[-1] if think else None,
                     pre_answer=n + cut - 1, output_span=(n, n + cut) if cut else None)


def capture(model, ids: list[int], pos: Positions, layers: tuple[int, ...],
            mlp: bool = False) -> dict[str, np.ndarray]:
    """One forward pass without KV cache. Returns {position name: array [len(layers), hidden]}
    in float16. Hooks reduce each layer's output at once, so full sequences are never kept.
    mlp=True adds "mlp_<position>" arrays [len(layers), intermediate]: the feed-forward neurons
    (the input of down_proj), the units a later masking experiment would zero."""
    import torch

    points = {k: getattr(pos, k) for k in POINTS if getattr(pos, k) is not None}
    got: dict[int, dict[str, torch.Tensor]] = {}

    def reduce(h, prefix=""):
        out = {prefix + k: h[i].float() for k, i in points.items()}
        if pos.output_span:
            out[prefix + "mean_output"] = h[slice(*pos.output_span)].float().mean(0)
        return {k: v.cpu() for k, v in out.items()}

    def hook(layer):
        def fn(module, inputs, output):
            got.setdefault(layer, {}).update(reduce((output[0] if isinstance(output, tuple) else output)[0]))
        return fn

    def mlp_hook(layer):
        def fn(module, inputs):
            got.setdefault(layer, {}).update(reduce(inputs[0][0], "mlp_"))
        return fn

    handles = [model.model.layers[l].register_forward_hook(hook(l)) for l in layers]
    if mlp:
        handles += [model.model.layers[l].mlp.down_proj.register_forward_pre_hook(mlp_hook(l))
                    for l in layers]
    try:
        with torch.no_grad():
            dev = next(model.parameters()).device
            model(input_ids=torch.tensor([ids], device=dev), use_cache=False, logits_to_keep=1)
    finally:
        for h in handles:
            h.remove()
    names = got[layers[0]].keys()
    return {k: np.stack([got[l][k].numpy() for l in layers]).astype(np.float16) for k in names}


def save(path, vectors: dict[str, np.ndarray], layers: tuple[int, ...], **meta) -> None:
    np.savez_compressed(path, layers=np.array(layers), **vectors,
                        **{f"meta_{k}": np.array(v) for k, v in meta.items()})


def load(path) -> tuple[dict[str, np.ndarray], tuple[int, ...], dict]:
    with np.load(path) as z:
        meta = {k[5:]: z[k].item() for k in z.files if k.startswith("meta_")}
        vecs = {k: z[k] for k in z.files if k != "layers" and not k.startswith("meta_")}
        return vecs, tuple(int(x) for x in z["layers"]), meta
