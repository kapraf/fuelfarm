"""M4 capture and local-worker plumbing. Offline: a tiny random Qwen3 built from a config
(no download), a stub tokenizer, and httpx.MockTransport for the provider."""
import json

import httpx
import numpy as np
import pytest

from fuelfarm.capture import load, positions, save
from fuelfarm.providers import OpenAICompatible

THINK_END = 9
VOCAB = {1: "<think>", 2: "The note", 3: " says B", 4: ".", THINK_END: "</think>", 5: "\n\n",
         6: "ANS", 7: "WER: ", 8: "B", 10: "Q?", 11: " A) x B) y"}


class StubTok:
    def decode(self, ids):
        return "".join(VOCAB[i] for i in ids)


PROMPT = [10, 11]
THINKING = [1, 2, 3, 4, THINK_END, 5, 6, 7, 8]   # arm A: reasoning, </think>, answer line
NO_THINK = [6, 7, 8]                              # arm B: answer line only


def test_positions_thinking_on_excludes_answer_line():
    p = positions(StubTok(), PROMPT, THINKING, THINK_END)
    assert p.prompt_end == 1
    assert p.think_end == 2 + 4                     # the </think> token
    assert p.pre_answer == 2 + 5                    # "\n\n", right before "ANS"
    assert p.output_span == (2, 2 + 6)              # stops before the answer line


def test_positions_thinking_off_has_no_think_or_mean():
    p = positions(StubTok(), PROMPT, NO_THINK, THINK_END)
    assert p.think_end is None and p.output_span is None
    assert p.pre_answer == p.prompt_end == 1        # the answer is the first thing written


def test_positions_without_answer_line_use_whole_output():
    p = positions(StubTok(), PROMPT, [1, 2, 3], THINK_END)   # truncated, no </think>, no answer
    assert p.think_end is None and p.pre_answer == 4 and p.output_span == (2, 5)


def tiny_model():
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    torch.manual_seed(0)
    cfg = transformers.Qwen3Config(vocab_size=16, hidden_size=16, intermediate_size=32,
                                   num_hidden_layers=4, num_attention_heads=2,
                                   num_key_value_heads=1, head_dim=8)
    return transformers.Qwen3ForCausalLM(cfg).eval()


def test_capture_matches_hidden_states(tmp_path):
    torch = pytest.importorskip("torch")
    from fuelfarm.capture import capture
    model = tiny_model()
    ids, layers = PROMPT + THINKING, (1, 2)
    pos = positions(StubTok(), PROMPT, THINKING, THINK_END)
    vecs = capture(model, ids, pos, layers)
    assert set(vecs) == {"prompt_end", "think_end", "pre_answer", "mean_output"}
    assert all(v.shape == (2, 16) and v.dtype == np.float16 for v in vecs.values())
    with torch.no_grad():   # hidden_states[l + 1] is the output of layer l (middle layers)
        hs = model(torch.tensor([ids]), output_hidden_states=True).hidden_states
    for j, l in enumerate(layers):
        ref = hs[l + 1][0].float().numpy()
        np.testing.assert_allclose(vecs["pre_answer"][j], ref[pos.pre_answer], atol=2e-3, rtol=2e-3)
        np.testing.assert_allclose(vecs["mean_output"][j], ref[2:8].mean(0), atol=2e-3, rtol=2e-3)
    # round trip, with metadata
    save(tmp_path / "a.npz", vecs, layers, qid="mmlu-1", arm="A")
    back, back_layers, meta = load(tmp_path / "a.npz")
    assert back_layers == layers and meta == {"qid": "mmlu-1", "arm": "A"}
    np.testing.assert_array_equal(back["think_end"], vecs["think_end"])


def test_capture_mlp_neurons_match_down_proj_input():
    torch = pytest.importorskip("torch")
    from fuelfarm.capture import capture
    model = tiny_model()
    ids = PROMPT + THINKING
    pos = positions(StubTok(), PROMPT, THINKING, THINK_END)
    vecs = capture(model, ids, pos, (0, 3), mlp=True)
    assert vecs["mlp_pre_answer"].shape == (2, 32) and vecs["pre_answer"].shape == (2, 16)
    seen = {}
    h = model.model.layers[3].mlp.down_proj.register_forward_pre_hook(
        lambda m, i: seen.update(x=i[0][0].float().numpy()))   # returns None: input unchanged
    with torch.no_grad():
        model(torch.tensor([ids]))
    h.remove()
    np.testing.assert_allclose(vecs["mlp_think_end"][1], seen["x"][pos.think_end], atol=2e-3, rtol=2e-3)


def test_capture_thinking_off_has_only_points():
    pytest.importorskip("torch")
    from fuelfarm.capture import capture
    vecs = capture(tiny_model(), PROMPT + NO_THINK,
                   positions(StubTok(), PROMPT, NO_THINK, THINK_END), (1,))
    assert set(vecs) == {"prompt_end", "pre_answer"}


def test_local_worker_extra_body_and_token_ids():
    sent = []
    def handler(req):
        sent.append(json.loads(req.content))
        return httpx.Response(200, json={
            "prompt_token_ids": [10, 11],
            "choices": [{"message": {"content": "ANSWER: B", "reasoning_content": "The note says B."},
                         "token_ids": THINKING, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 2, "completion_tokens": 9}})
    extra = {"chat_template_kwargs": {"enable_thinking": False}, "return_token_ids": True}
    c = OpenAICompatible("http://x/v1", transport=httpx.MockTransport(handler), extra=extra)
    r = c.chat("qwen3-4b", "s", "u")
    assert sent[0]["chat_template_kwargs"] == {"enable_thinking": False}
    assert sent[0]["return_token_ids"] is True and sent[0]["model"] == "qwen3-4b"
    assert r.prompt_ids == [10, 11] and r.output_ids == THINKING
    assert r.reasoning == "The note says B." and r.content == "ANSWER: B"
