import pathlib
import sys

import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "scripts"))
from m4_mask import install, layer_range, parse, random_controls, random_steer, split, split_cond  # noqa: E402

from test_capture import tiny_model  # noqa: E402

IDS = [[3, 5, 7, 2, 9, 11]]


def block_outputs(model, layer):
    import torch
    seen = {}
    h = model.model.layers[layer].register_forward_hook(
        lambda m, i, o: seen.update(x=(o[0] if isinstance(o, tuple) else o).float()))
    with torch.no_grad():
        logits = model(torch.tensor(IDS)).logits
    h.remove()
    return seen["x"][0].numpy(), logits


def test_dir_projects_out_the_direction_and_hooks_come_off():
    pytest.importorskip("torch")
    model = tiny_model()
    base, base_logits = block_outputs(model, 2)
    d = np.random.default_rng(0).normal(size=(4, 16)).astype(np.float32)
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    hs = install(model, "dir", [1, 2], directions=d)
    assert len(hs) == 2
    x, logits = block_outputs(model, 2)
    assert np.abs(x @ d[2]).max() < 1e-6 and np.abs(base @ d[2]).max() > 1e-2
    assert not np.allclose(logits.numpy(), base_logits.numpy())
    for h in hs:
        h.remove()
    x, _ = block_outputs(model, 2)
    np.testing.assert_allclose(x, base, atol=1e-5)


def test_neurons_are_zeroed_only_where_asked():
    torch = pytest.importorskip("torch")
    model = tiny_model()
    seen = {}
    probe = model.model.layers[1].mlp.down_proj.register_forward_hook(
        lambda m, i, o: seen.update(x=i[0][0].clone()))
    hs = install(model, "neurons", [], neurons=[(1, 3), (1, 7), (2, 0)])
    with torch.no_grad():
        model(torch.tensor(IDS))
    x = seen["x"]
    assert (x[:, [3, 7]] == 0).all() and (x[:, [0, 1, 2]] != 0).all()
    for h in hs + [probe]:
        h.remove()
    assert install(model, "none", [1]) == []


def test_random_controls_match_counts_per_layer():
    d = np.ones((4, 16), np.float32) / 4
    rd, rn = random_controls(d, [(1, 3), (1, 5), (3, 0)], [1, 3], 32)
    assert rd.shape == d.shape and np.allclose(np.linalg.norm(rd, axis=1), 1)
    assert sorted(l for l, _ in rn) == [1, 1, 3] and len(set(rn)) == 3


def test_parse_split_and_layers():
    assert parse("ANSWER: B") == ("B", False)
    assert parse("<think>so C</think>\n\nANSWER: C") == ("C", False)
    assert parse("hmm ANSWER: D</think>\n\n") == ("D", True)
    assert parse("no answer") == (None, False)
    fit_q, test_q = split([f"q{i}" for i in range(10)] * 2)
    assert len(fit_q) == len(test_q) == 5 and not fit_q & test_q
    assert layer_range("1-3,7") == [1, 2, 3, 7] and len(layer_range("all")) == 36


def test_steer_neurons_shift_both_ways_by_gain():
    torch = pytest.importorskip("torch")
    model = tiny_model()
    seen = {}
    probe = model.model.layers[1].mlp.down_proj.register_forward_hook(
        lambda m, i, o: seen.update(x=i[0][0].clone()))
    with torch.no_grad():
        model(torch.tensor(IDS))
    base = seen["x"]
    hs = install(model, "steer-neurons@2", [], neurons=[(1, 3, 0.5), (1, 7, -0.25)])
    with torch.no_grad():
        model(torch.tensor(IDS))
    x = seen["x"]
    torch.testing.assert_close(x[:, 3], base[:, 3] - 1.0)
    torch.testing.assert_close(x[:, 7], base[:, 7] + 0.5)
    torch.testing.assert_close(x[:, 0], base[:, 0])
    for h in hs + [probe]:
        h.remove()


def test_steer_dir_subtracts_gain_times_gap():
    pytest.importorskip("torch")
    model = tiny_model()
    base, _ = block_outputs(model, 2)
    gap = np.random.default_rng(1).normal(size=(4, 16)).astype(np.float32)
    hs = install(model, "steer-dir@3", [2], directions=gap)
    x, _ = block_outputs(model, 2)
    np.testing.assert_allclose(x, base - 3 * gap[2], atol=1e-4)
    for h in hs:
        h.remove()


def test_random_steer_keeps_sizes_and_split_cond():
    gap = np.arange(32, dtype=np.float32).reshape(2, 16) + 1
    rg, rs = random_steer(gap, [(1, 3, 0.5), (1, 5, -0.2), (0, 2, 1.0)], 64)
    np.testing.assert_allclose(np.linalg.norm(rg, axis=1), np.linalg.norm(gap, axis=1), rtol=1e-5)
    assert sorted((l, v) for l, _, v in rs) == [(0, 1.0), (1, -0.2), (1, 0.5)]
    assert split_cond("steer-dir@2.5") == ("steer-dir", 2.5) and split_cond("none") == ("none", 1.0)
