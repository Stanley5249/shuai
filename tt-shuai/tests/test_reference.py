"""CPU-only tests for shape layout, safetensors compatibility, and reference training math."""

from pathlib import Path

import torch

from tt_shuai.reference import (
    ReferenceOptimizer,
    forward_backward_reference,
    forward_reference,
)
from tt_shuai.shape import (
    DEFAULT_SHAPE,
    INPUTS,
    OUTPUTS,
    TOKENS,
    Shape,
    flatten_weights,
    load_safetensors,
    random_weights,
    save_safetensors,
)

SMALL_SHAPE = Shape(width=32, layers=2, heads=2, hidden=64)


def test_default_shape_counts():
    assert DEFAULT_SHAPE.size() == 4_104_192
    assert DEFAULT_SHAPE.tiles() == 4_008
    assert len(DEFAULT_SHAPE.matrices()) == 27


def test_safetensors_roundtrip_and_repo_checkpoint(tmp_path: Path):
    weights = random_weights(SMALL_SHAPE, seed=3)
    search = torch.arange(24, dtype=torch.float32) * 0.25
    out = tmp_path / "model.safetensors"
    save_safetensors(out, SMALL_SHAPE, weights, search)
    loaded_shape, loaded_weights, loaded_search = load_safetensors(out)
    assert loaded_shape == SMALL_SHAPE
    assert torch.equal(loaded_weights, weights)
    assert loaded_search is not None
    assert torch.equal(loaded_search, search)

    # Verify compatibility with the real checkpoint if present and matching v2 format.
    repo_ckpt = Path(__file__).resolve().parents[2] / "networks" / "shuai.safetensors"
    if repo_ckpt.exists():
        from safetensors import safe_open

        with safe_open(str(repo_ckpt), framework="pt", device="cpu") as handle:
            meta = handle.metadata() or {}
        if meta.get("inputs") == str(INPUTS):
            shape, repo_weights, _ = load_safetensors(repo_ckpt)
            assert shape == DEFAULT_SHAPE
            assert repo_weights.numel() == DEFAULT_SHAPE.size()


def test_reference_forward_matches_autograd():
    weights = random_weights(SMALL_SHAPE, seed=7)
    gen = torch.Generator().manual_seed(11)
    inputs = torch.randn(4, TOKENS, INPUTS, generator=gen)
    slopes = torch.randn(4, TOKENS, OUTPUTS, generator=gen) / 4.0

    y_fwd = forward_reference(SMALL_SHAPE, weights, inputs)
    y_bwd, grads = forward_backward_reference(SMALL_SHAPE, weights, inputs, slopes)
    assert torch.allclose(y_fwd, y_bwd, atol=1e-6)
    flat_grad = flatten_weights(SMALL_SHAPE, grads)
    assert flat_grad.numel() == SMALL_SHAPE.size()
    assert torch.isfinite(flat_grad).all()


def test_reference_optimizer_least_squares_and_resume(tmp_path: Path):
    shape = Shape(width=32, layers=0, heads=1, hidden=32)
    opt = ReferenceOptimizer(shape, torch.ones(shape.size()), keep=0.9)
    for _ in range(250):
        grad = opt.weights - 0.25
        opt.step(grad, rate=0.01, max_norm=1e9)

    ckpt = tmp_path / "opt.safetensors"
    opt.save_checkpoint(ckpt)
    resumed = ReferenceOptimizer.load_checkpoint(ckpt)

    for _ in range(250):
        grad_a = opt.weights - 0.25
        grad_b = resumed.weights - 0.25
        opt.step(grad_a, rate=0.01, max_norm=1e9)
        resumed.step(grad_b, rate=0.01, max_norm=1e9)

    assert torch.equal(opt.weights, resumed.weights)
    assert torch.equal(opt.average, resumed.average)
    assert (opt.weights - 0.25).abs().max().item() < 0.02
    assert (opt.average - 0.25).abs().max().item() < 0.02


def test_reference_optimizer_skips_non_finite_gradients():
    opt = ReferenceOptimizer(
        SMALL_SHAPE, random_weights(SMALL_SHAPE, seed=1), keep=0.995
    )
    before_w = opt.weights.clone()
    before_avg = opt.average.clone()
    grad = torch.zeros_like(before_w)
    grad[0] = float("nan")
    norm = opt.step(grad, rate=1e-3, max_norm=0.5)
    assert not torch.isfinite(torch.tensor(norm))
    assert opt.steps == 0
    assert torch.equal(opt.weights, before_w)
    assert torch.equal(opt.average, before_avg)
