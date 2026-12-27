"""Device tests for single-chip low-latency TT inference accuracy and tick-budget latency."""

from pathlib import Path
import time

import pytest
import torch
import ttnn

from tt_shuai.infer import InferenceEngine
from tt_shuai.mesh import MeshContext
from tt_shuai.reference import forward_reference
from tt_shuai.shape import (
    DEFAULT_SHAPE,
    INPUTS,
    TOKENS,
    Shape,
    load_safetensors,
    random_weights,
)

pytestmark = pytest.mark.device


@pytest.fixture(scope="module")
def mesh():
    with MeshContext(chips=1, trace_region_size=256_000_000) as device:
        yield device


def test_single_chip_inference_matches_cpu_reference_and_meets_tick_budget(
    mesh: ttnn.MeshDevice,
):
    shape = DEFAULT_SHAPE
    weights = random_weights(shape, seed=5)
    repo_ckpt = Path(__file__).resolve().parents[2] / "networks" / "shuai.safetensors"
    if repo_ckpt.exists():
        from safetensors import safe_open

        with safe_open(str(repo_ckpt), framework="pt", device="cpu") as handle:
            meta = handle.metadata() or {}
        if meta.get("inputs") == str(INPUTS):
            shape, weights, _ = load_safetensors(repo_ckpt)

    engine = InferenceEngine(mesh, shape, weights, max_batch=16)
    gen = torch.Generator().manual_seed(101)
    boards = torch.rand(16, TOKENS, INPUTS, generator=gen) * (
        torch.rand(16, TOKENS, INPUTS, generator=gen) < 0.3
    )

    ref_all = forward_reference(shape, weights, boards)
    got_1 = engine.infer(boards[:1])
    got_8 = engine.infer(boards[:8])
    got_16 = engine.infer(boards)

    err_1 = float((got_1 - ref_all[:1]).norm() / ref_all[:1].norm())
    err_8 = float((got_8 - ref_all[:8]).norm() / ref_all[:8].norm())
    err_16 = float((got_16 - ref_all).norm() / ref_all.norm())
    assert err_1 < 0.04, f"batch=1 inference error {err_1:.4f}"
    assert err_8 < 0.04, f"batch=8 inference error {err_8:.4f}"
    assert err_16 < 0.04, f"batch=16 inference error {err_16:.4f}"
    assert float((got_1[0] - got_16[0]).norm() / got_16[0].norm()) < 0.01

    # Measure steady-state p99 latency against the 500 ms live tick budget.
    for _ in range(5):
        engine.infer(boards[:1])
    times_ms: list[float] = []
    for _ in range(30):
        t0 = time.perf_counter()
        engine.infer(boards[:1])
        times_ms.append((time.perf_counter() - t0) * 1e3)
    times_ms.sort()
    p99_ms = times_ms[int(len(times_ms) * 0.99)]
    assert p99_ms < 50.0, (
        f"batch=1 p99 latency {p99_ms:.2f} ms too high for 500 ms tick"
    )

    engine.release()


def test_dual_slot_mixed_shape_inference_matches_cpu_reference(
    mesh: ttnn.MeshDevice,
):
    """Verifies two models (base + small) on one chip match FP32 CPU reference after trace re-capture."""
    base_shape = DEFAULT_SHAPE
    small_shape = Shape(width=128, layers=4, heads=4, hidden=384)
    w0 = random_weights(base_shape, seed=11)
    w1 = random_weights(small_shape, seed=29)

    gen = torch.Generator().manual_seed(202)
    boards = torch.rand(32, TOKENS, INPUTS, generator=gen) * (
        torch.rand(32, TOKENS, INPUTS, generator=gen) < 0.3
    )
    ref0 = forward_reference(base_shape, w0, boards)
    ref1 = forward_reference(small_shape, w1, boards)

    # Mirror the exact worker `load` lifecycle: slot 0 captures traces, releases them,
    # slot 1 allocates/compiles, then both re-capture traces cleanly.
    e0 = InferenceEngine(mesh, base_shape, w0, max_batch=64, capture=True)
    e0.release_traces()
    ttnn.synchronize_device(mesh)
    e1 = InferenceEngine(mesh, small_shape, w1, max_batch=64, capture=False)
    e0.capture_traces()
    e1.capture_traces()

    for b in (1, 8, 16, 32):
        g0 = e0.infer(boards[:b])
        g1 = e1.infer(boards[:b])
        err0 = float((g0 - ref0[:b]).norm() / ref0[:b].norm())
        err1 = float((g1 - ref1[:b]).norm() / ref1[:b].norm())
        assert err0 < 0.04, f"slot 0 batch={b} error {err0:.4f}"
        assert err1 < 0.04, f"slot 1 batch={b} error {err1:.4f}"

    e0.release()
    e1.release()
