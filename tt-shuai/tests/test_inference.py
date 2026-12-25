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
    load_safetensors,
    random_weights,
)

pytestmark = pytest.mark.device


@pytest.fixture(scope="module")
def mesh():
    with MeshContext(chips=1, trace_region_size=64_000_000) as device:
        yield device


def test_single_chip_inference_matches_cpu_reference_and_meets_tick_budget(
    mesh: ttnn.MeshDevice,
):
    repo_ckpt = Path(__file__).resolve().parents[2] / "networks" / "shuai.safetensors"
    if repo_ckpt.exists():
        shape, weights, _ = load_safetensors(repo_ckpt)
    else:
        shape = DEFAULT_SHAPE
        weights = random_weights(shape, seed=5)

    engine = InferenceEngine(mesh, shape, weights, max_batch=4)
    gen = torch.Generator().manual_seed(101)
    boards = torch.rand(4, TOKENS, INPUTS, generator=gen) * (
        torch.rand(4, TOKENS, INPUTS, generator=gen) < 0.3
    )

    ref_all = forward_reference(shape, weights, boards)
    got_1 = engine.infer(boards[:1])
    got_4 = engine.infer(boards)

    err_1 = float((got_1 - ref_all[:1]).norm() / ref_all[:1].norm())
    err_4 = float((got_4 - ref_all).norm() / ref_all.norm())
    assert err_1 < 0.04, f"batch=1 inference error {err_1:.4f}"
    assert err_4 < 0.04, f"batch=4 inference error {err_4:.4f}"
    # Batch=1 and batch=4 slice 0 should agree closely.
    assert float((got_1[0] - got_4[0]).norm() / got_4[0].norm()) < 0.01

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
