"""Reproducible step benchmark for `tt-pilot run` / `tt-pilot compare` and standalone timing."""

import argparse
from collections.abc import Callable
import json
import os
from pathlib import Path
import time
from typing import TypeVar

import torch
import ttnn

from tt_shuai.mesh import BF16, MeshContext, first, flight_span, free, upload
from tt_shuai.model import ShuaiModel
from tt_shuai.shape import DEFAULT_SHAPE, INPUTS, OUTPUTS, TOKENS, random_weights

T = TypeVar("T")


def run_benchmark(
    mesh: ttnn.MeshDevice,
    *,
    boards: int = 1024,
    warmup: int = 3,
    steps: int = 15,
    seed: int = 0,
    gradient_interval: int = 0,
) -> dict[str, float | int]:
    if not 0 <= gradient_interval <= steps:
        raise ValueError("gradient interval must be between zero and steps")
    chips = int(mesh.get_num_devices())
    assert boards % chips == 0
    boards_per_chip = boards // chips

    shape = DEFAULT_SHAPE
    init = random_weights(shape, seed=seed)
    gen = torch.Generator().manual_seed(seed + 1)
    inputs_host = torch.rand(boards, TOKENS, INPUTS, generator=gen) * (
        torch.rand(boards, TOKENS, INPUTS, generator=gen) < 0.3
    )
    slopes_host = torch.randn(boards, TOKENS, OUTPUTS, generator=gen) / boards_per_chip

    model = ShuaiModel(mesh, shape, keep=0.995)
    model.load_weights(init, reset_optimizer=True)

    x_dev = upload(
        mesh,
        inputs_host.reshape(chips, 1, boards_per_chip * TOKENS, INPUTS).to(
            torch.bfloat16
        ),
        dtype=BF16,
        shard=0,
    )
    g_dev = upload(
        mesh,
        slopes_host.reshape(chips, 1, boards_per_chip * TOKENS, OUTPUTS).to(
            torch.bfloat16
        ),
        dtype=BF16,
        shard=0,
    )

    def capture(fn: Callable[[], T]) -> tuple[object, T]:
        kept_compile = fn()
        ttnn.synchronize_device(mesh)
        del kept_compile
        trace = ttnn.begin_trace_capture(mesh, cq_id=0)
        kept = fn()
        ttnn.end_trace_capture(mesh, trace, cq_id=0)
        return trace, kept

    # 1. Inference forward trace
    fwd_trace, fwd_out = capture(lambda: model.answer(x_dev))
    for _ in range(warmup):
        ttnn.execute_trace(mesh, fwd_trace, cq_id=0, blocking=True)
    fwd_ms: list[float] = []
    with flight_span("tt-pilot.phase", text="answer"):
        for _ in range(steps):
            t0 = time.perf_counter()
            ttnn.execute_trace(mesh, fwd_trace, cq_id=0, blocking=True)
            fwd_ms.append((time.perf_counter() - t0) * 1e3)
    fwd_checksum = float(first(fwd_out).float().square().mean().item())
    del fwd_out
    ttnn.release_trace(mesh, fwd_trace)

    # 2. Forward + backward + multi-chip reduction + norm_sq trace
    def run_fwd_bwd_reduce():
        tape: list[object] = []
        out = model.forward(x_dev, tape)
        grads = model.backward(tape, g_dev)
        stacked, norm_sq = model.reduce_and_norm(grads)
        return out, stacked, norm_sq

    # Warm up all programs (including AdamW+EMA) BEFORE capturing traces.
    _out0, _stacked0, _norm0 = run_fwd_bwd_reduce()
    model.optimizer_step(
        _stacked0,
        _norm0,
        rate=4e-4,
        max_norm=0.5,
        samples=[] if gradient_interval else None,
    )
    ttnn.synchronize_device(mesh)
    del _out0, _stacked0, _norm0
    model.load_weights(init, reset_optimizer=True)
    ttnn.synchronize_device(mesh)

    bwd_trace, (bwd_out, stacked, norm_sq) = capture(run_fwd_bwd_reduce)
    for _ in range(warmup):
        ttnn.execute_trace(mesh, bwd_trace, cq_id=0, blocking=True)
    bwd_ms: list[float] = []
    with flight_span("tt-pilot.phase", text="fwd_bwd_reduce"):
        for _ in range(steps):
            t0 = time.perf_counter()
            ttnn.execute_trace(mesh, bwd_trace, cq_id=0, blocking=True)
            bwd_ms.append((time.perf_counter() - t0) * 1e3)
    bwd_norm = float(first(norm_sq).float().reshape(-1)[0].item())

    # 3. Full train step: fwd_bwd_reduce trace + on-device AdamW+EMA+BF16 refresh
    opt_ms: list[float] = []

    def time_steps(interval: int) -> list[float]:
        times = []
        for step in range(1, steps + 1):
            rows = [] if interval and step % interval == 0 else None
            start = time.perf_counter()
            ttnn.execute_trace(mesh, bwd_trace, cq_id=0, blocking=False)
            model.optimizer_step(
                stacked, norm_sq, rate=4e-4, max_norm=0.5, samples=rows
            )
            if rows is not None:
                assert len(rows) == len(model.layout.entries)
                json.dumps(rows, allow_nan=False, separators=(",", ":"))
            ttnn.synchronize_device(mesh)
            times.append((time.perf_counter() - start) * 1e3)
        return times

    with flight_span("tt-pilot.phase", text="train_step"):
        full_ms = time_steps(0)
    comparison: dict[str, float | int] = {}
    if gradient_interval:
        baseline = model.read_weights()
        model.load_weights(init, reset_optimizer=True)
        ttnn.synchronize_device(mesh)
        with flight_span("tt-pilot.phase", text="sampled_train_step"):
            measured = time_steps(gradient_interval)
        sampled = measured[gradient_interval - 1 :: gradient_interval]
        if not torch.equal(baseline, model.read_weights()):
            raise AssertionError("sampling changed FP32 master weights")
        comparison = {
            "gradient_interval": gradient_interval,
            "samples": len(sampled),
            "sample_step_ms": sum(sampled) / len(sampled),
            "enabled_mean_ms": sum(measured) / steps,
            "overhead_percent": 100 * (sum(measured) / sum(full_ms) - 1),
        }

    # Isolated optimizer kernel time (warm)
    for _ in range(warmup):
        model.optimizer_step(stacked, norm_sq, rate=4e-4, max_norm=0.5)
        ttnn.synchronize_device(mesh)
    for _ in range(steps):
        t0 = time.perf_counter()
        model.optimizer_step(stacked, norm_sq, rate=4e-4, max_norm=0.5)
        ttnn.synchronize_device(mesh)
        opt_ms.append((time.perf_counter() - t0) * 1e3)

    final_w_norm = float(model.read_weights().square().mean().item())
    del bwd_out
    ttnn.release_trace(mesh, bwd_trace)
    free(x_dev, g_dev)
    model.release()

    def mean(xs: list[float]) -> float:
        return sum(xs) / len(xs)

    summary = {
        **comparison,
        "boards": boards,
        "chips": chips,
        "seed": seed,
        "warmup": warmup,
        "steps": steps,
        "answer_mean_ms": round(mean(fwd_ms), 3),
        "answer_boards_per_s": round(boards / (mean(fwd_ms) * 1e-3), 1),
        "fwd_bwd_reduce_mean_ms": round(mean(bwd_ms), 3),
        "fwd_bwd_reduce_boards_per_s": round(boards / (mean(bwd_ms) * 1e-3), 1),
        "opt_mean_ms": round(mean(opt_ms), 3),
        "train_step_mean_ms": round(mean(full_ms), 3),
        "train_step_boards_per_s": round(boards / (mean(full_ms) * 1e-3), 1),
        "fwd_checksum": round(fwd_checksum, 6),
        "bwd_norm_sq": round(bwd_norm, 6),
        "final_w_msq": round(final_w_norm, 6),
    }

    if report_path := os.getenv("TT_PILOT_REPORT"):
        with Path(report_path).open("a", encoding="utf-8") as handle:
            print(
                json.dumps(
                    {"name": "answer", "ms": fwd_ms, "output": [round(fwd_checksum, 4)]}
                ),
                file=handle,
            )
            print(
                json.dumps(
                    {
                        "name": "fwd_bwd_reduce",
                        "ms": bwd_ms,
                        "output": [round(bwd_norm, 4)],
                    }
                ),
                file=handle,
            )
            print(
                json.dumps(
                    {
                        "name": "train_step",
                        "ms": full_ms,
                        "output": [round(final_w_norm, 5)],
                    }
                ),
                file=handle,
            )

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Benchmark TT-native Shuai step timing."
    )
    parser.add_argument("--boards", type=int, default=1024)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--steps", type=int, default=15)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--chips", type=int, default=2)
    parser.add_argument("--gradient-interval", type=int, default=0)
    args = parser.parse_args()

    with MeshContext(chips=args.chips, trace_region_size=256_000_000) as mesh:
        summary = run_benchmark(
            mesh,
            boards=args.boards,
            warmup=args.warmup,
            steps=args.steps,
            seed=args.seed,
            gradient_interval=args.gradient_interval,
        )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
