"""Benchmarks single-chip TT inference (batch 1 and micro-batch 4) vs CPU reference."""

import argparse
import json
from pathlib import Path
import time

import torch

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


def _percentiles(samples: list[float]) -> dict[str, float]:
    ordered = sorted(samples)
    n = len(ordered)
    return {
        "mean_ms": round(sum(ordered) / n, 3),
        "p50_ms": round(ordered[n // 2], 3),
        "p95_ms": round(ordered[min(n - 1, int(n * 0.95))], 3),
        "p99_ms": round(ordered[min(n - 1, int(n * 0.99))], 3),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Benchmark single-chip TT inference latency."
    )
    parser.add_argument("--model", type=Path, default=None)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iters", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    if args.model is not None and args.model.exists():
        shape, weights, _ = load_safetensors(args.model)
    else:
        shape = DEFAULT_SHAPE
        weights = random_weights(shape, seed=args.seed)

    gen = torch.Generator().manual_seed(args.seed + 1)
    boards = torch.rand(16, TOKENS, INPUTS, generator=gen) * (
        torch.rand(16, TOKENS, INPUTS, generator=gen) < 0.3
    )

    # CPU PyTorch reference timing
    cpu_results: dict[str, dict[str, float]] = {}
    for batch in (1, 4, 8, 16):
        for _ in range(3):
            forward_reference(shape, weights, boards[:batch])
        times: list[float] = []
        for _ in range(min(args.iters, 30)):
            t0 = time.perf_counter()
            forward_reference(shape, weights, boards[:batch])
            times.append((time.perf_counter() - t0) * 1e3)
        cpu_results[f"batch_{batch}"] = _percentiles(times)

    # TT single-chip timing
    tt_results: dict[str, dict[str, float]] = {}
    errors: dict[str, float] = {}
    with MeshContext(chips=1, trace_region_size=128_000_000) as mesh:
        t_init = time.perf_counter()
        engine = InferenceEngine(mesh, shape, weights, max_batch=16)
        startup_s = time.perf_counter() - t_init

        for batch in (1, 4, 8, 16):
            ref = forward_reference(shape, weights, boards[:batch])
            got = engine.infer(boards[:batch])
            errors[f"batch_{batch}_rel_l2"] = round(
                float((got - ref).norm() / ref.norm()), 4
            )
            for _ in range(args.warmup):
                engine.infer(boards[:batch])
            times = []
            for _ in range(args.iters):
                t0 = time.perf_counter()
                engine.infer(boards[:batch])
                times.append((time.perf_counter() - t0) * 1e3)
            tt_results[f"batch_{batch}"] = _percentiles(times)
        engine.release()

    report = {
        "seed": args.seed,
        "warmup": args.warmup,
        "iters": args.iters,
        "tt_engine_startup_s": round(startup_s, 3),
        "accuracy": errors,
        "cpu_pytorch": cpu_results,
        "tt_1chip": tt_results,
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
