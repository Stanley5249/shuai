# Where did the training and arena time go?

The early N300d training report and the v2 arena measurements used different networks. Compare timings within each workload. These are reported timings. The archive includes the arena notes in `neon2-handoff.md`, but lacks the original TT traces for the early run.

## Training and host work

The 4.055M model used 512 self-play games and 1,024 boards per batch. Moving AdamW, reduction and EMA to both chips removed 32.44 MB of weight and gradient transfers per update. The host still supplied inputs and loss gradients and read predictions and a norm scalar. See [optimizer ownership](../decisions.md#keep-optimizer-state-on-the-tenstorrent-card) and commits `894e256` and `4c11086`.

| Work                 | Host optimizer | TT optimizer and fused kernels |
| -------------------- | -------------: | -----------------------------: |
| Learning per round   |          4.3 s |                          2.3 s |
| Play per round, mean |         6.43 s |                         5.87 s |
| Three rounds, total  |         32.2 s |                         24.5 s |

The end-to-end gain was 1.31x. During play, device inference took 16.8 ms of 45.8 ms per tick. The remainder includes transfers, encoding, search and simulation. Measure those separately before moving the simulator to TT. The device traces changed scope between builds, so their durations alone cannot establish the speedup.

## What does matrix sampling cost?

From `python/`, run `pixi run python benchmarks/bench_step.py --steps 256 --gradient-interval 64`. On December 26, the N300d used two chips, the default six-layer model, 1,024 boards and seed 0. The benchmark reset AdamW and weights between passes and reused the same inputs and loss gradients.

The baseline averaged 57.742 ms per update. Sampling all 27 matrices every 64 updates averaged 57.969 ms (+0.39%). The four sampled updates averaged 70.761 ms. Both passes ended with bit-identical FP32 master weights. This includes scalar readback and JSON encoding. It excludes startup, self-play, Rust IPC and Parquet writes.

A one-round self-play check with `SHUAI_SHAPE=small` and seed 731 produced 27 rows at update 64 in a 2,149-byte file. DuckDB reconstructed a global norm of 0.81027392 from the matrix norms. The trainer recorded 0.8102739.

TT-Metal warned about temporary allocations while a trace existed. The worker reads the reductions and releases temporary tensors before the next replay. Keep the weight comparison when changing this lifetime. See [training queries](../evaluation.md#diagnose-a-training-update).

## Development games

The AVX2 arena changes in `9a3534d` and `10faa20` kept game outcomes and tick counts fixed in the following comparisons. The first two used v24-base rounds 60 and 40. The search comparison used round 60 on both sides.

| CPU workload                      | Games | Ticks |   Before |   After |
| --------------------------------- | ----: | ----: | -------: | ------: |
| Raw policy                        |    20 | 9,651 |  19.17 s |  7.69 s |
| Standard                          |    20 | 9,322 |  21.22 s |  7.76 s |
| Search with 64 simulations vs raw |     4 | 2,079 | 346.15 s | 78.34 s |

The Rust audit, which was removed after revision `1f3af9a`, matched final armies and land in all 13,835 v24-base games. The earlier Python analysis computed different metrics, so its timing cannot establish an equal-work speedup. To repeat the audit after [setup](README.md#reproduce-the-december-26-measurements), run the following command.

```sh
(cd "$out" && cargo run --locked --release -p shuai-train --example replay_audit -- "$runs/v24-base/rec" --tier all --threads 8)
```

## Why did one model win every game?

The apparent 20-0 win followed the first TT slot when the weights swapped. The second slot returned zeros. Discard scores from the affected two-model path in `7a2405f`, including the 19-0-1 result. Commit `0826689` releases traces before allocating new buffers and captures them again after loading.

For changes to model loading, check both slots against the CPU with different shapes and reverse the load order before running games. Compare throughput on identical maps and weights. Check single-game p99 separately because concurrent games hide idle time.
