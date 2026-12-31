# Where should the next millisecond go?

[Research index](README.md) | [Measurements](../experiments/2026-12-26-throughput.md) | [Flight queries](../evaluation.md#match-a-training-update-to-a-tt-flight)

A card can process many games per second and still return one move too late. Measure one live game, several concurrent games and training separately. The objective for search is a better move delivered before the next 500 ms tick.

## How much time is safe to spend?

**Open.** Measure from receiving the update to sending the order. Record server arrival evidence separately. Include queueing, encoding, inference, simulation, scheduling and transport. Start near a 300 ms local budget and reserve time for observed jitter. A client-side timer cannot prove server acceptance.

One part is answered. The bot now [shortens its own deadline](../experiments/2026-12-30-recoverable-starts.md#how-much-time-may-a-live-decision-take) when moves arrive late, and slowly takes the time back when they do not.

Use the slowest recent batch plus a margin to decide if another fits. Keep a policy fallback even if the first batch stalls. Log p50, p95, p99, worst time, deadline misses and actual late orders. Test one game before filling both chips with concurrent matches. Keep other CPU work off the live host. [Earlier timing](../experiments/2026-12-27-rollout-search.md) changed with concurrency.

## Can simulation overlap inference?

**Open.** While the N300d evaluates one batch, let the CPU advance an independent one. Compare splitting a batch across chips with giving each chip its own stream. A large batch amortizes submission costs but delays tree updates. Measure completed search rounds, repeated leaves and overrides that improve decisions at the same deadline.

Give each shared buffer a clear owner until the device signals completion. Avoid overwriting a saved forward pass before backward. Trace stalls at host barriers, Python command handling, device waits and readback. A second queue helps only if work can overlap. The answer and rival traces need 0.25 of the 0.35 seconds of play, and their reads share the queue. [Two ways to overlap the reads](../experiments/2026-12-26-throughput.md#how-long-does-the-host-wait-for-answers) were slower. A read that a second thread starts when the trace ends may still save 5% of a round. Leave cores for the worker and slow openings. Test pinning and a small worker pool against the default scheduler before choosing machine-specific settings.

## Which host work can disappear?

**Open.** Split the tick into observing, encoding, ranking, simulation and new games. Look at the slowest worker too. A rare opening can hold up a whole batch. Planning the openings of a map pool at startup [cut a round from 3.6 to 0.74 seconds](../experiments/2026-12-29-strategy.md#why-was-training-slow) with the same games. The trainer already lets one half of the tables use the card while the host advances the other half. A round of play took at least 0.50 seconds on the card, so [little was left for the host](../experiments/2026-12-30-one-runtime.md#how-much-can-a-faster-host-save). Almost half of that was the [read of the answers](../experiments/2026-12-26-throughput.md#how-long-does-the-host-wait-for-answers). Larger pages cut play to 0.40 seconds, and [sending each full chunk early](../experiments/2026-12-26-throughput.md#can-the-observations-leave-earlier) cut it to 0.35.

- Reuse flat scratch arrays for candidate ranking and pruning. Skip a defensive distance map when no threat can enter its range.
- Compare SIMD within a board with SIMD across boards. Include packing, branching and remainder work. Compare disjoint cache-aligned writes with the original layout to isolate false sharing.
- Encode directly into the shared slot to remove a copy. Verify strides, lifetimes and the cost of waiting for the slot. Compare whole rounds before keeping unsafe or hardware-specific code.

## Would a different host interface help?

**Open.** The Rust trainer and Python worker map the same bytes at potentially different addresses. Pass offsets, shapes and ownership across that boundary. Keep network I/O responsive while a bounded CPU pool advances games. Measure an empty command, a real transfer and a full tick independently.

OpenVINO [replaced the custom CPU math](../experiments/2026-12-30-one-runtime.md). Embedding Python with PyO3 or calling TT-Metal from native code is worth testing if dispatch dominates after batching. Neither removes the device transfer by itself. Keep a CPU reference and test startup, cancellation, worker exit and checkpoint recovery before replacing the process boundary.

## Should the card own more of a game?

**Parked.** Reopen when a trace shows that moving expanded features or simulation dominates the tick. First send compact board data and expand observations on device. Then consider keeping many games resident, applying movements, fog and production there. Match the Rust simulator tick by tick, including ties, hidden views and terminal states. Measure transfer savings after synchronization and host decisions.

Two smaller steps come first. Neither has been built, and the savings are estimates.

1. Draw the move on the card. Return only the move, its probability and the values instead of a score for every move. This may save up to 15% of a round. The probability must match the one that learning computes later.
2. Send the raw state of each tile, about 5 KB per board instead of 22 KB, and build the features on the card. Alone this may save 4%, because the card already computes while the next boards arrive.

Patches between turns, as the game server sends them, are smaller still. But learning reads the boards in random order, so a board would need up to 64 patches to rebuild. Patches fit play and not learning.

Remembering work between turns, like the key-value cache of a language model, promises little. In 75,810 boards of 60 games of `N21000` against itself, 95% of the nonzero inputs were the same as one turn before. But every token also contains numbers that all tokens share, such as the turn and the army totals, so no token was unchanged. Without those numbers 35% would be, and attention then mixes the changed tokens into all others after one layer. The first layers could be at most 1.2 times as fast.

The [optimizer already lives on the card](../decisions.md#keep-optimizer-state-on-the-tenstorrent-card). Compare fused reduction, clipping, AdamW and moving-average updates with `python/src/tt_shuai/reference.py`. Before writing custom kernels for attention or gradients, identify the expensive operation, tensor shapes, layout conversions and device idle gaps. Check precision on multiple seeds, forward scores and backward gradients. A faster kernel can still slow a full round.

## Where does a training update wait?

**Open.** Trace both halves of a batch. If the host waits to read the second output before writing the first gradient, try submitting the ready gradient first. If clipping waits for a scalar norm, compute the reduction and clip on the device and report the norm afterward. Compare whole updates as well as the sum of kernel times.

Reuse transposed weights within one update. Check local memory at the largest rows per core used by PPO. A smaller batch can make an allocation failure disappear while changing the workload. For a precision change, locate the first differing tensor on fixed inputs and repeat the run before diagnosing a race.

## How do we detect a fast but incorrect run?

**Answered for the known failure.** A [two-model test](../experiments/2026-12-26-throughput.md#why-did-one-model-win-every-game) once favored whichever weights occupied the first slot. Reverse the load order, swap seats, compare both outputs with CPU and exercise different shapes. Recreate traces when their buffers change. Include reloading and shutdown tests so a warm benchmark cannot hide stale weights.

For throughput comparisons keep maps, moves, precision, update count and work per batch fixed. Check that the next optimizer update after resume matches a continuous run. A run that skips batches, changes a schedule or silently falls back to CPU answers a different question.

## Can we reproduce a diagnosis from the data?

**Open.** Link each run, attempt, round and optimizer step to the relevant host and device spans. Keep operation names, tensor shapes, sampling interval, query and input revision. Replaying the query should recover the same denominator. A round can emit many rows. Group by round before averaging its duration. Missing samples are unknown, never zero. Compare trace-on and trace-off time for the same work.

Use [recorded games](../evaluation.md#inspect-the-games) to join decisions, games and updates in DuckDB over Parquet. Keep raw time series separate from small summaries. Compare compression and selective column reads before changing storage. Account lookup and recovery have different requirements from scanning millions of decisions.

Sample matrix norms and inspect the policy, critic, belief and encoder separately. Compare the reconstructed norm with the optimizer's norm. Display clipping, skipped epochs and truncations next to throughput. For a suspicious step, follow the query to a flight timeline and the corresponding replay. An operation graph with tensor shapes on its edges can explain an unexpected conversion.
