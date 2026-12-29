# What must be true before a week of training?

The goal is stronger 1v1 play on unseen ladder starts under a 500 ms deadline. Keep V4800 frozen as a reference. The next investment is a short comparison on replay maps. A week of training depends on the results below.

## 1. Establish the rules and inputs

The [seat check](../experiments/2026-12-28-readiness.md) found identical inputs with different combat outcomes. Reproduce it in a regression test. In private games, capture both players' updates around equal attacks on even and odd ticks. Check ownership, army, the tick before execution and order acknowledgements. Vary source size, half orders, friendly transfers, attacks on generals and moves entering a source. Record modifiers. For three or more players, choose contests where reversal and cycling predict different winners. Keep multiplayer claims and data separate until those tests pass.

After confirming the 1v1 rule, expose whether the viewer wins an otherwise tied rank. Preserve production phase. Version the input format and preserve old checkpoint semantics. Check both seats in live views, replay reconstruction, sampled worlds, CPU and device inputs. Swapping seats must flip the feature. Rotating or shifting the same board must preserve it. Changing hidden facts while holding observations fixed must leave inputs unchanged. Block long runs on any unexplained difference in the supported cases.

## 2. Build replay pools before drawing positions

Use replay starts as the reference for training and development once the [current protocol](../evaluation.md#train) and loaders support them. Fail on a missing pool. Keep formal evaluation on unseen ladder boards.

Test whether generated starts improve transfer. Compare replay starts alone with a fixed mixture at equal training time. Separate the [ladder-style generator](../../crates/shuai-sim/src/generate/random.rs) from the [spanning-tree terrain generator](../../crates/shuai-sim/src/generate/connected.rs). The latter supplies terrain for tests. It removes leaves and retains all surviving grid edges. Measure detours and bottlenecks before assuming it produces mazes. Add legal spawns and cities, check that the belief mask admits the true home, and judge each mixture on fresh replay maps. Keep generated scores separate.

- Start with the historical training archive for training only. Extract supported boards separately from move histories. Start fresh games with random weights. Keep human imitation separate. Admit a midgame only after replay validation and reconstruction of both players' legal memories. Score new on-policy decisions only.
- Collect later, disjoint development boards and reserve a still later formal pool. Exclude previous evaluation samples, smoke games, failed runs and known diagnostics. Group by replay ID and canonical board across seat swaps, rotations and reflections before splitting. Keep all branches of one board together. Save source, time, rules, hash, rejection reason and split. Check zero overlap. Keep the existing ladder pool isolated.
- Give the trainer, arena, search tools, duel runner and audit the same board reader. Record the manifest hash, sampler state, map ID, seat and any starting tick in checkpoints and logs. Prove that resuming selects the same next games and produces the same updates. Update the protocol with the implementation.

Compare restarts from human games with restarts from self-play at the same training cost. Match the starting tick, income gap and immediate threats. Replay the prefix once to rebuild each player's memory. Check that the next input matches uninterrupted play. Discard the recorded continuation and outcome. Both policies must play fresh moves from the snapshot.

Count the PPO samples the learner actually receives from the weaker seat. A delayed start alone does not establish a deficit. Separate similar armies with unequal income, an army lead with lower income, and deficits in both. Include recoverable positions and report forced losses separately. Compare wins from the same weak seat on unseen boards, then check whether the gain exceeds the change from even starts.

Within each source compare random starts with positions before a reversal, a stall or a disagreement between search and policy. Keep full games in each arm. A policy that converts a supplied lead may still struggle to create one.

## 3. Locate the first failure on frozen weights

Run raw, planned, single-view rollout and multi-view rollout on matched development starts. Log the observation, legal moves, policy shortlist, tactical override, search decision and executed order. Keep the normal map sample unbiased. Report deliberately enriched cases separately with counts of eligible maps and opportunities. Preserve source replays and device traces. Write analysis tables as Parquet and keep DuckDB queries beside the results.

| Question | Test and decision |
| --- | --- |
| Can it navigate? | Select real corridors and detours by path length relative to grid distance. Use shortest paths on known passable tiles for fixed goals. Separate fog exploration and useful reversals. Measure excess steps, arrivals and loops without progress. Try graph features only if visible detours fail. |
| Does orientation matter? | Transform the entire observation history and invert actions. Check legal sets, policy disagreement, value drift and match score. Compare consistency training with existing augmentation before replacing the encoder. |
| Can it defend or finish? | Branch real threats, leads and deficits. Enumerate simultaneous replies in small endings. Report forced wins missed, avoidable losses and unresolved cases. Compare comeback and conversion rates by deficit and time. Treat a swap as a continuation. |
| Does it invest well? | Identify affordable cities and plausible alternatives. Compare capture, expansion and defense with paired continuations beyond payback. Measure survival, net resources and wins. Never reward capture count alone. |
| Does memory help? | Compare the same current view with different legal histories. Separate enemy general prediction before first sight from recall afterward. Report mask exclusions, log loss, top-k hits, hidden-stack localization and decision quality. Keep hidden state in labels and the judge. |

## 4. Decide whether to scale

Profile each architecture before and after the change on matched workloads. Use a [short recording](../evaluation.md#match-a-training-update-to-a-tt-flight) on the N300d. Check both chips when training. Separate startup, host waits, transfers and device time. Confirm throughput and live tail latency without the profiler. Recheck CPU and device agreement before interpreting speed.

First compare replay starts alone with a curriculum that also samples validated late positions. Use the same corrected encoder, random initialization schedule, opponents and time budget. Change one factor per comparison. Measure decisive games, timeouts, wasted batches, map reuse, games per hour and score against frozen opponents. Compare equal rounds and equal elapsed time. Stop on nonzero first KL, inconsistent resume, leakage or unexplained rules failures.

Proposed decision rule: screen on two training seeds, then confirm the selected change on fresh development pairs with a third seed. Set the map count from pilot variance before confirmation. Require improvement on both screening seeds and a positive lower bound on the paired 95% interval for the confirmation score difference at equal time. Resample whole maps. Report seed variation separately. If evidence is inconclusive, extend only the diagnostic that could change the decision. Check the claimed capability directly and investigate regressions before scaling.

Require an uninterrupted single-game Socket.IO smoke run through wins and losses. Compare search on and off with identical weights, then flat and multi-view at equal deadlines. Record total evaluations per game, late ticks, missed moves and audited results. Re-estimate the seven-day budget from actual replay throughput including evaluation and recovery. Freeze the final candidate and fresh ladder pool before the formal draw. Follow the [formal protocol](../evaluation.md#test-a-frozen-candidate) and keep the results out of training and selection.
