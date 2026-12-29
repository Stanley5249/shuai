# Can restarts from recoverable positions teach Shuai to invest?

The plan below was fixed before training. Results follow it.

## What does the learner miss?

L20000 played itself on 200 development starts with the sampled moves of training. Both players' holdings were read every 25 ticks from tick 75. The human rows use the 5,308 replays of the training maps.

| Who owns a city | Human positions | L20000 positions |
| --------------- | --------------: | ---------------: |
| Nobody          |           38.6% |            97.6% |
| One player      |           11.5% |             2.4% |
| Both players    |           49.9% |             0.1% |

A policy that never meets a position cannot learn what it is worth.

## Plan

Question: does PPO that restarts half of its full games from recoverable human midgames play held-out positions better than ordinary PPO, without losing full-game strength?

Both arms continue L20000 (`1b2749b2b1f4`) for 3,000 rounds with the same seeds, opponents, map pool and settings. The first two seeds are 911 and 912. A third seed, 913, runs if time allows and then counts in every gate. The arms differ only in `positions`, which is 0 for `full` and 0.5 for `mixed`. A restart keeps the setup, the clock and both players' memories. Shuai checkpoints play every move after it. The position pool comes from the replays of `train_maps.json`. L20000 finishes each position eight times for both sides, and a position stays only if each side won at least once and the median game lasted 20 more ticks.

The test has 613 positions from 253 development boards, chosen the same way with 16 games each and enriched for city ownership and gaps (SHA-256 `edb7a8c74fce`). A score plays each position from both seats against L20000, four times, with sampled moves. The judged model is the mean of the last ten snapshots, rounds 2,550 to 3,000. The means of rounds 550 to 1,000 and 1,550 to 2,000 show the trend.

| Gate | Rule |
| --- | --- |
| Coverage | At least 20% of the decisions kept for PPO have a city owner, and at least five times the share of `full` |
| Learning | `mixed` minus `full` on the test is positive in each seed, and the 95% interval of the pooled difference, resampled by board, is above 0 |
| Strength (development) | Over 600 map pairs of `raw:` against `raw:L20000`, the lower end of the 95% paired interval is above 45%. The maps are all 300 development maps and 300 generated maps from seed 9100000 |
| Stability | `first_kl` stays below 0.01, the entropy stays between 0.2 and 0.6, and no gradient is infinite |

The test measures positions that L20000 can still win or lose from both sides. L20000 therefore helped to choose them, and the result says nothing about lost positions. Of 1,500 drawn test positions, 80 were too short or could not be restored and 323 were rejected. No test board appears in the training positions or maps after rotation, reflection or a seat swap.

A `mixed` model that misses only the strength gate can still justify a longer run if its full-game score against L20000 and its test score both rise over the three means, in at least two seeds. A score rises if each mean is higher than the one before. If the learning gate fails in both seeds, the longer run is ruled out.
