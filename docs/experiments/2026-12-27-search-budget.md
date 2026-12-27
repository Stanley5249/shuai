# Does Shuai play better by thinking longer?

Search makes the frozen V4800 network choose better moves, but a budget above about 110 ms adds nothing we could measure. One batch raised the score against Human.exe from 57.5% to 78.3% on the same 60 maps. Going from 107 to 320 ms changed the value of a searched decision by 0.06, with a 95% interval from -0.32 to 0.44. On this scale a win instead of a loss is worth 2,000. We had set 0.8 as the smallest useful gain. Turn on one batch per tick for live play. Do not scale the budget until the critic or the belief improves.

All results use `V-still.safetensors` from the [search controls](2026-12-27-search-controls.md) and generated maps, so they are development evidence.

## How did we judge a move?

A match spends most of its games on decisions where both sides agree. The `trial` command plays the policy against itself and draws positions where the second move has at least 3% of the favorite's probability. The first trial, `width`, used 0.3%. Each selector chooses a move from sampled boards. For every move that some selector takes, the simulator then plays 256 games from the true position with fresh luck. The critic scores a game that is still open after 240 ticks. The selector never sees the true position or these games.

A gain is the difference in win-minus-loss value against the policy's favorite, times 1,000. We estimate that 0.8 per searched decision moves an even match to about 55%. Intervals resample whole maps 10,000 times.

The main question, the useful gain, the sample size and the maps were written down before each confirmation run.

## Does a larger budget help?

No. The selector compares up to four moves over 16 ticks and trusts a mean difference of 0.02 as much as one nat of the policy. It ran on 5,037 positions from 420 new maps.

| Games in total | Time for one live game | Gain over no search |
| -------------: | ---------------------: | ------------------: |
|             64 |      part of one batch |   3.96 [1.99, 5.93] |
|            512 |                 107 ms |   4.64 [2.58, 6.70] |
|          1,024 |                 214 ms |   4.76 [2.70, 6.84] |
|          1,536 |                 320 ms |   4.70 [2.61, 6.81] |

The main comparison, 1,536 against 512 games, gave +0.06 [-0.32, 0.44]. An earlier run of 2,496 positions at temperature 0.03 agrees: -0.05 [-0.41, 0.30]. Even 512 against 64 games is uncertain, at +0.67 [-0.04, 1.40].

Lowering `temperature` from 0.03 to 0.02 at 512 games gained 1.01 [0.40, 1.69]. A smaller trial had pointed the same way, at 0.68 [-0.21, 1.57]. The tuning data did not, so check it in a match before changing the default.

## What else could use the time?

| Idea | Test | Result |
| --- | --- | --- |
| Compare up to eight moves instead of four, with three times the games | 2,496 positions | +0.47 [-0.46, 1.42] |
| Play 24 ticks instead of 16, with twice the games at temperature 0.02 | 2,520 positions | +0.30 [-1.64, 2.06] |
| Branch again at the next decision, at equal work | 100 map pairs | 97 wins, 103 losses |
| Follow guesses of the hidden board from tick to tick | 1,922 positions | No better at finding the general or the army |

The first two rows are gains over the live setting of 512 games at temperature 0.03. Each looked better on the tuning positions and then failed on new maps.

The tree gave each move 64 games, then spent 128 on the best two. One side split those over three next moves, shared by all worlds. The other let the policy continue. This was one extra level with little work, so it does not rule out a deeper tree with a different evaluator.

## What limits the search?

Hidden information limits it more than luck does. On the same 160 tuning positions, a search from sampled boards gained 0.5 to 2.2 and a search from the true board gained about 15. The estimated differences between moves correlated 0.32 and 0.79 with the judge. A real player can never recover the whole gap, because the true board also reveals what no history could tell. The true board did not reward a second batch either: +0.49 [-0.50, 1.75].

The search changed 12% to 21% of the searched decisions. About 40% of the changes made the move worse. Most of the gain came before turn 200 and before the enemy general was seen. About half of the changes sent the same army another way. The search almost never passed, reversed a move or split an army.

## Does the time fit in a tick?

Yes. These are times for one game on the N300d, for decisions with one search and 512 games per batch.

| Ceiling |       Batches |    p50 |    p95 |    p99 |  Worst |
| ------: | ------------: | -----: | -----: | -----: | -----: |
|  100 ms |             1 | 115 ms | 122 ms | 123 ms | 123 ms |
|  200 ms |             1 | 113 ms | 120 ms | 120 ms | 123 ms |
|  400 ms | 3 in 85 of 96 | 335 ms | 351 ms | 354 ms | 368 ms |

The first batch always runs, so a 100 ms ceiling is exceeded. A 200 ms ceiling never bought a second batch. No decision passed 450 ms. The policy alone answers in 5 ms.

A batch of 1,024 boards takes about 107 ms for 16 ticks. The host waits for the card during 63 ms of it. In a trace, the card computed for 1.3 ms of each 2.8 ms half cycle, and the rest went to transfers and dispatch. Overlapping the work could speed up the same search, but we have no evidence that it would play better.

## Does one batch help against other opponents?

Yes, on this panel. V4800 played each opponent on the same 100 maps with and without search, and swapped seats. Search used at least 64 games, 16 ticks and temperature 0.03. No game was drawn.

| Opponent | Wins of 200 without search | With search | Paired difference in points |
| --- | --: | --: | --: |
| V2000, an earlier checkpoint | 138 | 166 | +14.0 [6.5, 22.0] |
| R500, a self-play run | 156 | 174 | +9.0 [2.5, 15.5] |
| A PPO run on human games | 171 | 183 | +6.0 [0.5, 12.0] |
| Hand-written strategy | 190 | 196 | +3.0 [-0.5, 6.5] |
| Hand-written strategy, strike style | 177 | 195 | +9.0 [4.5, 13.5] |

The mean gain is 8.2 points [5.6, 10.8]. No panel game was used for tuning. The two hand-written opponents share the r1400 weights.

## Does one batch help against Human.exe?

Yes, in 60 pairs on generated maps. Search raised the score from 57.5% to 78.3%.

|                             | Wins | Losses |              Score |
| --------------------------- | ---: | -----: | -----------------: |
| With search                 |   94 |     26 | 78.3% [70.8, 85.0] |
| Without search              |   69 |     51 | 57.5% [47.5, 67.5] |
| Paired difference in points |      |        | +20.8 [10.8, 31.7] |

Both arms used Human.exe `8e41f13`, the opening planner, seeds 3770000000 to 3770000059 and the same server on the card. Search was the only difference. We fixed the seeds, the settings and the 60 pairs before the first counted game, and alternated blocks of 30 pairs. All 120 audits passed. There were no draws or invalid games. One smoke pair on another seed was stopped early and is not counted.

The search asked for at least 64 games under a 150 ms ceiling. The server fills idle places in a batch, so 38 games that left a final report averaged 418 per decision.

Eight games shared the card. Answers in the search arm took 125 ms at p50, 267 ms at p95 and 466 ms at p99, and 1.2% took more than 450 ms. The server answered 40,670 of 41,067 ticks with search and 41,824 of 41,901 without. So search missed about 1% of ticks, including the last ones of each game. A single game would wait less.

The earlier [40-game samples](2026-12-27-latent-economy.md) found 25 wins with and without search. They were too small to exclude this gain. This test covers one opponent and no ladder maps, so it is not a formal result.

## Limits

- One checkpoint, which started from imitation. A better critic could make a larger budget useful.
- The judge lets the same policy finish the game for both players. It cannot reward a move that needs a stronger follow-up.
- The judge measures one changed decision at a time.

## Reproduce

```sh
cargo run --release -p shuai-train -- trial games "$weights" 8420000 70 6
```

The confirmation used first seeds 8420000 to 8420500 in steps of 100. `trial width` used 8400000 to 8400200, and `trial depth` used 8410000 to 8410200. `bank` stores the value of every game at several depths, to try other selectors without the card. Forks and particles were removed after their tests. Check out `0862896` to repeat them. The local archive `2026-12-27-budget` holds the plan, binaries, logs and analysis scripts.
