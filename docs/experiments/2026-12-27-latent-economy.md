# Can a small network learn the economy and dynamics of the game?

It learned the economy, and self-play from the result alone made it steadily stronger. The final network won 25 of 40 games against Human.exe, with or without search. Its learned dynamics do not support a search yet. Playing moves forward with the exact rules helps in self-play, but shows no gain live.

All networks use the small shape with 1.07M parameters, plus dynamics layers where noted. The first weights imitate human games. After that, only the result of a game gives a reward. One round is 65,536 decisions and 16 updates, and takes about 1.2 s. Arena games are paired with swapped seats on generated maps, and both sides use `planned:`. None of these runs started from random weights, so none is a formal candidate under the [evaluation protocol](../evaluation.md).

## Did self-play keep improving?

| Checkpoint | Rounds since imitation | Mean score on eight fixed opponents |
| ---------- | ---------------------: | ----------------------------------: |
| Imitation  |                      0 |                               54.6% |
| E500       |                    500 |                               70.5% |
| M1950      |                  2,450 |                               78.9% |
| R500       |                  2,950 |                               83.9% |
| T1         |                  3,450 |                               86.2% |
| V1000      |                  4,830 |                               89.9% |
| V2000      |                  5,830 |                               90.9% |
| V4000      |                  7,830 |                               93.9% |

Each score has 100 games per opponent. Imitation met six of the eight. The panel is nearly beaten, so later progress needs head-to-head games. V1500 beat T1 by 230-170, and V4800 beat V2000 by 267-133.

## What helps training?

Each row changes one setting from the same first weights. The score belongs to the first setting.

| Question | Comparison | Score |
| --- | --- | --: |
| Is reward shaping needed? | Land reward against result only, 500 rounds | 154-146 |
| Do human games help as an anchor? | 6% human games against none, 500 rounds | 136-164 |
| Is the learning rate too low? | 1e-4 against 3e-5, 500 rounds | 164-136 |
| And higher still? | 2e-4 against 1e-4, 500 rounds | 280-320 |
| Do longer returns connect early moves to the result? | Lambda 0.98 against 0.95, 500 rounds | 258-342 |
| And shorter ones? | Lambda 0.90 against 0.95, 500 rounds | 318-282 |
| Do the economy and dynamics lessons help? | Both against neither, 1,000 rounds each | 328-272 |
| Also at equal time? | 750 rounds with them against 1,000 without, 16 minutes each | 294-306 |

The lessons help per round but make each round 35% longer, so they gain nothing per hour. The [economy-only follow-up](2026-12-27-search-controls.md#did-predicting-resources-alone-improve-play) found no gain from keeping the lesson during further training from E500.

## Which bug held the league back?

Some tables play against an earlier snapshot. The trainer copied the rival's logits over the moves of every fourth board, but only half of those tables met a rival. PPO then treated moves of another network as its own on about one board in eight. `first_kl` showed it: it must be zero before the first update, and it was 0.02 to 0.22.

After the fix, 500 rounds beat 500 rounds with the bug by 225-175 from the same weights. All rows above except those about lambda and the higher rate ran with the bug.

## What did the network learn about the economy?

The head predicts the land and army of both players 10, 50 and 200 ticks ahead. On 2,693 positions of 60 new games, V4800 beats "no change" and a line fitted to the leaderboard for all twelve pairs of resource and horizon. The mean squared error is 15% to 39% below the line.

The first head predicted totals and lost to "no change" at 10 and 50 ticks. Predicting the change from the leaderboard fixed that within 250 rounds.

## Why did latent search not help?

The search follows Gumbel MuZero, runs one tree per turned or shifted view and can stop after any simulation. It did not beat the same network without search: 95-105 and 92-108 with 64 simulations on M1050.

The imagined positions follow the real ones. With the moves given, the imagined win chance of V4800 explains 22% of how the critic moves over 8 ticks, and 97% of changed tiles are right after 5 ticks. But a search has to compare moves from one position.

- The critic ranks likely moves only after several exact ticks. On V1500 its correlation with exact playouts is 0.00 after one tick, 0.52 after 5 and 0.67 after 15.
- The imagined values correlate with those playouts at about zero, at every depth from 1 to 8.
- With exact rules in place of the learned dynamics, search works.

| Search with exact rules, 64 games per decision | Same network without search |
| ---------------------------------------------- | --------------------------: |
| U350, 8 ticks, knows the hidden position       |                        52-8 |
| U350, 8 ticks, samples hidden positions        |   33-18, stopped by a panic |
| V4800, 8 ticks, samples hidden positions       |        48-28, stopped early |
| V4800, 16 ticks, samples hidden positions      |                       59-21 |

So the critic is good enough to search with. The learned dynamics lose the difference between moves, and hidden positions cost part of the rest. The [three-layer follow-up](2026-12-27-search-controls.md#did-deeper-dynamics-distinguish-moves) also missed the ranking threshold.

With 64 simulations, latent search on V4800 also got 94-106 against the same network.

The panic came from `Observer`, which kept its first home after both players took each other's general and swapped homes. It is fixed and tested.

## How does it play live?

V4800 and its search settings were frozen before these games. Each row has 20 map pairs with swapped seats, and all pairs passed the audit. The intervals resample whole pairs.

| Opponent                        | Search      | Wins and losses |   95% interval |
| ------------------------------- | ----------- | --------------: | -------------: |
| Human.exe `8e41f13`, 2026-12-24 | Exact rules |           25-15 | 47.5% to 77.5% |
| Human.exe `8e41f13`, 2026-12-24 | None        |           25-15 | 47.5% to 77.5% |
| Human.exe `9c4f8d2`, 2025-02    | Exact rules |           28-12 | 55.0% to 85.0% |
| Human.exe `d2ea1cc`, 2024-06    | Exact rules |           28-12 | 57.5% to 82.5% |

Earlier checkpoints without search lost to the first revision: E500 by 3-17 and R500 by 5-15. The network explains this progress. With 40 games each, a small effect of the search could still hide.

An earlier attempt with 24 records does not count. The search server stopped when the first game ended, because a live game sends one more view after a general falls, and our bot then made no moves. That is fixed and tested, and the games above use new maps.

Four games at once share the card. The median decision took 111 ms against the first revision, and the slowest 297 ms. Two of 16,254 decisions against the 2025 revision took longer than 500 ms, while an arena used the same CPU. No move was counted as late.

The live results of E500 and R500 were read during the day. They prompted one idea, starting games late, which was dropped because our own recordings did not support it. No setting or checkpoint was chosen by a live score.

## Decision

Keep training by self-play from the result alone. It gave the largest and most consistent gains, and 4,800 rounds take about 95 minutes. Leave latent search closed until its dynamics can tell moves apart.

The [follow-up controls](2026-12-27-search-controls.md) cover the larger live sample, fresh rollout maps, the economy loss and deeper dynamics. The long run remains separate.

The original plan used these rules. The follow-up increased the sample sizes and changed the order.

| Run | What it decides | Rule |
| --- | --- | --- |
| V4800 without search in 200 live games | Whether 62.5% holds | At least 55% wins |
| Economy lesson alone against no lessons, 1,000 rounds each | The recipe of the long run | Wins 600 games with z above 2, or drop the lesson |
| The long run with the winning recipe | How far this network can go | Stop when a day of training no longer wins 55% against the day before |
| Three dynamics layers against one, 300 rounds each | Whether to reopen latent search | Imagined values correlate above 0.3 with the critic after 5 real ticks |

V4800 started from imitation, so its 200 games confirm this result and are not a formal report. A formal candidate needs the same recipe from random weights.

Weights, logs, scripts and `NOTES.md` are in the local archive under `experiments/2026-12-27-latent`, and the live games under `evaluation/2026-12-27-latent`. `long.sh` there holds the settings of the long run.
