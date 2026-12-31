# Can restarts from recoverable positions teach Shuai to invest?

The plan below was fixed before the first round. Later rules were written before their own runs, and each section says what was added.

## What came out of it?

Restarts taught Shuai to win from positions where cities matter, in two seeds. The mean of the restarted and ordinary networks, `M3000` (`2a2efef6076d`), beats L20000 with search off. The same cycle from `M3000` gave `M6000` (`5933ba4786d5`), which beats both. One long run from there did better than a third cycle and gave `N12000` (`46653d585292`). Another 9,000 rounds gave `N21000` (`ec8c0096c054`). Another 32,000 gave `N53000` (`a92494b5c461`), the strongest network so far, which won 71.1% against `N21000`. A further 11,000 rounds added nothing. The policy still almost never buys a city by itself. Lessons, a reward for cities and forced tries did not change that. Its critic misses most of what a good purchase gains. A search that also tries a purchase wins 57.3% [52.5, 62.0] against the same search without it.

## Correction: the first round used games of Human.exe

Games of Human.exe must stay out of training. The training replays come from the public ladder, and 90 of the ones used here were games of Human.exe. They supplied 152 of the 10,015 restart positions, 9 of the 464 purchase lessons and 86 of the 5,308 start maps. A reviewer asked about them after the first round had finished.

All four arms then ran again without any replay in which a player is or was called Human.exe, Himan.exe or EklipZ. This leaves 9,780 positions and 5,178 maps. Two of the 613 test positions come from one of those games too. They stayed, because the test was already frozen and nothing trains on it. The results below come from the clean runs unless they say "first round". L20000 itself was trained on the old maps before this experiment.

## What does the learner miss?

L20000 played itself on 200 development starts with the sampled moves of training. Both players' holdings were read every 25 ticks from tick 75. The human column uses the 5,308 replays of the training maps, before the correction above.

| Who owns a city | Human positions | L20000 positions |
| --------------- | --------------: | ---------------: |
| Nobody          |           38.6% |            97.6% |
| One player      |           11.5% |             2.4% |
| Both players    |           49.9% |             0.1% |

A policy that never meets a position cannot learn what it is worth.

## Plan

Question: does PPO that restarts half of its full games from recoverable human midgames play held-out positions better than ordinary PPO, without losing full-game strength?

Both arms continue L20000 (`1b2749b2b1f4`) for 3,000 rounds with the same seeds, opponents, map pool and settings. The first two seeds are 911 and 912. A third seed, 913, was to run if time allowed. It did not run. The arms differ only in `positions`, which is 0 for `full` and 0.5 for `mixed`. A restart keeps the setup, the clock and both players' memories. Shuai checkpoints play every move after it. The position pool comes from the replays of `train_maps.json`. L20000 finishes each position eight times for both sides, and a position stays only if each side won at least once and the median game lasted 20 more ticks.

The test has 613 positions from 253 development boards, chosen the same way with 16 games each and enriched for city ownership and gaps (SHA-256 `edb7a8c74fce`). A score plays each position from both seats against L20000, four times, with sampled moves. The judged model is the mean of the last ten snapshots, rounds 2,550 to 3,000. The means of rounds 550 to 1,000 and 1,550 to 2,000 show the trend.

| Gate | Rule |
| --- | --- |
| Coverage | At least 20% of the decisions kept for PPO have a city owner, and at least five times the share of `full` |
| Learning | `mixed` minus `full` on the test is positive in each seed, and the 95% interval of the pooled difference, resampled by board, is above 0 |
| Strength (development) | Over 600 map pairs of `raw:` against `raw:L20000`, the lower end of the 95% paired interval is above 45%. The maps are all 300 development maps and 300 generated maps from seed 9100000 |
| Stability | `first_kl` stays below 0.01, the entropy stays between 0.2 and 0.6, and no gradient is infinite |

The test measures positions that L20000 can still win or lose from both sides. L20000 therefore helped to choose them, and the result says nothing about lost positions. Of 1,500 drawn positions, 80 were too short or could not be restored and 323 were rejected. The test takes 613 of the other 1,097, with a limit per replay and more positions that have a city or a gap. No test board appears in the training positions or maps after rotation, reflection or a seat swap.

A `mixed` model that misses only the strength gate can still justify a longer run if its full-game score against L20000 and its test score both rise over the three means, in at least two seeds. A score rises if each mean is higher than the one before. If the learning gate fails in both seeds, the longer run is ruled out.

## Did the restarts teach anything?

Yes, in both seeds. The test score is the share of the 613 held-out positions that a model wins against L20000, played from both seats with sampled moves. L20000 against itself scores 50% by symmetry.

| Model             | Rounds 550-1,000 | 1,550-2,000 | 2,550-3,000 | First round |
| ----------------- | ---------------: | ----------: | ----------: | ----------: |
| `mixed`, seed 911 |            56.7% |       61.8% |       63.9% |       62.9% |
| `full`, seed 911  |            49.1% |       51.3% |       52.7% |       51.3% |
| `mixed`, seed 912 |            56.6% |       60.4% |       63.0% |       62.5% |
| `full`, seed 912  |            47.9% |       47.3% |       47.8% |       54.1% |

At the end `mixed` led `full` by 11.3 points [8.7, 13.9] with seed 911, by 15.1 [12.2, 18.1] with seed 912 and by 13.2 [10.7, 15.7] together. In the first round it led by 10.0 [7.7, 12.3]. All intervals here are 95% bootstraps over boards or map pairs.

Restarts cost some strength in full games. Over 1,200 games of `raw:` against `raw:L20000`:

| Last mean         | Score | 95% interval | First round |
| ----------------- | ----: | ------------ | ----------: |
| `mixed`, seed 911 | 48.8% | 46.2 to 51.6 |       48.6% |
| `mixed`, seed 912 | 50.2% | 47.5 to 53.0 |       48.5% |
| `full`, seed 911  | 55.0% | 52.5 to 57.7 |       54.2% |
| `full`, seed 912  | 52.7% | 50.2 to 55.4 |       53.5% |

All four gates passed in both rounds. What the clean runs trained on:

|  | `mixed`, 911 | `mixed`, 912 | `full`, 911 | `full`, 912 |
| --- | --: | --: | --: | --: |
| Decisions kept for PPO | 49.2 million | 49.2 million | 49.2 million | 49.2 million |
| Kept with a city owner | 30.2% | 30.7% | 2.7% | 3.0% |
| Kept with a city on both sides | 24.2% | 24.6% | 0.1% | 0.1% |
| Kept from the seat behind in army | 14.4% | 14.5% | 9.3% | 9.2% |
| Kept with an advantage above the mean | 50.4% | 50.4% | 50.0% | 49.9% |
| Games | 250,094 | 251,134 | 220,598 | 216,522 |
| Distinct recorded positions | 9,780 | 9,780 | 0 | 0 |

Some positions stay rare. A weaker army with more income, while only the opponent owns a city, gave 168 kept decisions with seed 911. The largest `first_kl` was 2.3e-9, the entropy stayed between 0.28 and 0.42, and every gradient was finite.

## Can one network keep both gains?

Averaging the weights does. Both arms start from the same network, so [`scripts/average.py`](../../scripts/average.py) can mix them. This idea came from the first round and was not in the plan above. The rule for the clean candidate was written before its runs finished: the mean of all four last means, without a choice between seeds.

`M3000` played on maps that no earlier game had touched, with search off:

| Match                                                 | Wins, losses, draws | Score              |
| ----------------------------------------------------- | ------------------: | ------------------ |
| Against L20000, 400 generated map pairs, seed 9600000 |           441-359-0 | 55.1% [51.8, 58.5] |

The candidate of the first round, `3c9cd083c85b`, had won 458-342, or 57.3% [54.1, 60.4], on other new maps. `M3000` descends from L20000 and trained against it, so it is a development model.

Four opponents outside its training league played 200 games each against both networks on the same maps:

| Opponent              |  `M3000` |   L20000 |
| --------------------- | -------: | -------: |
| V2000                 |  192-8-0 | 184-16-0 |
| r1400                 |  199-1-0 |  200-0-0 |
| `strategy/rival`      | 168-32-0 | 168-31-1 |
| `strategy/late-cheap` | 183-17-0 | 183-17-0 |

On the held-out positions it gains more from weak seats than from even ones, and most once both players own a city. No network trained on these positions, but they had already scored the arms, so they do not confirm the result independently.

| Held-out positions                          | L20000 | `M3000` |              Gain |
| ------------------------------------------- | -----: | ------: | ----------------: |
| All                                         |  50.0% |   64.5% | 14.5 [12.7, 16.3] |
| Weak seats, where L20000 won at most 40%    |  28.0% |   47.7% | 19.6 [16.4, 22.9] |
| Even positions                              |  50.0% |   65.9% | 15.9 [12.3, 19.3] |
| Strong seats, where L20000 won at least 60% |  72.0% |   80.5% |   8.5 [5.5, 11.3] |
| Nobody owns a city                          |  50.0% |   54.9% |    4.9 [2.9, 6.8] |
| Only the opponent owns a city               |  39.2% |   57.3% | 18.1 [10.8, 25.5] |
| Only Shuai owns a city                      |  60.8% |   80.6% | 19.8 [12.5, 27.2] |
| Both own a city                             |  50.0% |   73.6% | 23.6 [21.4, 25.9] |
| Behind in both army and income              |  27.6% |   35.2% |  7.7 [-2.2, 19.2] |

Two first-round means then trained for 2,000 more rounds with restarts. Their test scores rose by 1.4 and 1.3 points, inside the noise, and their full games fell from 54.0% to 52.4% and from 56.1% to 49.7%. More rounds of the same arm do not replace the averaging.

## Does the same cycle work a second time?

Yes. The cycle started again from `M3000`: two arms with restarts and two without, 3,000 rounds each, seeds 951 and 952, then the mean of the four last means. The settings stayed the same and the rules were written before the runs. The result is `M6000` (`5933ba4786d5`).

| Match, search off | Wins, losses, draws | Score |
| --- | --: | --- |
| `M6000` against `M3000`, 800 generated map pairs, seed 9800000 | 884-716-0 | 55.3% [53.1, 57.4] |
| `M6000` against L20000, 400 generated map pairs, seed 9810000 | 478-321-1 | 59.8% [56.4, 63.0] |

The gain comes from the averaging. On the held-out positions, where `M3000` scores 64.5%, no single arm clearly beats it:

| Network                             |                     Change from `M3000` |
| ----------------------------------- | --------------------------------------: |
| `mixed`, seeds 951 and 952          |   +1.2 [-0.4, 2.8] and +1.3 [-0.4, 3.1] |
| `full`, seeds 951 and 952           | -5.3 [-7.0, -3.5] and -5.8 [-7.7, -4.0] |
| Mean of the pair, seeds 951 and 952 |     +2.8 [1.1, 4.3] and +3.1 [1.5, 4.6] |
| Mean of all four, `M6000`           |                         +3.4 [1.8, 4.9] |

`mixed` beat `full` in both seeds again, and 29.7% and 29.5% of its kept decisions had a city owner, against 2.8% and 2.6%. The runs are `08e5918b5462ad95` and `a0e57650e3253530` (`mixed`) and `dd5c6ea56d93c704` and `51bc595e9aecbda9` (`full`). A cycle takes 2.8 hours of the card.

Averages of arms with the same starts were not tested in full games, so this does not tell whether the mix of starts or the number of networks matters more. `M6000` descends from L20000 and `M3000`, which also played in its league, so it stays a development model.

### Where does the gain come from?

Mostly from the mean. Each part of `M6000` played `M3000` on the same 200 generated map pairs. This check came after `M6000` had passed and chose nothing.

| Network                    | Score against `M3000`                     |
| -------------------------- | ----------------------------------------- |
| `full`, seeds 951 and 952  | 51.3% [46.5, 56.0] and 51.5% [46.5, 56.2] |
| Mean of both `full` arms   | 52.5% [47.5, 57.5]                        |
| `mixed`, seeds 951 and 952 | 43.5% [39.0, 48.0] and 47.6% [42.8, 52.2] |
| Mean of all four, `M6000`  | 54.3% [49.8, 58.8]                        |

The restarted arms are weaker alone, yet the mean with them scored highest. The intervals overlap, so 400 games cannot show that the restarted arms add strength to the mean.

## Is one long run better than another cycle?

Yes, with one seed. Both started from `M6000`, had the same settings and trained for 12,000 rounds in total. The third cycle was four arms of 3,000 rounds and their mean. The long run restarted a quarter of its games from midgames, which is the same share of restarts overall. Its candidate is the mean of rounds 10,200 to 12,000. The rules were written before the runs. Each match has 800 generated map pairs, with search off.

| Match | Wins, losses, draws | Score | Held-out positions, change from the opponent |
| --- | --: | --- | --: |
| Third cycle against `M6000` | 851-749-0 | 53.2% [50.8, 55.6] | +1.7 [0.2, 3.3] |
| Long run, `N12000`, against `M6000` | 945-651-4 | 59.2% [56.8, 61.3] | +6.5 [5.0, 8.1] |
| `N12000` against the third cycle | 909-689-2 | 56.9% [54.7, 59.2] |  |
| 9,000 more rounds, `N21000`, against `N12000` | 919-678-3 | 57.5% [55.2, 59.7] | +2.4 [0.9, 3.8] |
| 32,000 more rounds, `N53000`, against `N21000` | 1138-453-9 | 71.1% [69.0, 73.2] | +7.0 [5.6, 8.4] |
| 11,000 more rounds against `N53000` | 787-804-9 | 49.5% [46.9, 51.5] | -0.1 [-1.4, 1.2] |

`N12000` also beat L20000 by 543-256-1, or 67.9% [64.6, 71.1]. `N21000` then met four older networks on 400 new map pairs each, with search off:

| Opponent | Wins, losses, draws | Win rate           |
| -------- | ------------------: | ------------------ |
| `M6000`  |           537-261-2 | 67.1% [64.1, 70.1] |
| `L20000` |           593-206-1 | 74.1% [71.1, 77.0] |
| V4800    |            727-72-1 | 90.9% [88.8, 92.9] |
| V2000    |            753-45-2 | 94.1% [92.5, 95.8] |

It also played Human.exe `8e41f13` with `planned:` on the 100 map pairs that [V4800 and `L20000` had played](2026-12-29-strategy.md#is-it-stronger-against-humanexe). It won 187 of 200 games, or 93.5% [90.0, 96.5]. `L20000` had won 179 and V4800 121. The gain over `L20000` is 4.0 points [-1.2, 9.2], so Human.exe no longer separates strong networks. The maps are generated, so this is not a formal result. The run is `2026-12-31-151136-duel-ec8c0096c054-planned-human`. A first start on the same maps was stopped after eight games and is not counted, because a timing test had paused it.

`N53000` is the mean of rounds 27,200 to 32,000. Its run started from `N21000` with the same settings and took about five and a half hours on one card. The gain is the largest of the four continuations, but the run was also the longest, so this does not show that a round teaches more than before. `N53000` still owns almost no city at tick 300.

Another 11,000 rounds from `N53000` failed both rules, so `N53000` stays the strongest. The mean of rounds 9,350 to 11,000 (`b4b9015e378c`) is about as strong as its start. One guest changed from V4800 to `N21000`. One seed does not show whether more rounds of this kind have stopped helping or the run was too short. Each continuation starts again at the full learning rate, so a short one may spend much of its time recovering. A longer run would test that.

The learning rate falls to a tenth over each run, so short arms spend much of their time at a low rate. That may be why they gain less.

In training, its win rate against five fixed older networks rose from 61% to 75%, and the error of the value fell from 0.030 to 0.027 after a rise to 0.034. The win rate in the metrics also counts snapshots of the same run, which get stronger, so it hides part of this.

The runs are `b1434342300eadeb` and `92a33cc6f365eb92` (`mixed`, seeds 953 and 954), `020a20cfdd765c40` and `f0094be4bb232211` (`full`), `6216b4b3f5df2ef4` (long, seed 955), `5d7d849ffa839b7f` (9,000 more, seed 956), `25f1fae9f4bb2263` (32,000 more, seed 981) and `5e16ca1537e01aec` (11,000 more, seed 991).

## Does longer training lead to purchases?

Not so far. Each network played itself for 200 games on development maps with sampled moves. A loop is a move taken back at least eight times in a row.

| Network                        | Players who bought a city | Players in a loop |
| ------------------------------ | ------------------------: | ----------------: |
| V4800                          |                      3.0% |              2.0% |
| Run L, mean up to round 5,300  |                      4.0% |              0.5% |
| Run L, mean up to round 10,450 |                      2.0% |              2.0% |
| Run L, mean up to round 13,000 |                      5.5% |              0.5% |
| L20000, 400 games              |                      4.0% |              1.8% |
| `M6000`                        |                      4.0% |              2.0% |
| Third cycle                    |                      7.0% |              3.5% |
| `N12000`                       |                      6.0% |              3.0% |

These are few events, so a slow rise could hide in them. `N12000` almost never takes a city that it stands beside: 0.5% within 30 ticks, over 59 held-out positions with a good purchase.

Run L was still learning when it stopped. Against the fixed network V4800 its win rate in training rose in every 4,000 rounds: 45%, 57%, 66%, 76% and 81%. The gradient norm was above the clip of 0.5 throughout and says little about progress.

## Can the search teach the policy?

Not in this form. The search with 512 games improves the value of a decision of `M3000` by 4.6 thousandths [1.8, 7.6] and repeats its pick 96% of the time, over 2,159 positions. So a second learning signal was added to PPO: 256 decisions per round were played forward, eight games of 16 ticks for each likely move, from the true board. The policy then moved toward the better moves.

| Arm from `M3000`, seed 961, mean of rounds 250 to 600 | Score against the same rounds without studies |
| --- | --- |
| Weight 64, a purchase route as one more candidate | 63-337, 15.8% |
| Weight 16, no purchase route | 41.0% [37.0, 45.5] |

The first arm had a mistake. The first step of a purchase is often an ordinary move, and that move received the value of the whole forced purchase. Its entropy fell below 0.2 and the run stopped at round 646. The second arm had no such problem and stayed stable, but missed the 53% that was set before it ran, so it stopped too. The cause of its loss is unknown. Each arm has one seed. The code is only in commit `ee14a31`.

## Do other styles beat it?

No. `M3000` played itself with one habit added to the other side, 400 generated maps from both seats. An opponent worth training against would hold it below 47%.

| Habit of the opponent                                     | Score of `M3000`          |
| --------------------------------------------------------- | ------------------------- |
| Attacks enemy land more, or much more                     | 50.1%, 53.0%              |
| Attacks enemy land less, or much less                     | 49.3%, 48.8% [45.8, 51.8] |
| Takes neutral land more, or less                          | 49.8%, 51.0%              |
| Passes more                                               | 50.6%                     |
| Always buys an affordable city                            | 84.1%                     |
| Buys with no known enemy land within 4 steps, or within 8 | 50.6%, 49.1% [47.9, 50.5] |

These habits are small changes to one policy. A trained network with another plan could still find a weakness.

## Is a city worth 40 to 50 troops?

It depends on how far the fight is. At 128 development positions with an affordable city, each choice was forced for the player to move and both sides then played on as usual. Games that ended before the city paid for itself count too.

| Steps from the stack to the nearest enemy land | L20000 gains by buying | `M3000` gains by buying |
| --- | --: | --: |
| 8 or more, 21 positions | +12.5 [3.2, 21.6] | +10.9 [1.8, 20.0] |
| 4 to 7, 43 positions | +1.2 | +4.9 [-4.0, 13.9] |
| 3 or fewer, 64 positions | -18.5 [-25, -12] | -16.7 [-25.0, -8.4] |

For the 11 distant stacks of 40 to 50 troops, buying gained 14.8 points [5.5, 23.6] with L20000. A stack near the enemy is needed in the fight, and buying loses games.

Neither network bought the city by itself at any of these positions. A policy that gives a capture almost no chance never sees how it ends.

### When does buying pay?

A stronger network does not make these purchases useless. In 59 held-out positions where an earlier network had gained by buying, `N12000` won 57.1% after the purchase and 32.0% with its own moves, a gain of 25.1 points [18.8, 31.3]. The positions were chosen for this, so the number says nothing about an average game.

The 128 development positions can also be split by how likely the player was to win. Six networks related to `M3000` played them. Three gave the odds and the other three the gain, so luck cannot appear in both. This split was made after the games.

| Win rate without buying | Enemy 8 or more steps away |             4 to 7 |           3 or fewer |
| ----------------------- | -------------------------: | -----------------: | -------------------: |
| Below 35%               |          +13.6 [0.1, 30.8] | +22.9 [10.6, 34.3] |    +3.1 [-4.6, 10.8] |
| 35% to 65%              |          +17.0 [9.7, 24.8] |  +8.0 [-5.8, 20.8] |  -14.7 [-26.4, -2.0] |
| Above 65%               |         +14.5, 4 positions | -12.8 [-28.2, 0.9] | -37.8 [-53.6, -20.9] |

A city is a chance to come back. For these networks it gives away a lead when the enemy is near.

## Does it win in different ways?

Little evidence says so. In 200 sampled games against L20000, `M3000` won 121. It won 30 before tick 300, took a city in 10 wins and came back from at least 50 ticks behind in 5. The games lasted 489 ticks at the median, 944 at the 90th percentile and 1,381 at most.

These replays are in run `2026-12-30-162355-arena-2a2efef6076d-1b2749b2b1f4`. Ticks count half turns.

| Replay, seat | What to look for |
| --- | --- |
| `arena-2cb68c7d`, 1 | Buys a city at tick 284 and falls to 239 army against 296. Leads 459 to 442 at tick 600 and wins at 651 |
| `arena-7864e964`, 0 | Buys at tick 436 while level, stays about 40 army behind and takes the general at tick 606 |
| `arena-6ec409fd`, 1 | Without a city, trails 285 to 340 at tick 300, leads at 560 and wins at 584 |
| `arena-a6b2b0df`, 1 | A failure. Leads until tick 600, never takes a city, falls behind by tick 900 and loses at 1381 |

## Can winning purchases be taught as lessons?

Not without a cost, at either of two strengths. A search over 1,770 affordable cities in training positions tried the purchase and the policy's own play from the same position. Purchases lost 5.3 points on average. 510 looked at least 10 points better, and on fresh games those gained 29.5 points. 416 gained at least 10 points in both looks and became lessons. This search used the first-round positions, and the clean arm dropped the lessons from Human.exe games. A second search, where nobody owned a city yet, added 48. A share of the restarts then began with such a purchase, and a cross-entropy loss taught its moves (`plans` and `plan_weight`). Each arm trained for 2,000 rounds. The code is only in commit `b68574e`, because the lessons failed.

|  | Strong, first round | Same start without lessons, first round | Gentle, clean |
| --- | --: | --: | --: |
| `plans`, `plan_weight` | 0.5, 4 | 0, 0 | 0.15, 1 |
| Buys a distant city by itself | 16% | 0% | 0% |
| Buys a near city by itself | 5% | 0% | 0% |
| Test score, change from its start | -9.9 [-11.7, -8.0] | +1.4 [-0.4, 3.3] | -2.7 [-4.5, -1.0] |
| Full games against L20000 | 38.9% [36.2, 41.5] | 52.4% [49.7, 55.0] | 49.3% [46.8, 51.8] |

The strong lessons raised purchases of distant cities more than those of near ones, but the network lost much of its fighting strength. The plan asked for 20% of distant cities and a lower end above 45% in full games, and the arm failed both. The gentle lessons changed nothing about purchases. Each arm has one seed. A second seed of the strong arm was cancelled, because passing needed both and the first had failed.

## Does a reward for land, army and cities teach it to buy?

No. Two arms continued `M3000` for 2,000 rounds with restarts and seed 941. One had `shaping=1`, which pays for a lead in land, army and cities during the game and takes the payment back at the end, so the best play stays the same. The rule, written before the runs, asked for purchases at 10% of distant cities and at twice the rate of near ones.

|                                        |        `shaping=1` |        `shaping=0` |
| -------------------------------------- | -----------------: | -----------------: |
| Buys a distant city by itself          |                 0% |                 0% |
| Test score, `M3000` scores 64.5%       |              65.1% |              65.3% |
| Full games against L20000, 1,200 games | 50.7% [48.0, 53.4] | 51.0% [48.4, 53.7] |
| Cities bought per sampled game         |               0.04 |               0.05 |

The test scores differ by -0.2 points [-1.9, 1.4]. A reward for owning a city cannot help a policy that never tries one. On the same maps `M3000` had scored 57.6%, so 2,000 more rounds with restarts lost full-game strength in both arms, as they did before. This is one seed at one strength of the reward.

## Can training try the purchase itself?

Not in two short tries. The policy takes a nearby city in 0.5% of games, so ordinary games hold almost no purchases to learn from. The setting `explore` gave a learner who could pay for a city a small chance per tick to walk to the nearest one and buy it. The gradient then judged those moves by what followed. Half of the restarts began just before one of 393 purchases that had won in short games. Both runs started from `N12000` with seed 971. They were planned for 1,500 rounds. The code is only in commit `1ca3563`, because the tries failed.

| Run | Rounds | Chance of the purchase under the policy | What happened |
| --- | --: | --- | --- |
| `fbb235d5aeb2d2cc`, `explore=0.01` | 133 | fell from 0.6% to 0.03% | The entropy rose from 0.36 to 0.6, and the guard stopped it |
| `b725dad44125a2a4`, `explore=0.003` | 369 | 0.6% to 1.0% on average, without a trend | Stable, but stopped by a rule written before the run |

The first run pushed 500 to 800 explored moves per round down at full weight, although the policy never plays them. That shook the rest of the network. The second run learned only from explored moves that turned out better than expected. About 20% did.

The critic explains part of this. On average it saw a capture as a loss of 9 points of win rate. The same 59 held-out positions show that it misses good purchases. There `N12000` wins 57.1% after buying and 32.0% with its own moves, while its critic gives both 48% at the start.

| Ticks after the start | Critic, buying minus own moves | Real difference at the end |
| --------------------: | -----------------------------: | -------------------------: |
|                    10 |               -3.2 [-6.9, 0.4] |                            |
|                    25 |               -0.5 [-4.4, 3.4] |                            |
|                    50 |               +2.6 [-2.0, 6.9] |                            |
|                   100 |               +6.4 [1.5, 11.3] |         +25.1 [18.8, 31.3] |

With `lambda=0.90` most of the credit for a move comes from the critic within about ten ticks, so a good purchase looks like a small mistake. A next try should judge a purchase by the result of the game. It should also offer purchases only where they pay, such as a distant enemy or a losing position.

These positions were chosen because buying had paid, so they show the error on good purchases, not on all of them.

## Can the search offer the city?

Yes, and it wins games. The policy never proposes a purchase, so the rollouts never compared one. With `purchases=true` the search tries one more candidate, which sends the largest stack to the nearest city within reach if it can pay the price. The rollouts still decide, and nothing forces a capture.

Both sides searched with 64 games per move, 16 ticks deep, so the extra candidate shares the same number of games. The latency was not measured separately. Each row uses new maps.

| Match | Wins, losses, draws | Score |
| --- | --: | --- |
| Candidate of the first round, with against without, 100 pairs | 118-81-1 | 59.3% [52.5, 65.8] |
| `M3000`, with against without, 100 pairs | 111-88-1 | 55.8% [49.5, 62.0] |
| `M3000`, with against without, 200 pairs | 229-171-0 | 57.3% [52.5, 62.0] |
| `M3000` with purchases against L20000 with the usual search, 100 pairs | 122-77-1 | 61.3% [54.0, 68.5] |

The rule asked for a lower end above 50%. The second test missed it by half a point, so a third with twice the maps was planned to stand alone, without further looks. The third passed.

This does not show that the wins come from cities. In 24 recorded games of the first-round candidate, the side with purchases bought a city in only five and won two of those. The runs are in `2026-12-30-144245-arena-3c9cd083c85b-rollout-3c9cd083c85b-rollout`: `arena-cd60c68c` buys at tick 224 and `arena-d25185ce` at 236. The setting stays off by default until it has been timed under the live deadline.

## Can Shuai predict its opponent?

It can recognize a policy, but this did not lead to more wins. L20000's own moves gave a mean log loss of 1.49 on the moves of other Shuai networks. A fixed mixture of five networks gave 0.91, and a mixture that shifts its weights with each seen move gained only 0.005 more [-0.016, 0.025] on a network left out of it. These numbers use the mover's true view, so a real player under fog would do worse.

A search that knew the opponent's true policy changed 8.7% of its choices at 196 positions. The effect on wins was +0.00 points per decision [-0.13, 0.12]. The same test could not see the known gain of search over the policy, so it does not rule out a small effect.

## What happened on the ladder?

The existing bot, `rollout:L20000`, played ten public 1v1 games, all against one player, and won one. It missed no deadline and bought no city. The opponent owned a city in seven of its nine wins. In `pYVg0srvf` the opponent bought at tick 128, stayed behind in army for 217 ticks and won at 397. One opponent says nothing about a rating. No game went into training or selection.

Over all its games of that day L20000 won 16 and lost 29 against this player. `rollout[purchases=true]:M3000` then played it ten times and won six, with decisions of at most 314 ms and no missed deadline. Ten games cannot show an improvement.

The rest of that session is invalid. A training run started on the same computer after the tenth game. The bot then skipped 32% of the ticks, missed 63 deadlines and lost 21 of 22 games. Training beside a live game needs the limits [below](#how-much-time-may-a-live-decision-take).

`rollout[purchases=true]:N21000` played alone on December 31 for almost two hours. It won 13 and lost 7, or 65% [43, 82]. It missed no deadline, took at most 309 ms for a decision and skipped 0.3% of the ticks.

| Opponent    | Wins, losses |
| ----------- | -----------: |
| Pipe Dreams |          5-6 |
| FuzzyWuzzy  |          4-0 |
| lillia      |          4-0 |
| zjxapdsat   |          0-1 |

The seventh loss is `k827_au5T`. The bot had rated its chances at about 2% since tick 516, but the opponent had not finished by tick 2,345. The session was over its time, so the bot surrendered. The account stood at rank 20 with 80.2 stars, after 22 at the end of the invalid session and 15 before it. The opponents differ from those of the earlier sessions, so this does not show that `N21000` is stronger on the ladder.

In the afternoon and evening `N21000` played beside a training run and won 14 of 16 games, or 88% [64, 97]. It missed no deadline and skipped 1.2% of the ticks. The account rose to rank 14 with 84.2 stars. Six of the seven opponents were new, so this cannot be compared with the morning.

The waits grew from a few minutes to more than an hour. The bot now logs the ladder every minute while it waits. During the waits after 20:20 the server reported 9 to 18 active 1v1 players, and the best one to watch usually had 33 to 76 stars. The opponent that ended a wait of 19 minutes had 65. The game says that it looks for a player of similar skill, so the long waits fit a lack of close opponents. They do not rule out other limits of the server.

`N53000` then played beside the next training run and won 12 of 18 games, or 67% [44, 84]. It missed no deadline and skipped 0.4% of the ticks. The longest wait was about 22 minutes. The last rank it logged was 14, with 86.1 stars.

| Opponent           | Stars      | Wins, losses |
| ------------------ | ---------- | -----------: |
| `gto of generaIs`  | 102 to 105 |          3-3 |
| `z@@@@@@c`         | 89 to 90   |          2-2 |
| `;';''';;`         | 35         |          1-1 |
| Five other players | 26 to 66   |          6-0 |

Five of the six losses were to the two opponents rated at or above the bot. One of the wins ended after six turns. The afternoon games had other opponents, so the lower win rate does not show that `N53000` is weaker on the ladder than `N21000`.

In one of the 19 finished games of the morning the bot moved a stack back and forth ten times, and it won that game. Purchases are unknown. The public replay files now refuse all downloads, and the bot does not record cities itself.

## How much time may a live decision take?

About 300 ms, and the bot now finds the limit itself. A tick lasts 500 ms and a message to generals.io and back takes about 195 ms. A move that arrives late costs a whole turn.

In the evening of December 31 the bot played while a training run used the card. Its network ran on the graphics unit of the processor, with eight threads on cores 12 to 19. Decisions took up to 344 ms and the first session skipped 5.6% of the ticks. A test in a local room had shown no problem, because a local room has no delay. With `deadline=200` instead of 240 the bot skipped about 0.4%.

Less time costs little. Eight times as many short games raised the gain of a decision only from 4.41 to 4.62 points in a thousand, on 2,159 positions.

Each late move now takes 20 ms off the deadline, down to 80 ms. Each decision in time gives 0.1 ms back, up to the setting. A local room behind a proxy that delays every message showed the effect. With a round trip of 320 ms, seven moves were late while the deadline fell from 240 to 105 ms. After that the bot skipped one of 40 ticks. Each start of the program begins again at the setting.
