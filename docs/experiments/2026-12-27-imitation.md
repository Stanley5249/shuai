# Why did PPO stop improving, and what got it going again?

More PPO from round 1,400 (R1400) of the December 26 run gave no measurable gain. Imitating the hand-written strategy first, then running PPO again, did. After eight minutes of imitation and two more minutes of PPO, the policy beat R1400 by 75 to 25 and tied the strategy 50 to 50. R1400 itself scored 45 to 155 against the strategy.

All policies use the small shape with 1.07M parameters. Scores are wins and losses with the most likely move after the planned opening, on generated development maps.

## What was wrong with R1400?

It did not grow. It won one of ten live games against Human.exe, and by turn 150 the policy held 37 tiles against 58. Games against the strategy show the same gap. Each cell is the mean land of 64 games.

| Policy                  | Turn 100 | Turn 150 | Turn 200 |
| ----------------------- | -------: | -------: | -------: |
| R1400                   |     38.5 |     48.3 |     52.1 |
| After imitation         |     41.8 |     56.0 |     66.6 |
| The strategy, both ways |     41.9 |     54.6 |     67.1 |

In self-play, two policies that both neglect land never punish each other for it.

## What did more PPO do?

Both runs started from R1400 at a constant rate of 3e-5. Scores are against R1400 over 100 games.

| Run                                              | Rounds |   Score |
| ------------------------------------------------ | -----: | ------: |
| Old reward, all decisions                        |    300 | 50 / 50 |
| New reward, a quarter of decisions, 30% strategy |    250 | 44 / 56 |

The new reward takes the shaping back when a game ends. Before that, a win with a large lead paid more than a quick win. This comparison does not show that the new reward is better. It is kept because only then does shaping leave the best play unchanged.

Mixing imitation into PPO at a rate of 1e-4 made things worse. The policy fell to 7% against the strategy with sampled moves and stayed there for 190 rounds.

## What did imitation do?

The strategy played both seats in 80% of the games and one seat in the rest, and the policy learned from all of its moves at a rate of 2e-4. The mean chance that the policy gave the strategy's move rose from 0.28 to 0.50. Play alone got weaker, 28 to 72 against R1400, but the land in the table above matches the strategy.

PPO then started from those weights with 30% of the games against the strategy. The share of these that the policy won with sampled moves rose from 13% to 43% in 210 rounds. R1400 stood at 14%.

By round 550, PPO beat R1400 by 81 to 19 and the strategy by 68 to 32.

## Did it help against Human.exe?

No. These are development games on seeds from 3300000000, with no network trained on them. Some runs stopped early, so they are not formal results.

| Bot                             | Wins | Games |
| ------------------------------- | ---: | ----: |
| R1400, most likely move         |    1 |    10 |
| Strategy with R1400             |    5 |    10 |
| PPO round 300, most likely move |    1 |     5 |
| Strategy with PPO round 550     |    2 |    20 |

Ten games are too few to trust the 5 to 5 result.

In several losses the strategy led in land and army and still lost its general. In the second game on seed 3300000002 it held 268 army on 96 tiles against 217 on 62. Its largest stack outside the general was 36. Human.exe walked a stack of 80 to 90 to the general. Our side had not seen the enemy general in that game.

Neither the policy nor the strategy gathers that much army into one stack, so self-play rarely punishes a spread army.

## Can the strategy give more varied opponents?

`Style` scales how long the strategy grows, how much army it wants before an attack, how much stays at home, and how far away it reacts to an approaching army. It can also commit to one long gathering per round. Scores are against the default strategy with the same network, over 100 games.

| Style                           |   Score |
| ------------------------------- | ------: |
| `reach=0.5`                     | 31 / 69 |
| `growth=1.6,watch=14`           | 63 / 37 |
| `growth=1.6,watch=14,strike=12` | 69 / 31 |
| `growth=1.6,watch=14,strike=30` | 54 / 46 |
| `watch=14,strike=35`            | 60 / 40 |

PPO round 1,600 still beat every style that was tried. The closest was `watch=20,strike=30,caution=2` at 57 to 43. PPO now draws a random style for each rival. Only an 82-round speed check has used this, so its effect on strength is unknown.

## Decision

Start PPO from imitation, and train against random styles. Watch land at turns 100, 150 and 200 along with the score, because land at turn 200 fell from 70 to about 50 during PPO. Beating the strategy does not predict the result against Human.exe.

The logs, settings and binaries are in the local archive under `2026-12-27-reward`, `2026-12-27-long`, `2026-12-27-teach` and `2026-12-27-distill`. The live games are under `evaluation/2026-12-27`.
