# What lets Shuai learn from random weights?

Start the generals close together on full-size maps and reward changes in land and army. A 600-round run of that recipe takes about 10 minutes and learns to finish 94% to 95% of its games at the full distance. Results alone can also teach the network, but only if the distance grows when games end with a winner.

## Which part made the difference?

Every run used the same tiny GeoViT, 256 tables, 64 ticks per round, 600 rounds and the training split of the replay maps. No run saw the hand-written strategy, a planned opening, human games or a search. The rows differ in the settings that they name. Entropy fell to a tenth of its start, or from 0.01 to 0.002 in the first row.

The last two columns count games with a winner in the last 50 rounds, and 128 games on 64 unseen replay maps with both seats. Those games draw moves with a sharpness of 4, as in training.

| Run | Generals start | Reward | Entropy | Seed | Games decided | Against round 300 of the same run |
| --- | --- | --- | --: | --: | --: | --- |
| `dist_win` | Close, timed | Result | 0.01 | 731 | 0.0% |  |
| `dist_win_ent` | Close, timed | Result | 0.05 | 731 | 0.0% |  |
| `gate_win` | Close, gated | Result | 0.05 | 731 | 92.5% | 112-3-13 |
| `dist_shape_ent` | Close, timed | Result, land and army | 0.05 | 731 | 95.4% | 107-3-18 |
| `dist_shape_ent_s2` | Close, timed | Result, land and army | 0.05 | 732 | 94.1% | 110-4-14 |
| `gate_win_s2` | Close, gated | Result | 0.05 | 732 | 86.9% | 82-2-44 |
| `gate_shape` | Close, gated | Result, land and army | 0.05 | 731 | 93.7% |  |
| `full_win_ent` | Where the map puts them | Result | 0.05 | 731 | 0.6% |  |
| `full_shape_ent` | Where the map puts them | Result, land and army | 0.05 | 731 | 0.0% |  |
| `full_shape_ent_s2` | Where the map puts them | Result, land and army | 0.05 | 732 | 0.0% |  |

Head to head on the same unseen maps, the final networks scored as follows. The interval covers the win rate and resamples whole map pairs. Draws count against the win rate.

| First               | Second              | Wins, losses, draws | 95% interval |
| ------------------- | ------------------- | ------------------- | ------------ |
| `dist_shape_ent`    | `full_shape_ent`    | 106-0-22            | 75% to 90%   |
| `dist_shape_ent_s2` | `full_shape_ent_s2` | 114-0-14            | 83% to 95%   |
| `dist_shape_ent`    | `full_win_ent`      | 93-3-32             | 64% to 81%   |
| `gate_win`          | `full_win_ent`      | 74-2-52             | 48% to 67%   |
| `gate_win_s2`       | `full_shape_ent_s2` | 99-0-29             | 70% to 84%   |
| `gate_win`          | `dist_shape_ent`    | 49-77-2             | 30% to 47%   |
| `gate_shape`        | `dist_shape_ent`    | 40-85-3             | 23% to 39%   |
| `dist_shape_ent`    | r1400               | 9-119-0             | 3% to 12%    |
| `dist_shape_ent_s2` | r1400               | 4-124-0             | 1% to 6%     |
| `gate_win`          | r1400               | 3-125-0             | 0% to 6%     |

The close starts are necessary at this length. Without them, both rewards gave fewer than one decided game in a hundred, and the network lost nearly every decided game against one that had them.

## Why did two runs stop fighting?

`dist_win_ent` decided 91% of its games at round 200 and none after round 400. The share of passes rose from 6% to 99% in between, and entropy fell to 0.01. `dist_win` did the same from round 100. The network at round 250 beat the one at round 600 by 50-11 with 3 draws on starts 2 to 6 steps apart, so the run lost skill that it had.

A likely cause is that, with the result as the only reward, a player that keeps its army at home rarely loses, and a draw costs nothing. Once both seats wait, no game teaches anything, but the timed schedule still moves the generals apart. A larger entropy bonus delayed this by about 200 rounds. Two changes prevented it.

- The gate keeps the distance until 75% of recent games have a winner. `gate_win` dropped to 27% decided games when it reached the fourth distance at round 250, stayed there for about 150 rounds and recovered. It never had to step back.
- Land and army give a reward to the player that expands, even in a game that ends in a draw.

With the land reward the gate made the network weaker. Use it for runs that reward only the result.

## Should a timeout count as a zero?

No. Two more runs repeated `dist_shape_ent` and scored a timeout as a finished game worth nothing. The default leaves the last step before a timeout out of the loss, and earlier steps use the critic's estimate there.

| Default | Timeout as zero | Seeds | Wins, losses, draws of the default | 95% interval |
| --- | --- | --- | --- | --- |
| `dist_shape_ent` | `dist_shape_ent_zero` | 731, 731 | 81-44-3 |  |
| `dist_shape_ent_s2` | `dist_shape_ent_zero_s2` | 732, 732 | 107-15-6 | 77% to 91% |
| `dist_shape_ent` | `dist_shape_ent_zero_s2` | 731, 732 | 104-15-9 | 73% to 88% |
| `dist_shape_ent_s2` | `dist_shape_ent_zero` | 732, 731 | 60-67-1 |  |

The default won with both matched seeds. The last row shows how much two seeds can differ, so one pair of runs cannot settle a small effect. With close starts only about 6% of the last games reach the limit. Without them nearly all do, and neither rule produces a winner to learn from.

## Why did earlier evaluations show nothing?

The arena plays the favorite move. A young network's favorite moves form loops, so earlier trials of these settings ended 0-0 with 64 draws. Round 250 and round 50 of `dist_win_ent` drew all 64 games at 6 to 13 steps with favorite moves, but 55-0 with 9 draws when both drew their moves. Judge young networks with `raw[sharpness=4]:`. V4800 does not need this.

## Does search still help V4800?

Both sides searched with V4800 and 64 games per decision, on 60 generated maps with both seats. There was no deadline.

| Change | Wins, losses | Score | 95% interval over maps |
| --- | --- | --: | --- |
| Average the belief and the policy over eight views | 73-47 | 61% | 52% to 69% |
| Keep half of the worlds from the last turn | 48-72 | 40% | 31% to 49% |

Keep the eight views. An earlier trial of 16 maps gave 18-14 in the same direction. At the 500 ms clock, one game with eight views on the N300d made 138 decisions without a skipped turn or a missed deadline. The slowest took 129 ms, and 95% took at most 116 ms. `rollout:` now uses eight views in live games.

The code that kept worlds is gone from the current version, and revision `cb06801` has it. A likely cause is that kept worlds repeat old guesses about the enemy instead of drawing from the newest belief. We did not test this.

## What do these results leave open?

- The networks are still far below r1400, which is far below V4800. Ten minutes says nothing about the strength after a week.
- The two collapses and `gate_shape` ran with one seed. The order of `gate_shape` and `dist_shape_ent` needs a second one.
- The land reward is hand-made knowledge. It cancels over a finished game, but not at a turn limit.
- The runs used a tiny network. A larger one may need another schedule.

## Reproduce

The archive `2026-12-29-bounty` holds the scripts, settings, snapshots, recordings and evaluation logs. `run_p11_*.sh` start the runs, `eval_sampled.sh` plays the matches and `run_device.sh` compares the searches. Query the recordings with [audit.sql](2026-12-29-from-scratch/audit.sql).
