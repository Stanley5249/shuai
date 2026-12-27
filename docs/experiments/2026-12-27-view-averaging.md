# Does averaging several views improve the same policy?

Keep a single view as the control. Asking the same network to play a position in several orientations and placements helped one checkpoint. The gain did not repeat on its successor.

## What changed?

[Frame::symmetries](../../crates/shuai-net/src/frame.rs) can rotate, reflect or shift a small board inside the input. The [bot](../../crates/shuai-net/src/bot.rs) maps the answers back to the original move coordinates and combines them. On a board outside the fast path it uses a single frame. Check how many views actually ran.

These are reported development results from the December 27 latent economy run. Each row compares the requested view count with one view of the same weights. The times are means from the arena, not live deadlines.

| Checkpoint | Views | Wins | Losses | Mean ms per move | Single view ms |
| ---------- | ----: | ---: | -----: | ---------------: | -------------: |
| M1950      |     6 |  109 |     91 |            21.20 |           4.00 |
| M1950      |    12 |  107 |     93 |            43.07 |           3.99 |
| M1950      |    24 |  125 |     75 |            90.90 |           3.92 |
| P500       |    24 |   49 |     51 |            71.66 |           3.11 |

The run log recorded the scores and timing summaries in `duels.csv`. The runner disabled replay output and did not record the map list in that table. The aggregate cannot establish the uncertainty across map pairs. These checkpoints also predate the [league fix](2026-12-27-latent-economy.md#which-bug-held-the-league-back).

## Could averaging weights replace the extra work?

Averaging the last five snapshots of M won 165 games and lost 135 against M1950. Averaging thirteen won 144 and lost 156. P500 continued from M1950 for 500 rounds with a decreasing learning rate. It beat M1950 by 165 to 135 with one view each. Training time and the schedule both changed, so this does not isolate the effect of the learning rate.

## Repeat the comparison

With a local checkpoint in `weights`, choose an unused development seed and run the same map pairs for each view count. This example is a new comparison, not a reconstruction of the original map list.

```sh
cargo run --release --example arena -- "planned[views=24]:$weights" "planned:$weights" 200 --seed "$seed"
```

Keep per-game scores and count how often the chosen move changes. Repeat on an independently trained checkpoint. Compare against spending the same time on [rollouts](../ideas/search.md#how-should-we-divide-a-batch) before adding inference cost to live games.
