# Which parts of V4800 are worth scaling?

Keep exact rollouts as the search baseline. They beat the same policy on new development maps. We still need to learn whether spending more time improves them and whether the gain transfers to other opponents. Leave auxiliary economy training off by default and keep latent search parked.

These follow-ups to the [latent economy study](2026-12-27-latent-economy.md) used models descended from imitation. The local Socket.IO games used generated maps. Both facts limit the claim to development. See the [formal protocol](../evaluation.md#test-a-frozen-candidate).

## What did the policy do without search?

The V4800 policy with the opening planner (`planned:`) beat Human.exe `8e41f13` in 117 games and lost 83, with no draws or invalid games. All 100 pairs passed audit with both seats present. The observed 58.5% exceeds the preset 55% target. The 95% interval spans 51.5% to 65.5%, so the experiment does not establish that the underlying rate exceeds 55%.

The runner used `scripts/duels` with 100 pairs starting at seed 3760000000 and eight local jobs. Resample 100 whole map pairs with replacement 10,000 times and take the central 95% of win rates. Do not combine these games with the earlier 40 or compare them as a paired search test.

## Did exact rollouts help on new maps?

Yes against the same network. The search won 134 games and lost 66 with no draws. The preselected score was wins minus losses divided by the square root of decisive games. It reached 4.8 against a cutoff of 2. This is a screening rule, not a paired confidence interval.

Both sides used the same V4800 export without learned dynamics. The search drew possible boards from the player's observations. It compared up to four moves in one phase with at least 64 games per decision and a depth of 16 ticks. This was an offline work budget. It does not measure a live deadline or the benefit of a second tree level.

```sh
base='takes_advice=false,follows_advice=false,plans=0'
cargo run --release -p shuai-train -- rollout "$weights" 8100000 100 \
    "$base,phases=1,candidates=4,least=0.03,games=64,depth=16" "$base,games=0"
```

The SHA-256 of `V-still.safetensors` for both tests was `d965028b88aae9d3c0a160313a6e84385b0301b8c4942d753d320e6cfd527da9`.

## Did predicting resources alone improve play?

Both policies started from the same E500 trunk, which had already learned to forecast resources. The starting tensors matched the E500 export without dynamics except for columns 94 and 95 of the answer matrix (zero-based). Each seed ran PPO for 1,000 rounds without dynamics. This tests whether to keep the lesson during further training. Its effect from random initialization remains unknown. The two arms used the same opponent pool, no shaping, a learning rate of 0.0001, lambda 0.90 and 25% sample retention. The economy loss weight was 1 or 0. The arena used the opening planner on both sides.

| Seed | Arena seed | Wins with economy | Losses | Draws | Seconds with / without |
| ---- | ---------- | ----------------: | -----: | ----: | ---------------------: |
| 201  | 1301000    |               290 |    310 |     0 |              815 / 814 |
| 202  | 1302000    |               303 |    296 |     1 |              812 / 814 |

Together the economy arm scored 593 wins, 606 losses and one draw. The same screening score was -0.4. Training time was nearly equal. Only two training seeds were tested. The forecasts can still help diagnose behavior. Revisit the training loss if a new target improves choices on positions where land and safety conflict.

## Did deeper dynamics distinguish moves?

No. Both variants added fresh dynamics layers to the V4800 policy and trained for 800 rounds with seed 211, the same loss and no league guests. This comparison leaves sparse transitions and action-ranking losses untested. All six training logs in these two experiments reported zero `first_kl` throughout. The ranking probe used 16 games starting at seed 7400000. For each position, subtract the policy favorite's score from each alternative. Compare imagined win probabilities at depth four with the mean of two critic estimates after five exact ticks.

| Layers | Positions | Seconds per round | Correlation |
| -----: | --------: | ----------------: | ----------: |
|      1 |       338 |              1.16 |      -0.029 |
|      3 |       328 |              1.27 |       0.033 |

Neither reached the preset 0.3 threshold. Different positions entered the two samples, so the small gap does not establish an effect of depth. Test [action-sensitive losses](../ideas/representation.md#would-learning-only-changes-help) on fixed positions before another search run.
