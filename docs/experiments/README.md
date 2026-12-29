# Experiments

Start with the question you want to answer. The [evaluation protocol](../evaluation.md) defines a valid match. [Decisions](../decisions.md) explains the choices still in use.

| Question | Evidence |
| --- | --- |
| Can V4800 learn to recover, take cities and find its way? Which rules cost games? | [A longer run, a defense check that lost games, forced captures and a route test](2026-12-29-strategy.md) |
| Can V4800 win from behind? | [Checkpoint results and limits of the city count](2026-12-29-v4800.md) |
| What would one state per tile cost? | [N300d timings and a compute estimate](2026-12-29-geovit.md#what-would-one-state-per-tile-cost) |
| What lets Shuai learn from random weights, and which search change helps? | [Close starts, rewards, gates and eight views](2026-12-29-from-scratch.md) |
| Should GeoViT r400 replace V4800? | [Live losses and paired games](2026-12-29-geovit.md) |
| Can the network distinguish tied attacks by seat? | [Seat inputs, historical replay checks and swap outcomes](2026-12-28-readiness.md) |
| Should Shuai defend or trade generals? | [Forced swaps and a defense puzzle](2026-12-28-general-swap.md) |
| Do later checkpoints beat older opponents? | [Historical league](2026-12-26-league.md) |
| Can we separate hidden general prediction from recall? | [Fixed views and matrix gradients](2026-12-26-belief.md) |
| What changed when training moved to TT? | [Device and host time](2026-12-26-throughput.md) |
| Can we trust the two-model arena? | [Invalid wins and the slot check](2026-12-26-throughput.md#why-did-one-model-win-every-game) |
| Can PPO self-play make the network stronger? | [Warm start, critic and gradient tests](2026-12-26-ppo.md) |
| Why did PPO stop improving, and why does Human.exe still win? | [Imitation, land and army size](2026-12-27-imitation.md) |
| Does playing moves forward on the card help? | [Rollout search](2026-12-27-rollout-search.md) |
| Does a larger search budget choose better moves? | [Budgets, trees and beliefs on fixed positions](2026-12-27-search-budget.md) |
| Can the search run without a Tenstorrent card? | [OpenVINO on an Intel GPU and processor](2026-12-28-openvino-search.md) |
| Can a small network learn the economy and dynamics, and does latent search help? | [Lessons, league and live games](2026-12-27-latent-economy.md) |
| Did more training or more search help? | [Paired development games](2026-12-26-search.md) |
| Did rewriting the hybrid search help? | [Three variants on one panel](2026-12-26-hybrid-variants.md) |
| Did clipping, discount or prior changes help? | [Training schedules](2026-12-26-search.md#were-the-training-runs-comparable) |
| Does Shuai attack after finding the general? How often does it split an army? | [Self-play queries](2026-12-26-self-play.md) |
| Are gradients small? Can Shuai locate an unseen general? | [Training metrics](2026-12-26-self-play.md#what-can-the-gradients-tell-us) and [hidden positions](2026-12-26-spatial-symmetry.md#does-averaging-help) |
| Does averaging views buy strength on different checkpoints? | [View and weight averaging](2026-12-27-view-averaging.md) |
| Does the same position get the same move after rotation or translation? | [Spatial symmetry](2026-12-26-spatial-symmetry.md) |

See [V4800 follow-up controls](2026-12-27-search-controls.md) for the 200-game live check, exact rollouts, economy-only training and deeper dynamics.

## Reproduce the December 26 measurements

The date identifies the review of several runs. The v2 experiments used a separate build from the ladder runner. The commands below extract v2 into a temporary directory so they work without switching branches. Run them from the repository root in Bash. Set `runs` to the local archive or a verified copy.

```sh
export runs="${XDG_DATA_HOME:-$HOME/.local/share}/shuai/experiments/2026-12-26"
export docs="$PWD/docs/experiments"
export out="$(mktemp -d)"
(cd "$runs" && sha256sum -c --quiet "$docs/2026-12-26-self-play/SHA256SUMS")
tar -xzf "$runs/0826689.tar.gz" -C "$out"
```

The [checksums](2026-12-26-self-play/SHA256SUMS) identify the source archive, run metadata and selected weights. The archive's own `SHA256SUMS` also covers individual Parquet files. The source comes from `git archive 0826689`. Git alone cannot recover the training data. Keep the original run directory with its `rec/run.json`, published rounds, snapshots and optimizer state. A snapshot supports inference. Resuming requires the matching state and [original budget](../evaluation.md#continuing-training).

## Record a decision

Use `YYYY-MM-DD-topic.md` for a result that changes a choice or rules out a tempting approach. Give the question, comparison, result and decision. Link the query, command or small output beside the claim. Use a matching directory only when needed. Keep weights, replays and raw traces outside Git.

Add a question to this index. Update the [related idea](../ideas/README.md#how-to-maintain-the-index) with the conclusion, its limits and a link here. Include failed approaches when the result changes what to try next. When new evidence changes an answer, link the records and preserve the original conditions and measurements. A missing artifact limits what others can verify. Label such results as reported.
