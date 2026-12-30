# Experiments

Start with the question you want to answer. The [evaluation protocol](../evaluation.md) defines a valid match. [Decisions](../decisions.md) explains the choices still in use.

| Question | Evidence |
| --- | --- |
| Can restarts from midgames teach recovery and investment? When is a city worth its price? | [Restarts, averaged networks, purchase lessons and purchases in the search](2026-12-30-recoverable-starts.md) |
| Does Shuai miss cities or take too long to finish? | [L20000 self-play and Alpine Army custom games](2026-12-30-play.md) |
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
| Can OpenVINO replace our own forward pass? How much can a faster host save in training? | [One runtime for processors](2026-12-30-one-runtime.md) |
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

## What remains of the old runs

The working files of the experiments before 2026-12-30 were deleted. Their models, game results and training curves are in the [data folder](../architecture.md#data). The other commands and queries in these records show how a result was measured. Some need files that no longer exist.

## Record a decision

Use `YYYY-MM-DD-topic.md` for a result that changes a choice or rules out a tempting approach. Give the question, comparison, result and decision. Link the query, command or small output beside the claim. Use a matching directory only when needed. Name each model by its [pinned name](../models.md#name-a-model) or digest and each match by its run ID, so that nobody needs your working files.

Add a question to this index. Update the [related idea](../ideas/README.md#how-to-maintain-the-index) with the conclusion, its limits and a link here. Include failed approaches when the result changes what to try next. When new evidence changes an answer, link the records and preserve the original conditions and measurements. A missing artifact limits what others can verify. Label such results as reported.
