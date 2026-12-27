# Search under a deadline

[Research index](README.md) | [Fog and memory](belief.md) | [Latency](performance.md)

A speed-1 tick lasts 500 ms. Start with a legal policy move, improve it while time allows and leave room to send it. A search that arrives one tick late solves the wrong position.

## Does a larger budget buy a better move?

**Open.** Freeze the weights, opening, candidate moves and opponent pool. Compare no search, then the same selector with 100, 200 and 400 ms ceilings. Use the same maps and swap seats. Check actual elapsed time and completed simulations. A larger ceiling can leave the work unchanged if a second batch never fits.

The [V4800 comparison](../experiments/2026-12-27-latent-economy.md) found a gain against itself with exact rules. Against Human.exe, both versions won 25 of 40 games. Those scores leave room for a smaller effect.

Log how often search changes the first choice. At those positions, replay both moves with fresh continuations. Keep the samples used to choose a move separate from the samples used to judge it. Otherwise a lucky rollout can win both comparisons.

The [fresh rollout comparison](../experiments/2026-12-27-search-controls.md#did-exact-rollouts-help-on-new-maps) confirmed the internal gain. Compare budgets and opponents next.

## Which positions deserve more time?

**Open.** Compare a fixed budget with spending more on close choices, conflicting samples or an imminent attack. Use the gap between the top moves and the spread across possible boards. A high-confidence policy can still miss a threat, so audit some skipped searches. Compare equal total inference time over a game and enforce the same per-tick ceiling.

Record when extra work changes an order, whether that helps in independent continuations and how often a fast fallback is needed. Compare against simply using a larger network once. See [training versus search](../experiments/2026-12-26-search.md) for an earlier model-size comparison.

## How should we divide a batch?

**Open.** In a rollout, force one move, let a policy play both sides for a few ticks, then ask the critic for the chance of winning. The simulator applies the rules. Each policy sees its own view. Try each candidate in the same sampled worlds so one move does not get easier maps.

Compare three ways to spend the same time.

- Give each candidate the same number of continuations. A single large batch has little coordination cost.
- Drop weak candidates after a first batch and spend the rest on the finalists. Check how often a fresh batch reverses an early elimination.
- Let a shallow Monte Carlo tree search (MCTS) choose several follow-up moves too. Use the same rollout from its leaves. For example, gathering may only pay if the next choice is to intercept instead of expanding.

The [rollout implementation](../../crates/shuai-train/src/rollout/mod.rs) supports phases. The frozen live run used one. Record the settings actually played. Compare against the best simple allocation before adding tree depth.

## Can a tree handle fog and simultaneous moves?

**Open.** At the root draw a plausible board from the [belief](belief.md). Select our move from shared visit counts, policy probabilities and estimated values. Draw the opponent's order from its own observation before revealing our order. Apply both, reveal the next observation and repeat. Back up values from one consistent player's perspective.

Share our choices across worlds with the same observable history. Split when a scout reveals different information. A search that takes the safe path only in worlds where an invisible army blocks the other path has leaked the answer. Test two such worlds with identical player histories.

Use policy probabilities to give promising moves an early visit and an exploration bonus to revisit under-sampled moves (PUCT). Compare with Gumbel sampling of distinct candidates and staged elimination. For a batch, mark pending visits so workers explore different leaves. Remove these temporary penalties even on cancellation. Measure duplicate selections and useful updates before tuning the batch size.

## Can we keep work across ticks?

**Open.** Match the executed order and what became visible to a child. Discard impossible worlds, reweight survivors and draw replacements. Encode the fresh observation at the root. Test retaining counts, discounting them and starting over. Old values may depend on a threat that is no longer possible.

A new defender on the planned route can invalidate a whole [gather and strike](strategy.md). A distant one-army change rarely does. Compare route-specific checks with a threshold on the distance between predicted and observed features. Measure missed ambushes and unnecessary resets. The tree and the server queue have separate lifetimes.

## Should the network simulate the future?

**Parked.** In latent MCTS an encoder turns the player's history into features. A learned transition predicts the next features given moves. A policy proposes actions and a value head scores a leaf without playing to the end. This avoids running the rules inside the tree, but a small error can change which branch wins.

On V4800, latent search won 94 games and lost 106 against the same network alone. [Move comparisons](../experiments/2026-12-27-latent-economy.md) show why tile accuracy is a poor gate. Reopen when predicted differences between actions at depth four correlate above 0.3 with the critic after five real ticks on held-out positions. Even then, require a paired match. Try the [diagnostics](representation.md) before spending more time on the tree.

The [three-layer test](../experiments/2026-12-27-search-controls.md#did-deeper-dynamics-distinguish-moves) missed the threshold. Increasing depth alone has no support from that comparison.

## Should we keep a beam of plans?

**Parked.** A beam keeps a small set of promising paths at each depth. It can rank routes cheaply using travel time, a learned prior and a static score. It can also prune the only defensive move before seeing the threat. Two [hybrid rewrites](../experiments/2026-12-26-hybrid-variants.md) lost ground on a fixed panel. Revisit if the best move is often absent from the shortlist. Measure candidate recall before changing the evaluator.

An alternative is to learn the relative weights of policy, travel time and strategic scores by perturbing them and selecting winners in paired self-play. Compare those weights with the defaults on unseen opponents. Hold the network and opening fixed. If the search repeatedly beats only its own style, inspect the opponent model before tuning scores again.
