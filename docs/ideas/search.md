# Search under a deadline

[Research index](README.md) | [Fog and memory](belief.md) | [Latency](performance.md)

A speed-1 tick lasts 500 ms. Start with a legal policy move, improve it while time allows and leave room to send it. A search that arrives one tick late solves the wrong position.

## Does a larger budget buy a better move?

**Answered for V4800 and rollouts.** One batch of about 107 ms helps, and three batches do not help more. The [budget test](../experiments/2026-12-27-search-budget.md) judged 5,037 decisions on new maps. Tripling the games changed the gain by 0.06, with an interval from -0.32 to 0.44. The smallest useful gain was 0.8. One batch raised the score by 8.2 points on average against a panel of five opponents, and from 57.5% to 78.3% against Human.exe in 60 pairs.

Averaging the policy and the belief over eight views of the root costs one more small batch. It [won 73 of 120 games](../experiments/2026-12-29-from-scratch.md#does-search-still-help-v4800) at equal rollouts.

Reopen this with a critic that ranks moves better or with better guesses of the hidden board. Run `trial games` first, because it can reject a budget effect without a match. A larger ceiling can also leave the work unchanged. At 200 ms a second batch never fit.

Log how often search changes the first choice. At those positions, replay both moves with fresh continuations. Keep the samples used to choose a move separate from the samples used to judge it. Otherwise a lucky rollout can win both comparisons.

## Did search ever consider the detour?

**Open.** Fix a goal and trace the first step of a shortest path on known passable tiles through the legal moves, policy ranking, pruning and final order. If pruning drops every useful turn, offer one route from BFS as an extra candidate. If the route survives but loses, compare deeper rollouts and tree search at equal latency. Changing the [encoder](representation.md) is a separate test. Measure arrival, excess steps, reversals without progress and wins on unseen maps.

## What if the policy never proposes a good move?

**Answered for one city purchase.** The policy gives a capture almost no chance, so the search never compared one. Offering the nearest affordable city as an extra candidate [won 57.3% of 400 games](../experiments/2026-12-30-recoverable-starts.md#can-the-search-offer-the-city) at an equal number of rollouts. Still open is whether the purchases themselves win, and whether PPO can learn from the choices of this search ([#11](https://github.com/Stanley5249/shuai/issues/11)).

## Which positions deserve more time?

**Open.** Compare a fixed budget with spending more on close choices, conflicting samples or an imminent attack. Use the gap between the top moves and the spread across possible boards. A high-confidence policy can still miss a threat, so audit some skipped searches. Compare equal total inference time over a game and enforce the same per-tick ceiling.

Record when extra work changes an order, whether that helps in independent continuations and how often a fast fallback is needed. Compare against simply using a larger network once. See [training versus search](../experiments/2026-12-26-search.md) for an earlier model-size comparison.

## How should we divide a batch?

**Answered at up to 1,536 games.** In a rollout, force one move, let a policy play both sides for a few ticks, then ask the critic for the chance of winning. The simulator applies the rules. Each policy sees its own view. Try each candidate in the same sampled worlds so one move does not get easier maps.

Compare three ways to spend the same time.

- Give each candidate the same number of continuations. A single large batch has little coordination cost.
- Drop weak candidates after a first batch and spend the rest on the finalists. Check how often a fresh batch reverses an early elimination.
- Let a shallow Monte Carlo tree search (MCTS) choose several follow-up moves too. Use the same rollout from its leaves. For example, gathering may only pay if the next choice is to intercept instead of expanding.

None of the three was reliably better than the others in the [budget test](../experiments/2026-12-27-search-budget.md#what-else-could-use-the-time). A second branch at equal work won 97 games and lost 103. Keep one phase. Return to allocation only if a larger budget starts to help.

## Can a tree handle fog and simultaneous moves?

**Open.** At the root draw a plausible board from the [belief](belief.md). Select our move from shared visit counts, policy probabilities and estimated values. Draw the opponent's order from its own observation before revealing our order. Apply both, reveal the next observation and repeat. Back up values from one consistent player's perspective.

Share our choices across worlds with the same observable history. Split when a scout reveals different information. A search that takes the safe path only in worlds where an invisible army blocks the other path has leaked the answer. Test two such worlds with identical player histories.

Use policy probabilities to give promising moves an early visit and an exploration bonus to revisit under-sampled moves (PUCT). Compare with Gumbel sampling of distinct candidates and staged elimination. For a batch, mark pending visits so workers explore different leaves. Remove these temporary penalties even on cancellation. Measure duplicate selections and useful updates before tuning the batch size.

## Can we keep work across ticks?

**Answered for sampled worlds.** Keeping half of the worlds from the last turn, after dropping those that disagree with the new observation, [lost 72 of 120 games](../experiments/2026-12-29-from-scratch.md#does-search-still-help-v4800) against drawing all of them again. The kept worlds may repeat older guesses about the enemy.

Keeping a tree is a different question, and it stays parked because Shuai has no tree. Encode the fresh observation at the root. Test retaining counts, discounting them and starting over. A new defender on the planned route can invalidate a whole [gather and strike](strategy.md). The tree and the server queue have separate lifetimes.

## Should the network simulate the future?

**Parked.** In latent MCTS an encoder turns the player's history into features. A learned transition predicts the next features given moves. A policy proposes actions and a value head scores a leaf without playing to the end. This avoids running the rules inside the tree, but a small error can change which branch wins.

The code of this search was removed after its tests. Check out `ac91ff0` to repeat them. On V4800, latent search won 94 games and lost 106 against the same network alone. [Move comparisons](../experiments/2026-12-27-latent-economy.md) show why tile accuracy is a poor gate. Reopen when predicted differences between actions at depth four correlate above 0.3 with the critic after five real ticks on held-out positions. Even then, require a paired match. Try the [diagnostics](representation.md) before spending more time on the tree.

The [three-layer test](../experiments/2026-12-27-search-controls.md#did-deeper-dynamics-distinguish-moves) missed the threshold. Increasing depth alone has no support from that comparison.

## Should we keep a beam of plans?

**Parked.** A beam keeps a small set of promising paths at each depth. It can rank routes cheaply using travel time, a learned prior and a static score. It can also prune the only defensive move before seeing the threat. Two [hybrid rewrites](../experiments/2026-12-26-hybrid-variants.md) lost ground on a fixed panel. Revisit if the best move is often absent from the shortlist. Measure candidate recall before changing the evaluator.

An alternative is to learn the relative weights of policy, travel time and strategic scores by perturbing them and selecting winners in paired self-play. Compare those weights with the defaults on unseen opponents. Hold the network and opening fixed. If the search repeatedly beats only its own style, inspect the opponent model before tuning scores again.
