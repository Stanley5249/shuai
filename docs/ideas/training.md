# How can training improve the next decision?

[Research index](README.md) | [Evaluation protocol](../evaluation.md)

Count ticks, rounds and updates separately. A game tick advances one board. A training round collects many decisions across boards. An optimizer step updates the weights. Equal round counts can hide different amounts of learning.

## How does the first game produce a useful signal?

**Open.** A random policy may never reach another general. Count completed games, timeouts, first sightings, attacks on generals and updates that used a terminal result. A lower loss on a handful of short wins can hide a growing pile of timeouts.

Compare closer starts, smaller boards, tactical positions and full maps. Increase separation and obstacles as the policy learns to finish. Mix phases so it still sees long games. Check the transition to full maps on fixed seeds. Test later starting positions only when recordings show that late decisions are missing.

A separate starting point is behavior cloning, which learns the moves in independent demonstrations. Split by game. Check idle players, missing moves, rules versions and activity filters. A player waiting for production may be playing well. Keep external test games out. V4800 started this way. A [formal candidate](../evaluation.md#train) starts from random weights. See the [PPO comparison](../experiments/2026-12-26-ppo.md).

One concrete curriculum starts with homes four path steps apart and increases separation as decisive games become common. Compare with a normal map and a shorter tactical subgame. Exclude demonstrations used to evaluate the same candidate. Keep policy-only, opening-assisted and sampled play distinct.

## Is the final result enough?

**Answered for the warm start.** After imitation, the [small network](../experiments/2026-12-27-latent-economy.md) improved through self-play with the final result as its reward. This leaves open how to bootstrap from random weights. A lead on land or army is never a win.

A competing idea pays for changes in a potential, a score of land, troops and cities. Use the discounted next score minus the current one and handle terminal potential consistently. Check two victories reached with very different leads. A larger lead at the end should not earn a larger terminal result. Compare against outcome alone before choosing prices for resources.

## What does a timeout teach?

**Open.** A long game can end because the policy avoids combat, the opponent defends well or the recorder stops early. Separate a game-rule draw, a training cutoff and a failed client. Compare bootstrapping from the last estimate with waiting for completed trajectories. A penalty for taking too long can encourage a losing attack. Track the fraction of long games that reach the update, alongside win rate and non-loss rate.

## Can the bot learn the value of a city?

**Open.** Spending 40 troops can buy production or expose the general. Predict changes in both players' land and army over short, medium and long horizons. The current heads use discounted targets at scales of 10, 50 and 200 ticks. Compare them with no change and a line fitted to scoreboard history. A forecast under one policy cannot tell us what a different move would have done.

Branch a position into buying the city, gathering and expanding. Share hidden samples and compare subsequent resources, survival and outcomes. Try city production and elimination as separate targets only if they explain errors. Keep victory as the objective. In a free-for-all, inheritance and survival can change resource value even when a win is distant.

One alternative is to drop resource labels entirely and train a world model from observation histories, actions and outcomes. Compare what its frozen features remember about production with the explicitly supervised version. Test both on decisions that trade troops for future income.

The [joint economy and dynamics test](../experiments/2026-12-27-latent-economy.md) improved the score per round but cost more time. Compare both equal rounds and equal elapsed time across training seeds. Good predictions alone do not justify paying for the head.

The [economy-only comparison](../experiments/2026-12-27-search-controls.md#did-predicting-resources-alone-improve-play) found no gain at nearly equal cost when continuing from E500. Its shared features had already learned the economy. Leave the loss off for that continuation. To test whether it helps learn those features in the first place, compare matched runs from random weights.

## Can a stronger search teach a cheaper policy?

**Open.** Save the move distribution from a larger development search and the difference in estimated value between candidates. Compare learning its visits, learning its favorite move and using only self-play outcomes. Include uncertain roots where the teacher changed its mind. A cheap student must beat its original policy with search off. Charge the teacher's time to training.

Treat a hand-written strategy as another possible teacher. Compare a short imitation phase with a continuing fraction of demonstrations. Score against unseen play styles as well as the teacher. [Imitation trials](../experiments/2026-12-27-imitation.md) show why imitation accuracy alone can mislead.

## Can the policy improve while the critic learns?

**Open.** Proximal policy optimization (PPO) compares the probability of a sampled move before and after an update. Before the first update the same weights and input should give the same distribution. Check this before tuning clipping, learning rate, entropy or the value loss. The [league bug](../experiments/2026-12-27-latent-economy.md) copied an opponent's scores into some of the learner's rows.

Compare short and long return estimates, randomly sampled moves and the most likely move. Log the largest and mean policy change by epoch. An early stop can silently skip most batches. Filtering to large advantages can discard ordinary expansion moves. Report the fraction retained, the actual updates and the opponent mix.

Measure whether policy, value and belief gradients point in opposing directions on the shared layers. Compare separate heads, a separate critic and a training-only critic that uses simulator labels. Never feed hidden information to the actor or the critic used for live search. Compare moving-average weights with the latest snapshot on the same games.

## Does longer training erase an earlier skill?

**Open.** Use fixed evaluation windows across one continuous schedule. Compare the latest, best development and moving-average checkpoints against older strengths, including a rush and a patient defense. Tag the first metric to regress, then replay the same positions. Shortening the schedule for a quick baseline also changes learning rate and curriculum. Compare against snapshots from the same planned budget.

The [early PPO study](../experiments/2026-12-26-ppo.md) found a weak critic at one loss weight and policy damage at another. Check gradients from two independent halves of a batch. If they point in unrelated directions, test more data per update before changing the architecture.

## Can the bot beat several generations of itself?

**Open.** A new network can beat its parent and lose to its grandparent. Keep a [fixed panel](../experiments/2026-12-26-league.md) outside training. In a separate opponent pool, mix recent snapshots, older policies and styles that gather, defend, rush or delay. Check for forgetting and cycles with a cross-play table. Keep the same policy on both seats of a comparison when testing search.

When a panel saturates, retain it as a regression check and compare newer checkpoints head to head. Compare a longer run, a wider model and a smaller model with more search at equal compute. Measure improvement per hour and p99 live latency. Save resumable state before scaling. Verify [continuation](../evaluation.md#continuing-training) against an uninterrupted run.
