# How can training improve the next decision?

[Research index](README.md) | [Evaluation protocol](../evaluation.md)

Count ticks, rounds and updates separately. A game tick advances one board. A training round collects many decisions across boards. An optimizer step updates the weights. Equal round counts can hide different amounts of learning.

## How does the first game produce a useful signal?

**Answered for the first ten minutes.** A random policy on full maps with normal starts finished fewer than 1% of its games in 600 rounds, with either reward and with two seeds of one of them. The same maps with both generals moved 2 to 6 steps apart gave winners at once. Growing the distance over the run then carried the skill to normal starts on [unseen replay maps](../experiments/2026-12-29-from-scratch.md).

Still open is how the recipe scales. Compare a small and a base network at equal time over several hours. Watch for the point where the last distance stops producing progress, and test later starting positions only when recordings show that late decisions are missing.

A separate starting point is behavior cloning, which learns the moves in independent demonstrations. Split by game. Check idle players, missing moves, rules versions and activity filters. Keep external test games out. V4800 started this way. A [formal candidate](../evaluation.md#train) starts from random weights. See the [PPO comparison](../experiments/2026-12-26-ppo.md).

## Is the final result enough?

**Answered with conditions.** After imitation, the [small network](../experiments/2026-12-27-latent-economy.md) improved with the final result as its only reward. From random weights the result is enough only if the distance waits for decided games. On a timed schedule both seats [learned to pass](../experiments/2026-12-29-from-scratch.md#why-did-two-runs-stop-fighting), because a player that stays at home rarely loses and a draw costs nothing.

A reward for changes in land and army prevented that without a gate, and gave the stronger network after 600 rounds. Test whether it still helps after a day. Fade it out in one arm and keep it in the other, from the same checkpoint. A lead on land or army is never a win.

A bonus for an early win changes which wins the learner prefers. Test it separately from a capped bonus for future production. Keep the evaluation clock and draw rule fixed. Check whether shorter games come from earlier wins or reckless losses, and whether the economic bonus makes the bot delay a winning attack. Compare with [potential shaping](https://github.com/Stanley5249/shuai/issues/20) at the same training cost.

## What does a timeout teach?

**Answered for short runs.** Leaving the last step of a timed-out game out of the loss [beat scoring the timeout as zero](../experiments/2026-12-29-from-scratch.md#should-a-timeout-count-as-a-zero) with both seeds. Close starts matter more, because they cut timeouts from nearly all games to about 6%.

Still open is a week-long run, where long defensive games may return. A game can end because the policy avoids combat, the opponent defends well or the recorder stops early. Separate a game-rule draw, a training cutoff and a failed client. A penalty for taking too long can encourage a losing attack. Track the share of long games that reach the update, alongside win rate and non-loss rate.

## Can the bot learn the value of a city?

**Partly answered.** Restarts from recorded midgames [taught Shuai to play once cities are owned, but not to buy the first one](../experiments/2026-12-30-recoverable-starts.md). Forced captures without regard to distance [lowered the win rate](../experiments/2026-12-29-strategy.md#did-the-bot-decline-useful-cities), so do not add a bonus for cities. A returned reward for land, army and cities [did not lead to purchases either](../experiments/2026-12-30-recoverable-starts.md#does-a-reward-for-land-army-and-cities-teach-it-to-buy), and the policy never tried one. That was one seed. [Making the learner try purchases](../experiments/2026-12-30-recoverable-starts.md#can-training-try-the-purchase-itself) did not either, because the critic misses most of the gain. Next, judge a tried purchase by the result of the game, and try it only where the enemy is far away or the player is behind. Spending 40 troops can buy production or expose the general. Predict changes in both players' land and army over short, medium and long horizons. The current heads use discounted targets at scales of 10, 50 and 200 ticks. Compare them with no change and a line fitted to scoreboard history. A forecast under one policy cannot tell us what a different move would have done.

Branch a position into buying the city, gathering and expanding. Share hidden samples and compare subsequent resources, survival and outcomes. Try city production and elimination as separate targets only if they explain errors. Keep victory as the objective. In a free-for-all, inheritance and survival can change resource value even when a win is distant.

One alternative is to drop resource labels entirely and train a world model from observation histories, actions and outcomes. Compare what its frozen features remember about production with the explicitly supervised version. Test both on decisions that trade troops for future income.

The [joint economy and dynamics test](../experiments/2026-12-27-latent-economy.md) improved the score per round but cost more time. Compare both equal rounds and equal elapsed time across training seeds. Good predictions alone do not justify paying for the head.

The [economy-only comparison](../experiments/2026-12-27-search-controls.md#did-predicting-resources-alone-improve-play) found no gain at nearly equal cost when continuing from E500. Its shared features had already learned the economy. Leave the loss off for that continuation. To test whether it helps learn those features in the first place, compare matched runs from random weights.

## Can a stronger search teach a cheaper policy?

**Open, after one failed form.** Short games from the true board, added to PPO as a second signal, [made the policy weaker](../experiments/2026-12-30-recoverable-starts.md#can-the-search-teach-the-policy). Labels from the search itself, without PPO, are untested. Save the move distribution from a larger development search and the difference in estimated value between candidates. Compare learning its visits, learning its favorite move and using only self-play outcomes. Include uncertain roots where the teacher changed its mind. A cheap student must beat its original policy with search off. Charge the teacher's time to training.

With [L20000 on both sides](../experiments/2026-12-29-strategy.md), rollout won 138, lost 61 and drew once against planned play. To test whether PPO can learn those choices, compare an auxiliary loss on fresh search scores with PPO alone. Compare labeling disagreements with labeling random decisions. Keep the spread of scores when candidates are close.

Human games are not a teacher, because Shuai [trains only against itself](../decisions.md#train-only-with-ppo-against-its-own-models). [Imitation trials](../experiments/2026-12-27-imitation.md) show why imitation accuracy alone can mislead.

## Can the policy improve while the critic learns?

**Open.** Proximal policy optimization (PPO) compares the probability of a sampled move before and after an update. Before the first update the same weights and input should give the same distribution. Check this before tuning clipping, learning rate, entropy or the value loss. The [league bug](../experiments/2026-12-27-latent-economy.md) copied an opponent's scores into some of the learner's rows.

Compare short and long return estimates, randomly sampled moves and the most likely move. Log the largest and mean policy change by epoch. An early stop can silently skip most batches. Filtering to large advantages can discard ordinary expansion moves. Report the fraction retained, the actual updates and the opponent mix.

Measure whether policy, value and belief gradients point in opposing directions on the shared layers. Compare separate heads, a separate critic and a training-only critic that uses simulator labels. Never feed hidden information to the actor or the critic used for live search. Averaging 20 snapshots [helped early in a run](../experiments/2026-12-29-strategy.md#does-averaging-weights-help), while the learning rate was high, and no longer helped halfway through the schedule.

## Does longer training erase an earlier skill?

Restarts from midgames cost two to six points of full-game score against ordinary training, and [averaging with a network trained on full games](../experiments/2026-12-30-recoverable-starts.md#can-one-network-keep-both-gains) kept both skills. [A second cycle](../experiments/2026-12-30-recoverable-starts.md#does-the-same-cycle-work-a-second-time) of separate arms and averaging improved full games again. Further training of an average with restarts lost the full-game gain again, but a quarter of restarts in [one long run](../experiments/2026-12-30-recoverable-starts.md#is-one-long-run-better-than-another-cycle) gained more in both than a cycle of the same length.

**Open.** One [run of 20,000 rounds](../experiments/2026-12-29-strategy.md#did-a-longer-run-help) kept beating its earlier averages, V4800 and V2000. Use fixed evaluation windows across one continuous schedule. Compare the latest, best development and moving-average checkpoints against older strengths, including a rush and a patient defense. Tag the first metric to regress, then replay the same positions. Shortening the schedule for a quick baseline also changes learning rate and curriculum. Compare against snapshots from the same planned budget.

The [early PPO study](../experiments/2026-12-26-ppo.md) found a weak critic at one loss weight and policy damage at another. Check gradients from two independent halves of a batch. If they point in unrelated directions, test more data per update before changing the architecture.

## Can different opponents teach different plans?

**Open.** Simple habits added to `M3000` [did not beat it](../experiments/2026-12-30-recoverable-starts.md#do-other-styles-beat-it). Compare a league drawn from one run with an equally large league of Shuai models trained to finish early, invest or recover. Check [which plans they play](strategy.md#does-shuai-choose-different-effective-plans) before training a common policy against them. Keep a separate panel of fixed opponents and report each matchup. An average can hide a cycle where each style beats one other style and loses to another.

## Can the bot beat several generations of itself?

**Open.** A new network can beat its parent and lose to its grandparent. Keep a [fixed panel](../experiments/2026-12-26-league.md) outside training. In a separate opponent pool, mix recent snapshots, older policies and styles that gather, defend, rush or delay. Check for forgetting and cycles with a cross-play table. Keep the same policy on both seats of a comparison when testing search.

When a panel saturates, retain it as a regression check and compare newer models head to head. Compare a longer run, a wider model and a smaller model with more search at equal compute. Measure improvement per hour and p99 live latency. Save resumable state before scaling. Verify [continuation](../evaluation.md#continuing-training) against an uninterrupted run.
