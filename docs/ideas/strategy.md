# What should Shuai do on the board?

[Research index](README.md) | [Opening plans](openings.md) | [Self-play queries](../experiments/2026-12-26-self-play.md)

A replay can suggest a failure. To test it, find other games with the same opportunity, including the games Shuai won. Count chances to act as well as actions taken.

## When should a rule override the network?

**Answered for home defense.** A check replaced the network's move whenever an enemy within eight steps could take the general if nobody reacted. The same network [won 33% against itself without the check](../experiments/2026-12-29-strategy.md#which-hand-written-rules-cost-games). It now acts only on an army next to home. A search for a certain kill cost nothing. Before adding another rule, play the network with it against the same network without it.

## When should Shuai trade generals?

In the [swap puzzles](../experiments/2026-12-28-general-swap.md), V4800 attacked even when defending secured a win next tick against a fixed raid. Vary the first enemy order and test larger maps before changing the tactical checks.

## When is waiting a good move?

**Open.** An early pass can let the general grow enough to send a longer wave. Try moving immediately, waiting until roughly the eleventh displayed turn and letting the planner choose. State the clock used. A displayed turn spans two ticks. Compare land just before reinforcement, exposure of the home and later wins. Do not encode one start time for all maps.

Later, waiting can reserve a defender or waste a clear attack. Record whether the player had a legal move, whether an order was pending and what changed while it waited. A delayed acknowledgement and a policy choosing pass require different fixes.

Compare one pass among all moves with a separate choice to wait or move. From losing positions, test whether a pause leads to a stronger counterattack. Compare with gathering while moving and with attacking immediately. Count consecutive passes separately from repeated moves.

## Why do armies walk in circles?

**Open.** Separate an immediate reversal from repeated visits to the same few tiles. Track the source, destination, army size, nearby opponent and target. Reversing to intercept a new threat is useful. Repeatedly moving a small army around a mountain without gaining land is a candidate failure.

Compare the current policy with distance fields, recent move history and a target held until evidence changes. Check whether the target oscillates between two general guesses. Test a repetition penalty only after identifying costly repeats. Count lost defenses too.

## Does the policy split too often?

**Open.** Among sources where sending half and sending all produce different outcomes, count each choice by game phase, local threat and army size. A split can preserve a defender, or leave two stacks too small to take a city. Replay both orders against the same replies. Compare the army left behind with the actual cost of holding the source. Check selection masks before changing the reward.

## Can the bot spend its army where it matters?

**Open.** Total army can rise while all useful troops stay split. Measure the largest stack, the share near the front and how many troops can reach an interception tile before the enemy. Build a tree of paths toward that tile and merge the distant branches first. Leave enough at home to survive the quickest plausible counterattack.

Compare short and long gathers before a strike. Include a passive opponent that waits for roughly 50 troops and rushes, a defender that concentrates early and a player that expands instead. Randomize timing within a style. A rally point that always selects home can trap the entire army there. Check the route taken after gathering.

## When should Shuai stop attacking?

**Open.** In observed games V4800 often wins close fights but appears to keep attacking when it needs more income. The [checkpoint comparison](../experiments/2026-12-29-v4800.md) leaves that question open. A late game can start with a winning attack. Training on endings alone may give the policy few chances to practice recovery.

A [longer run](../experiments/2026-12-29-strategy.md#did-a-longer-run-help) from V4800 won more often from the same losing positions as it grew stronger overall. Starting some games late did not show a separate effect with one seed per arm. Repeat that arm and a control with at least four seeds, and compare recovery at equal overall strength.

For [#26](https://github.com/Stanley5249/shuai/issues/26), freeze one position per held-out replay before comparing V4800 and V2000. Reconstruct both players' observations and memory. Define bands for visible army and land gaps before scoring. Keep mixed leads separate. Match game phase and immediate threats. Give each checkpoint the same seat, opponents and seeds.

Compare pressure, [taking a city](#when-is-a-city-worth-taking), expansion and defense. Count reachable, affordable cities and check whether the policy considered each one. Record army and land gaps after 50 and 200 ticks. Report earlier finishes separately so a fast win never counts as a failure to recover. Report wins, losses, draws and uncertainty by map for each band.

Training that [restarts half of its games from recorded midgames](../experiments/2026-12-30-recoverable-starts.md#did-the-restarts-teach-anything) raised wins from weak held-out positions from 28% to 48% in two seeds, and the averaged network also gained from even and strong positions. In full games it still seldom came back from a deficit. Only 5 of its 121 sampled wins followed 50 ticks behind. Test [reward changes](https://github.com/Stanley5249/shuai/issues/20) separately.

## When is a city worth taking?

**Answered for L20000 and `M3000` at 128 development positions.** A stack at least eight steps from the enemy [gains about 11 points by buying, and a stack within three steps loses about 17](../experiments/2026-12-30-recoverable-starts.md#is-a-city-worth-40-to-50-troops). An earlier test forced purchases without looking at the distance and [lost 13 and 9 points](../experiments/2026-12-29-strategy.md#did-the-bot-decline-useful-cities). The policy does not learn to buy the distant ones, but [the search can offer them](../experiments/2026-12-30-recoverable-starts.md#can-the-search-offer-the-city). A neutral city may be excluded from paths through the map and still be a valid destination. Check its reachable neighbors before blaming a policy that never takes cities. Measure time to recoup the spent army, the chance of losing the city and the exposure of the route home.

At the same position compare the city, free land, a general strike and a defensive transfer. Capture before a reinforcement tick can pay earlier. Record when the policy changes its mind after seeing a new defender. [Economic forecasts](training.md#can-the-bot-learn-the-value-of-a-city) can help evaluate the trade without fixing a price per city.

[Rare captures](../experiments/2026-12-30-play.md) alone cannot tell us which opportunities were missed. Count the affordable cities and the distance to the enemy too.

## Does Shuai choose different effective plans?

**Open.** The strongest network [took a city in only 10 of 121 wins](../experiments/2026-12-30-recoverable-starts.md#does-it-win-in-different-ways). For [#27](https://github.com/Stanley5249/shuai/issues/27), replay the same start and seat against a fixed opponent across seeds. Compare ordinary move sampling with a plan that persists across decisions. Classify the first sustained commitment, such as gathering for a strike, investing or falling back to defend. Keep ambiguous cases separate. Check whether plans change with threats and income, and whether several plans win. Measure player enjoyment separately.

## Should a bot commit to a plan?

**Open.** Propose a few sequences such as gather then attack, cut off a visible army, defend home or capture a city. Recheck feasibility every tick. Cancel when the target changes owner, the route is cut or a faster lethal threat appears. Compare with choosing again on every tick and with a tactical override for immediate captures.

Separate seeing the enemy general, having a winning route, attempting it and finishing it. Measure how many attacks fail because the opponent moves first. The [earlier plan experiment](../experiments/2026-12-27-rollout-search.md) beat a familiar strategy but gave up early land. Keep the opening and weights fixed when testing commitment.

## Is information worth a move?

**Open.** Compare scouting a fork with staying hidden or taking certain land. A scout reveals both the enemy and our direction of approach. Track which new observations change the next order. Test whether occasional alternative routes reduce exploitation by a frozen opponent without sacrificing defense. A strategy can adapt to visible behavior, never to a name or a known seed.
