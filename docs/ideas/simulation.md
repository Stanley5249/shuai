# Which games can we trust?

[Research index](README.md) | [Rules](../game.md) | [Evaluation](../evaluation.md)

Use the same Rust rules for training, the browser Lab and the local match server. Separate what a player observed, what it ordered and what the server executed. Those records answer different questions.

## How do we catch the first wrong tick?

**Open.** Compare each captured update with the simulated view for the same player. A public replay supplies executed moves and results but cannot recover every rejected order. Stop at the earliest disagreement. Reduce it to a small board and add a failing example before changing a rule.

Keep cases for equal armies leaving a zero-army defender, a source captured before its move, two moves crossing, arrivals into a departing stack, simultaneous general captures, the 49-to-50 production boundary and loss of sight. Compare full and half orders, pass and queue rejection. Check both seats and the final view. The [evidence](../game.md#evidence) limits which cases have live confirmation.

A separate fog test changes hidden ground truth while keeping the player's observations and memory fixed. The policy distribution and seeded decision must stay the same. This catches accidental access through an evaluator, opening helper or simulator shortcut.

## Do generated maps teach ladder play?

**Open.** A spanning tree can preserve routes while the generator adds obstacles. Vary extra connections, cities, starting distance and symmetry. Compare shortest paths, chokepoints, reachable land before reinforcement and seat advantage with a separate sample of real boards. Matching map dimensions alone misses most of those differences.

Keep generated maps for development. Collect and deduplicate real ladder boards for the frozen pool under the [evaluation protocol](../evaluation.md). Never choose boards after seeing a score. Test custom maps, mazes and oversized boards in separate suites so a stress case cannot change the ladder estimate.

## Can we compare opponents fairly?

**Answered for the test design.** In-process games give cheap paired comparisons. A slow bot can stop their clock. For external tests run both clients over Socket.IO on the same local server, swap seats and audit complete pairs. Check packets, actions and deadlines as well as winners. Include a completed win and loss in a smoke test. A crash on the final update once left the next games idle.

Pin the executable, dependency versions, model hash and policy. Historical Human.exe versions test transfer within one family. A bot with unavailable weights, such as an unverified Average Joe or Zerov3 build, stays unverified. A reimplementation or distilled student gets its own name. Reject adapters that silently use a public endpoint.

Report wins, losses and draws per opponent and resample whole map pairs for uncertainty. A no-search control separates the policy's contribution. Keep earlier failed runs and label invalid games. See the [live comparison](../experiments/2026-12-27-latent-economy.md#how-does-it-play-live).

## Can one policy handle multiple modes?

**Parked.** Revisit when a second mode has verified rules and a test opponent. For teams, track allies and shared vision. For free-for-all play, track eliminations, inherited resources, survival and threats from third players. A move that beats one rival can hand the game to another.

Condition a shared model on player count, team relations, production schedule, terrain and supported modifiers. Broadcast a compact encoding to the board. Randomize one verified rule at a time and hold out combinations. Swamps, tunnels and custom production need their own simulator fixtures before their labels can train a policy.

## When can a local room get stuck?

**Open.** Exercise an empty room, the last player leaving while spectators remain, a rejected team change, duplicate start votes, malformed payloads and a disconnect during setup. A rejected command should leave the old state intact. Check that clients can retry and that the clock stops when nobody can play. Keep these as regression scenarios from reviews, not claims about current bugs.
