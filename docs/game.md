# Rules for a 1v1 game

This is the contract for a speed-1 game with two teams and fog. It describes what Shuai simulates. The [game data specification](game-spec.md) defines the fields sent to a client. The [evidence](#evidence) covers only part of the contract. The ladder's map distribution, custom modifiers, teams with allies and account behavior are outside this spec.

## Board and observations

Number tiles by row, starting at zero. Each general starts with one army at turn 0. A neutral city or neutral land can have defenders. Mountains block moves. A city keeps its production when ownership changes.

A player sees owned tiles and all eight neighbors, clipped at the board edge. Hidden armies read as zero. Hidden mountains and ordinary hidden cities share the obstacle marker. An unseen fallen general can stay hidden as plain fog until its tile comes into view. A player can read everyone's total army, land, whether each player is dead and whether they have a kill. Planning must use only that player's observations and memory.

## One tick

1. For each living player, discard invalid orders from the front of the queue until one legal order is found or the queue is empty. An attack needs an owned source with at least two armies and an orthogonally adjacent target inside the board that is not a mountain. Advance the acknowledged index to the maximum index consumed, including discarded orders. Undo removes the newest pending order. Clear removes all pending orders.
2. Rank friendly transfers before attacks, then ordinary targets before generals within each group, then larger source armies first. Break ties by ascending player index on even turns and descending index on odd turns. A move waits for a move entering its source unless they exchange tiles. Choose the highest remaining rank if all moves are waiting.
3. Skip moves whose source changed hands. Use the remaining source army at execution. A full move sends all but one. A half move sends half rounded down. Friendly arrivals add. Otherwise remove one defender per attacker. Only a strictly positive attacking remainder takes the tile. A tie leaves the defender in control with zero armies.
4. Taking a general turns it into a city. Transfer the victim's other land with each army halved and rounded up. If both moves take the opposing general, swap ownership of all land and halve the transferred armies, rounding up. Count only the reserve as defense if a general moves out. Each player keeps a general on the new home with the surviving attackers.
5. At the simulator's timeout, keep the largest total army, breaking ties in favor of the larger player index. The check uses the pre-increment turn above 50,000 or more than 2,000 consecutive turns without a legal move.
6. Increment the turn. On multiples of 2 add one to each general and owned city. On multiples of 50 also add one to every owned tile. Both apply on turn 50. Release expired land, refresh vision and settle the winner.

Surrender kills the player and settles the game immediately. Leaving defers settlement until the next tick. Land would expire after 50 turns if play continued. A game with one living team freezes. [Evaluation](evaluation.md#test-a-frozen-candidate) has its own draw and disconnect rules.

## Evidence

Run `just oracle` with curl and network access. Offline CI runs the local tests.

- [Rule tests](../crates/shuai-sim/src/tests.rs) compare combat with pairwise attrition and check both production schedules through turn 100. Equal full attacks on an empty tile leave it with the first mover at zero armies. A city taken on the tick from turn 49 to 50 receives both production increments.
- [Live captures](../crates/shuai-sim/tests/live.rs) supply commands and expected player updates from 13 sessions. Compare each observed update after removing account and lobby fields. Three additional games have standings from the site's viewer. See [queue evidence](protocol/attack-queue.md).
- [Public games](../crates/shuai-sim/examples/oracle.rs) pair nine downloads with winners and turn counts recorded separately from the ladder history. Compare every executed move in order, then the winner. In this sample the ladder count equals the exit turn for two exits and the simulator end plus one for seven captures. Check new samples separately before extending that convention.

A `.gior` file omits rejected commands, network arrival times and per-player updates. It cannot establish fog or queue timing. Replaying a locally recorded game checks consistency only. Use live captures to resolve disagreements.
