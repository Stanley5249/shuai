# Game rules and observations

This is the contract for a speed-1 game with two teams and fog. It describes what Shuai simulates. The [client data](#client-data) section also covers fields outside this simulation. The [evidence](#evidence) covers only part of the contract. The ladder's map distribution, custom modifiers, teams with allies and account behavior are outside this spec.

## Board and observations

Number tiles by row, starting at zero. Each general starts with one army at turn 0. A neutral city or neutral land can have defenders. Mountains block moves. A city keeps its production when ownership changes.

A player sees owned tiles and all eight neighbors, clipped at the board edge. Hidden armies read as zero. Hidden mountains and ordinary hidden cities share the obstacle marker. An unseen fallen general can stay hidden as plain fog until its tile comes into view. A player can read everyone's total army, land, whether each player is dead and whether they have a kill. Planning must use only that player's observations and memory.

## One tick

1. For each living player, discard invalid orders from the front of the queue until one legal order is found or the queue is empty. An attack needs an owned source with at least two armies and an orthogonally adjacent target inside the board that is not a mountain. Advance the acknowledged index to the maximum index consumed, including discarded orders. Undo removes the newest pending order. Clear removes all pending orders.
2. Rank friendly transfers before attacks, then ordinary targets before generals within each group, then larger source armies first. Break ties by ascending player index on even turns and descending index on odd turns. A move waits for a move entering its source unless they exchange tiles. Choose the highest remaining rank if all moves are waiting.
3. Skip moves whose source changed hands. Use the remaining source army at execution. A full move sends all but one. A half move sends half rounded down. Friendly arrivals add. Otherwise remove one defender per attacker. Only a strictly positive attacking remainder takes the tile. A tie leaves the defender in control with zero armies.
4. Taking a general turns it into a city. Transfer the victim's other land with each army halved and rounded up. If both moves take the opposing general, swap ownership of all land and halve the transferred armies, rounding up. Count only the reserve as defense if a general moves out. Each player keeps a general on the new home with the surviving attackers.
5. At the simulator's timeout (checked only if the game has not already been settled this tick), keep the team of the largest living player, breaking ties by largest army, then largest land, then largest player index. The check uses the pre-increment turn above 50,000 or more than 2,000 consecutive turns without a legal move.
6. Increment the turn. On multiples of 2 add one to each general and owned city. On multiples of 50 also add one to every owned tile. Both apply on turn 50. Release expired land, refresh vision and settle the winner.

Surrender kills the player and settles the game immediately. Leaving defers settlement until the next tick. Land would expire after 50 turns if play continued. A game with one living team freezes. [Evaluation](evaluation.md#test-a-frozen-candidate) has its own draw and disconnect rules.

## Evidence

Run `cargo test -p shuai-sim -- --include-ignored` with curl and network access. Offline CI runs the local tests.

- [Rule tests](../crates/shuai-sim/src/tests.rs) compare combat with pairwise attrition, verify both production schedules through turn 100, check simultaneous multi-pair general swaps, verify fallen swapped general fog hiding, check timeout team preservation and tie-breaking, check extreme speed release progress, and check `from_self_play` timeout and leave replay round-trips. Equal full attacks on an empty tile leave it with the first mover at zero armies. A city taken on the tick from turn 49 to 50 receives both production increments.
- [Live captures](../crates/shuai-sim/tests/live.rs) supply commands and expected player updates from 13 production sessions (queue FIFO, invalid discard, undo, clear, gaps, early attacks, double speed, surrender, leave, three-player exit). Compare each observed update after removing account and lobby fields. Three additional games (`2v2`, `ffa`, `general_swap`) check standings from the site's viewer. See [queue evidence](protocol/attack-queue.md).
- [Public games](../crates/shuai-sim/tests/oracle.rs) pair nine downloads with winners and turn counts recorded separately from the ladder history. Compare every executed move in order, then the winner. In this sample the ladder count equals the exit turn for two exits and the simulator end plus one for seven captures. Check new samples separately before extending that convention.
- [Historical replay audit](experiments/2026-12-28-readiness.md) checked 7,956 swap-era 1v1 speed-1 `.gior` replays (5,814 training + 2,142 ladder) with zero move mismatches (9,690 chases, 17,324 friendly reinforcements, 311 equal-rank empty-tile ties, 62 mutual general swaps, 5,444 single general captures), plus 33 distinguishing ties in `2v2.gior` and `ffa.gior` confirming seat reversal over cyclic rotation. The browser local simulation (`generals-main-prod-v31.4.6-df40179d.js`) matches `determineMoveOrder`, `getMutualGeneralSwapMoveIndex`, `executeMutualGeneralSwap`, `lbSort`, and `_killAllButLastPlayerLargestToSmallest`.

A `.gior` file omits rejected commands, network arrival times and per-player updates. It cannot establish fog, queue timing, or whether a pursuit-canceled move with zero remaining armies is omitted on the live server (browser v31.4.6 records moves whose source stays owned). Replaying a locally recorded game checks consistency only. Use live captures to resolve disagreements. Custom modifiers, swamps, deserts, tunnels, observatories, lookouts, strongholds, and chess-clock games remain out of scope for `shuai-sim`.

## Client data

The client accepts maps and game modes beyond the simulator's 1v1 rules. [Game state tests](../crates/shuai/src/game/tests.rs) check the wire format and how updates commit. See [protocol evidence](protocol/evidence.md) for the browser behavior and [open questions](protocol/evidence.md#remaining-uncertainty) for the limits of that evidence.

### Map layout

The snapshot layout is `[width, height, armies..., terrain..., tunnel limits...]`. Each data segment has `width * height` elements, and the header defines the dimensions. Live games send all three segments. The tunnel limits segment is optional, as in the browser client, with zero for an ordinary tile and `-1` for a tunnel under fog. The row-major cell index is `row * width + col`. `Map` deserializes and serializes this flat array using validated `i64` values.

Raw terrain codes and semantic terrain values describe the same cells. The `shuai::game` API documentation covers borrowed views, indexing, and controlled mutation over this representation.

### Numeric and terrain values

Map and diff arrays use integer tokens. Map dimensions are positive and army counts are nonnegative JavaScript safe integers. Counts, positions, turns, score totals, and score tiles use `i64` with the same safe range. Score totals and tile counts also accept -1 for hidden Silent War values. Neutralization progress uses a finite nonnegative fraction rather than an integer delay. Player identifiers retain the client's nonnegative `i32` range. Start metadata also accepts `INDEX_SPECTATOR` for the local viewer. Teams, colors, and unrelated client events retain their existing `i32` declarations because their fields never hold armies or map/diff offsets.

Client events `Attack` and `PingTile` and server event `PingTileOn`, retain their existing `i32` tile-index API. Future state-to-network adapters must use checked `i32::try_from` conversions or widen that API before emitting large positions. Current state processing is independent of the sender.

| Terrain code       | Semantic value   |
| ------------------ | ---------------- |
| -1                 | Empty            |
| -2                 | Mountain         |
| -3                 | Fog              |
| -4                 | FogObstacle      |
| 0 through i32::MAX | Player(PlayerId) |

General positions preserve `-1` for undiscovered generals. Attack indices preserve `-1`. City and special-tile positions identify actual map cells. Stars and uncertainties preserve fractional ratings as finite `f64` values within the JavaScript safe numeric range. Raw visibility retains signed safe integers. Alternate stars retain JSON values. Special terrain lists remain separate from terrain codes. Optional ping batches and chess-clock snapshots are preserved in observations, with coordinates, player identifiers, and clock finiteness validated before commit.

### Diff and state lifecycle

A diff alternates unchanged counts and replacement runs. Each replacement run contains a count followed by exactly that many values. A terminal unchanged count and a terminal replacement run are both accepted. Zero counts are accepted. An empty diff constructs an empty sequence. Output length is the sum of explicit runs, so a prefix can shrink an old city list and replacement runs can grow it. An unchanged run copies from the same output offset in the old sequence and must fit entirely within that old sequence.

Validation covers the complete prospective map, coordinates, scores, and other update fields. A valid update commits related observation fields together. A failed update preserves all observable state.

`GameState::start` validates metadata and resets the current map and observation. Initial clock snapshots use the same finite-value and player-ID checks as updates; clock configuration values must also be finite. The first update reconstructs from empty map/city sequences. An omitted desert diff preserves the previous desert list, initially taken from start metadata. Other optional update fields describe the current observation, so an omitted field becomes `None`. Unmodeled JSON object fields generally follow Serde's default behavior and are ignored. Custom-option and queue-extension maps explicitly retain extra keys. Required fields remain required. Position validation checks map bounds. Array lengths for usernames, scores, and generals are independent.
