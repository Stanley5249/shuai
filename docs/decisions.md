# Shuai decisions

See [design](design.md) for the current session and match contracts.

## Pass a gameplay function

[Session](https://github.com/Stanley5249/shuai/issues/1) and [Opening](https://github.com/Stanley5249/shuai/issues/5) share a match boundary. An idle opponent needs neither a planner nor an attack scheduler. A universal bot trait or shared game loop would impose those decisions on other strategies. Revisit this only when several implementations share a stable contract that removes real duplication.

The simulator's bots do share one: a view in, a move out, once per turn. `Bot` in `shuai-sim` names it, and `play_whole_match` is the gameplay function that runs any such bot live.

## Lend the receiver to each phase

A forwarding task introduces a second queue at exactly the point where a rematch can deliver an early start. Passing the start data with the receiver preserves order. The session reads packets while waiting for acknowledgements because a full receiver stalls the connection, including the reply it needs.

## Preserve the connection boundary

A reconnect starts a new server session. The old map diffs and queued moves cannot establish its state. Shuai disables automatic reconnection. It reads raw packets because a typed event listener loses the payload of an event it cannot decode. Critical decoding failures stop play because later diffs depend on the missing update.

## Confirm exit before requeueing

`GameLost` confirms elimination while other players can keep playing. Only `GameOver` permits a rematch. Private rooms ignored votes in [live observations](protocol/attack-queue.md), so they rejoin instead. A later acknowledged request orders the server's reply after `leave_game`. This keeps stale starts out of the next match.

## Separate submission from execution

A successful send only puts an attack in the local queue. Even the server's attack index can advance on a discarded move. Opening checks ownership as well as progress. Retrying a cancelled send could duplicate a move. See the [evidence and limits](protocol/attack-queue.md).

## Send one move ahead

Opening first kept one move in flight, so an update 0.4 seconds late cost two turns in a live match. The server keeps a queue, so now the next move waits there while the update for the one before it is on its way. In the simulator, one update that late made 61% of openings miss a turn before, and 4% now.

Only one move goes ahead. It is judged by a prediction that covers one tick, and a failure leaves at most one move behind that nobody can recall. A longer queue would survive delays above 0.8 seconds, which no live match has shown. A timer could also cover a wave that waits for its last army, but it would send moves without knowing the turn.

## Plan openings with a dedicated search

CP-SAT needed one to six seconds for a plan. Its budget ran out on 10 of 24 generated maps, where it owned one to three tiles less than possible. It also needed a native library, a worker that could outlive a match, and a schedule that left room for the solve. That model also could not turn around or split an army, so its optimum was not the optimum of the game.

Tuning did not close the gap. With five seconds, the best variant with a hint proved 6 of 12 generated maps. The search in `shuai-sim` proves 19,995 of 20,000 generated maps within its budget, which takes 0.03 seconds on average and two at most. It needs no native library, so it also runs in WebAssembly.

## Prove that an opening is optimal

The first search called some plans optimal that were not, because it never moved half an army and its paths did not branch. Tests had not shown it. So Verus now proves the claim for every possible play, which tests cannot cover. The [design](design.md#what-is-proved) explains what the proof covers.

Advice stays outside the proof, such as the prices and the plans of the beam search. Any prices give a valid limit, and `replay` checks the final moves. So bad advice only makes the search slower.

## Check the planner with CP-SAT

The proof and the planner could share a wrong idea of the rules. So `shuai-cpsat` states the rules again, for a solver that knows nothing about the planner. It replaced a model of fixed path schedules, whose optimum was often below the planner's.

A smaller model only counted the free tiles at each distance. Its limit was 24 or more on nearly every map, and no opening can capture more than 24 anyway, so it could not fail. The model with every tile does say "no" to one capture more, on a third of the maps where the question makes sense. The bot does not run this check, because one map can take a minute.

## Go through plans tile by tile

An earlier search split all plans by the wave that captures one tile, and proved 998 of 1,000 maps. Map 602 stayed open with 40 times the budget. Once each tile had its wave, the search could only change prices, so it had no way to finish. `settle` decides one tile of one wave at a time. Every branch ends, so the search always finishes if it gets enough steps.

The real rules needed a check of their own. Some limits hold when an army may split in any way, but the game cannot reach them. `can_divide` covers the plans that use every turn, because each move then has to enter a new tile. It does not cover plans with a spare turn. The search tries to play those, and has always found a way so far.

Verus has its own compiler and takes about a minute, so `just prove` is not part of `just ci`.

## Simulate for experiments

Shuai models the [1v1 rules](game.md) that affect bot decisions. Live updates check what each player saw. Public replays check executed moves and results. Neither establishes agreement on every possible board.

Training and development games call the simulator directly for throughput. In [external evaluation](evaluation.md), both clients use Socket.IO because an in-process player could block the clock while deciding. Keep those games out of training and selection so repeated tuning cannot turn the test opponent into a training target.

The lab leaves out matchmaking, chat, rematches, accounts and idle kicks. It adds what an online game cannot have: pausing, rewinding, branching, changing who plays, and maps as text. Terrain and modifiers that ladder games do not use stay out until a bot needs them.

Maps come from Shuai's own generator, which follows the site's style. It has not been compared with the site's generator. The live server may also run other rules than the script it sends to browsers.

## Style the lab without a component library

The lab has buttons, inputs, selects, checkboxes, tables and two dialogs, and the browser provides the behavior of each. A component library brings its own look, and the lab would override all of it to match the [design language](design-language.md). A library would also keep styles consistent. Stylelint and ESLint do that here by rejecting styles outside the theme. Reconsider this when the lab needs a control that browsers lack, such as a searchable menu.

## Run the simulator in the browser

A server that owned the games would need a protocol for every tool of the lab, and state for every open page. The module runs a turn in well under a millisecond, so the page calls it directly. The local server remains only for programs that speak Socket.IO.

## Keep optimizer state on the Tenstorrent card

The first trainer read 27 gradient matrices from both chips every step, ran `AdamW` and EMA on the host, and uploaded 27 BF16 weight matrices back over PCIe (32.4 MB per step across 54 transfers). `tt-shuai` stacks gradients into three width groups, sums them across chips with `all_gather_async` on one Ethernet link, computes the global L2 norm on device, and updates flat tile-aligned FP32 weights, EMA weights and moments while writing the 27 BF16 working matrices in a single Metalium C++ kernel. Custom Metalium C++ kernels also fuse residual RMS normalization, 64-token attention forward and backward, and L1-resident K-split outer products. That cuts a 1,024-board traced training step on N300d from 96.0 ms (without reduction or optimizer) to 57.8 ms (with reduction and optimizer) and cuts the self-play learning phase from 4.3 s to 2.3 s per 32-batch round.

## Evaluate live games through an I/O-free trait

`shuai-net` compiles to WebAssembly for the lab, so it cannot spawn processes or map shared memory. It exposes an `Evaluator` trait implemented by the CPU `Network` and used by `Shuai` for both root evaluation and batched search value reranking. The native `shuai` executable provides `TtEvaluator` when `SHUAI_BACKEND=tt`, running single-chip traced inference for batch sizes 1 and 4 in under 4 ms at p99 against a 500 ms live tick budget.
