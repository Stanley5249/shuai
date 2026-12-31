# Shuai decisions

See [architecture guide](architecture.md) for the current session and match contracts.

## Pass a gameplay function

A [session](https://github.com/Stanley5249/shuai/issues/1) runs any function as the bot of a match. The attack probe needs neither a network nor a view of the board. A universal bot trait or shared game loop would impose those decisions on other strategies. Revisit this only when several implementations share a stable contract that removes real duplication.

The simulator's bots do share one: a view in, a move out, once per turn. `Bot` in `shuai-sim` names it, and `play_whole_match` is the gameplay function that runs any such bot live.

## Lend the receiver to each phase

A forwarding task introduces a second queue at exactly the point where a rematch can deliver an early start. Passing the start data with the receiver preserves order. The session reads packets while waiting for acknowledgements because a full receiver stalls the connection, including the reply it needs.

## Preserve the connection boundary

A reconnect starts a new server session. The old map diffs and queued moves cannot establish its state. Shuai disables automatic reconnection. It reads raw packets because a typed event listener loses the payload of an event it cannot decode. Critical decoding failures stop play because later diffs depend on the missing update.

## Confirm exit before requeueing

`GameLost` confirms elimination while other players can keep playing. Only `GameOver` permits a rematch. Private rooms ignored votes in [live observations](protocol/attack-queue.md), so they rejoin instead. A later acknowledged request orders the server's reply after `leave_game`. This keeps stale starts out of the next match.

## Separate submission from execution

A successful send only puts an attack in the local queue. Even the server's attack index can advance on a discarded move. So a bot decides from the board of the next update. Retrying a cancelled send could duplicate a move. See the [evidence and limits](protocol/attack-queue.md).

## Plan openings with a dedicated search

CP-SAT needed one to six seconds for a plan. Its budget ran out on 10 of 24 generated maps, where it owned one to three tiles less than possible. It also needed a native library, a worker that could outlive a match, and a schedule that left room for the solve. That model also could not turn around or split an army, so its optimum was not the optimum of the game.

Tuning did not close the gap. With five seconds, the best variant with a hint proved 6 of 12 generated maps. The search in `shuai-sim` proves 19,995 of 20,000 generated maps within its budget, which takes 0.03 seconds on average and two at most. It needs no native library.

## Prove that an opening is optimal

The first search called some plans optimal that were not, because it never moved half an army and its paths did not branch. Tests had not shown it. So Verus now proves the claim for every possible play, which tests cannot cover. The [proof outline](architecture.md#what-is-proved) explains what the proof covers.

Advice stays outside the proof, such as the prices and the plans of the beam search. Any prices give a valid limit, and `replay` checks the final moves. So bad advice only makes the search slower.

## Check the planner with CP-SAT

The proof and the planner could share a wrong idea of the rules. So `shuai-cpsat` states the rules again, for a solver that knows nothing about the planner. It replaced a model of fixed path schedules, whose optimum was often below the planner's.

A smaller model only counted the free tiles at each distance. Its limit was 24 or more on nearly every map, and no opening can capture more than 24 anyway, so it could not fail. The model with every tile does say "no" to one capture more, on a third of the maps where the question makes sense. The bot does not run this check, because one map can take a minute.

## Go through plans tile by tile

An earlier search split all plans by the wave that captures one tile, and proved 998 of 1,000 maps. Map 602 stayed open with 40 times the budget. Once each tile had its wave, the search could only change prices, so it had no way to finish. `settle` decides one tile of one wave at a time. Every branch ends, so the search always finishes if it gets enough steps.

The real rules needed a check of their own. Some limits hold when an army may split in any way, but the game cannot reach them. `can_divide` covers the plans that use every turn, because each move then has to enter a new tile. It does not cover plans with a spare turn. The search tries to play those, and has always found a way so far.

Verus has its own compiler and takes about a minute, so `pixi run verus` is not part of `just ci`.

## Simulate for experiments

Shuai models the [1v1 rules](game.md) that affect bot decisions. Live updates check what each player saw. Public replays check executed moves and results. Neither establishes agreement on every possible board.

Training and development games call the simulator directly for throughput. In [external evaluation](evaluation.md), both clients use Socket.IO because an in-process player could block the clock while deciding. Keep those games out of training and selection so repeated tuning cannot turn the test opponent into a training target.

The local server leaves out matchmaking, chat, rematches, accounts and idle kicks. Terrain and modifiers that ladder games do not use stay out until a bot needs them.

Maps come from Shuai's own generator, which follows the site's style. It has not been compared with the site's generator. The live server may also run other rules than the script it sends to browsers.

## Style the page without a component library

The page has buttons, inputs, checkboxes, tables and dialogs, and the browser provides the behavior of each. A component library brings its own look, and the page would override all of it to match [generals.io](ui.md). A library would also keep styles consistent. Stylelint and ESLint do that here by rejecting styles outside the theme. Reconsider this when the page needs a control that browsers lack, such as a searchable menu.

## Make every player a client

The first page ran the simulator in WebAssembly, and a separate Bun server hosted the same simulator for other programs. Each had its own idea of a game, a seat and a clock, and the bot had a third one for generals.io. Now one server in Rust hosts all games, and the page connects to it like any bot. The page lost branching, changing seats and maps as text, because a server that keeps time for several clients cannot rewind for one of them.

The server speaks a small subset of Socket.IO, written by hand on top of `axum`. The clients use neither namespaces nor binary data, and the framing takes less than 200 lines.

## Start every live game with one command

`shuai play` and `shuai join` were two ways to put a bot in a room, with their own options and defaults. A type for the place then decided the account, the room, the thoughts and the record in ten spots. Now `shuai play` takes a mode with its name at generals.io, and one match turns it into an address, a queue and perhaps an account. A game with an account is recorded.

Two differences had no outside reason, so they are gone. The server says whether it wants the thoughts of bots, so a bot does not need to know which server it plays on. At generals.io, a custom game without a name gets one random room for as long as the bot runs.

`shuai play` with one bot only opens the page of its server, and the page seats that bot. A bot from the command line used to sit there first, so nobody could replace it from the page. Two bots, `--games` and other servers still make the command itself a client, because no person has to be there.

A duel does not use these seats. One check in front of the rooms lets only its two players in, because a player who watched would see the whole map.

A user ID works like a password. It only goes to generals.io, or to the address in `GENERALS_IO_ENDPOINT` that came with it.

## Keep optimizer state on the Tenstorrent card

Running AdamW on the host required a gradient download and a weight upload every step. Keeping the optimizer and EMA on the card removes both transfers. The trade-off is that the host must explicitly request a checkpoint before the worker exits.

## Keep device access outside the bot

`shuai-net` holds the network and the policies. It never starts a process or a thread. Each device supplies an `Evaluator`, so every client shares the same policy.

## Run networks with OpenVINO or on the card

Shuai once had its own forward pass for processors, a second TT worker for single boards, and OpenVINO. OpenVINO [keeps up](experiments/2026-12-30-one-runtime.md) with the hand-written code, so it is now the only runtime for processors and Intel GPUs. The card trains and runs `rollout` through one worker, `shuai-train`. `raw` and `planned` do not run on it.

Each concurrent game gets its own copy of the compiled network. Sharing one was slower, because the games handed their boards to other threads. Batching boards across games would be faster still, but the batch size changes the rounding, so the same seed would no longer give the same game.

## Share one database for identities and history

A rolling filename can refer to several models over time. A restart can repeat a round. We need to know which weights played each game and which attempt produced a measurement. `shuai-store` records these relationships in the existing local Turso database. It checks conflicts in short transactions and keeps the account tables out of research exports.

The trainer publishes completed rounds as Parquet. Large weights, optimizer state and replays stay in files. DuckDB joins the measurements with a temporary export, so there is only one persistent catalog. A backup now needs both the database and the files. See [data](architecture.md#data).

## Drop the hand-written strategy

The `standard:` policy let hand-written rules decide with the predictions of the network. The network alone beat it by 187-13 with V4800, and the strategy won 6 of 128 games with a later one. As a training opponent it lost 97% of its games by the end of [the long run](experiments/2026-12-29-strategy.md). It is gone from play, search and training. Use older models as opponents through `league`. Checkpoints that saved the strategy cannot resume.

## Train only with PPO against its own models

Search targets with a replay buffer and imitation of human games were two other ways to train. PPO produced every strong network since V4800, so both are gone. Opponents come from `league` and are older weights of Shuai. Training on Human.exe or on people would fit their style and spoil them as a test.

## Start close and reward land

Training from random weights starts with the generals close together on full-size maps, moves them apart on a timed schedule and rewards changes in land and army. [Runs without close starts](experiments/2026-12-29-from-scratch.md) finished almost no games. Human games are not needed to begin, so they stay off by default. The planned opening is on by default, and `skip_opening=true` turns it off.

A run that rewards only the result needs `gated_curriculum`, because on a timed schedule both seats learned to pass.

## Tag weights with their inputs

One input of the network once held a turn feature and now says which seat wins a tie. The file names that meaning, and every reader encodes the inputs that the weights expect. A file without a name keeps the older meaning, so V4800 still plays as it did.

## Promote only with a paired match

A new model replaces the reference after `scripts/promote.py` accepts it on unseen maps, with and without the planned opening. Training metrics cannot decide this. GeoViT r400 finished 99% of its training games with a winner and still lost all 128 games against V4800 without the planned opening.
