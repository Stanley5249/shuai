# Shuai design

Shuai plays one match at a time. [Decisions](decisions.md) explains the trade-offs.

| Crate | Owns |
| --- | --- |
| `shuai-client` | [Protocol](protocol/README.md) payloads, decoding, server rejections and client commands |
| `shuai-cpsat` | [The rules of openings](formulation/opening.md) as a CP-SAT model, which checks the planner. The bot does not use it |
| `shuai-sim` | The game rules offline: turns, fog, server updates, replay files, the sandbox, the opening planner and bots |
| `shuai-net` | The network of the bot `shuai`: what it reads, what its answers mean, the `Evaluator` trait and a forward pass for the CPU |
| `shuai-train` | Training from recorded games and from self-play, on a Tenstorrent card |
| `tt-shuai` | Tenstorrent-native Python package and Metalium C++ kernels for on-device training, reduction, `AdamW` + EMA and single-chip inference |
| `shuai-sim-wasm` | One sandbox as a WebAssembly module that takes and returns JSON |
| `web` | The lab, a page that runs that module, and a local server for bots that speak the protocol |
| `shuai` | [Game state](game-spec.md), session policy, gameplay and the executable |

The binary, examples and tests share the application library.

## One receiver per session

```text
Session::run
  queue -> gameplay -> rematch or leave -> queue
              ^           |
              +-----------+  early game_start
```

`Session` owns the sender and the only Socket.IO receiver. Each phase borrows the receiver in turn. Queue and rematch pass the start data they already read to gameplay. A rematch can start before the vote returns.

`next_message` decodes packets and reports connection changes. `GeneralsIoMessage` distinguishes an unknown name from a malformed known event. `GeneralsIoEvent::into_result` identifies server rejections. An empty or null `error_set_username` means success. The application converts typed errors to diagnostics.

`session::next_event` skips advisory events and unknown names, logs noncritical decoding failures and stops on malformed critical events or a lost connection. Each match starts with fresh state. Gameplay applies every map diff in order, including updates on the same turn.

## Match handoff

`Session::run` takes an async gameplay function. Its `MatchContext` carries the start data, borrowed receiver, sender, shutdown token and shared `SurrenderOnce`.

| Gameplay outcome | Session action |
| --- | --- |
| `Ok(())` after `GameOver` | Try a rematch in 1v1. Leave and rejoin in a private room. |
| `MatchError::Abandon` | Surrender once. Require confirmation before requeueing. |
| `MatchError::Eliminated` | Leave after `GameLost` without a timely `GameOver`. Skip rematch. |
| `MatchError::Fatal` | Clean up and stop. Unclassified reports take this path. |
| Shutdown | Stop queueing even if gameplay also returned success. Attempt surrender if needed, disconnect, drain and join within the cleanup deadline. |

A 1v1 vote times out or ends on `DisableRematch`. Before requeueing, the session sends `leave_game` and drains packets through a later `get_username` acknowledgement. Fixed private rooms reuse their ID. Random private rooms get a fresh ID per match.

## Opening

`play_opening` waits for a usable map and plans once on a blocking thread. That takes less than half a second on most maps and about two seconds on the hardest ones. A few openings move on turn 2, so a slow plan can start late. Its loop then handles server messages, one pending send, deadlines and shutdown. It measures local decisions against a 300 ms target and records misses separately from late moves.

`plan_opening` asks for the most captures that a round allows, then for one less, until it finds a plan. A plan is a list of waves. A wave is the armies that leave the general at once. For each count, `plan_opening` does three things:

1. A beam search looks for any plan. It builds plans from the last wave to the first, and keeps the best few partial plans for each number of captures and passes so far. It finds the final plan on nearly every map.
2. If the beam search finds none, `settle` goes through all plans, also from the last wave to the first. For each tile it tries three things: the wave captures the tile, passes it or leaves it out. If nothing is left at the end, the count is impossible.
3. With tile weights, a beam search looks for a more valuable plan at that count. More land always beats weights, and nothing claims that the weights are the highest possible.

There are far too many plans to list, so `settle` has to drop most of them early. It drops a partial plan when no play of the game can end like it, for one of three reasons:

- `Bound` gives an upper limit for all plans that end like this one, and the limit is too low.
- The general can no longer reach enough tiles.
- `can_divide` shows that an army would have to split in a way that the game does not allow. A move takes all armies but one, or half of them.

If `settle` reaches a complete plan that the game cannot play, it goes on, but `is_optimal` stays false. No generated map has shown such a plan.

`settle` counts its steps instead of the time, so a map always gives the same plan. If the steps run out, the plan stays and `is_optimal` is false. With the budget of the bot, that happens on 5 of 20,000 generated maps. Without a limit, all 20,000 are proved.

### What is proved

`just prove` checks with [Verus](https://github.com/verus-lang/verus), here and in CI, that `is_optimal` keeps its promise on every map. If it is true, the moves follow the rules of the game and capture `captures` tiles, and no other moves capture more. [rules.rs](../crates/shuai-sim/src/opening/rules.rs) states this promise in about 70 lines that only talk about armies on a grid. Read that file to check what the proof claims. Verus checks the rest.

The proof has five steps:

1. `Land::new` numbers every tile that the general can reach, and misses no neighbor.
2. Any sequence of moves on the grid is also a play of the planner's own rules, which name the waves.
3. `Bound` and `can_divide` never rule out a real play.
4. `settle` tries every way to continue a partial plan, so a finished search has missed no play.
5. `replay` plays the final moves by the rules of the game and counts what they capture.

Five functions stay outside the proof: `guess`, `sample` and `place` in `mod.rs`, `good_prices`, and `replay` in `settle.rs`. They only suggest prices or moves. The proof assumes nothing about their results, so a bug there can cost time or a plan but cannot make `is_optimal` wrong.

The proof does not cover three things. Verus and its standard library have to be right. The rules in `rules.rs` have to match the game, which tests check by playing the plans of 1,000 generated maps in the simulator. [CP-SAT](formulation/opening.md) also looks for better openings with its own code, and has found none. The caller has to pass the right map, so a city that the bot takes for a free tile makes the promise worthless.

`Execution` applies the [attack queue rules](protocol/attack-queue.md) without I/O. `observe` settles the moves that an update shows as run, and `next_step` decides whether another one may go out, with at most two in flight. Opening waits for server progress before surrendering and keeps receiving until match exit.

The [live match example](../crates/shuai/examples/live_match/room.rs) runs several gameplay functions in one private room and checks match counts and replay IDs.

## Bots

A `Bot` chooses at most one attack from each `View`. The arena and lab call it directly. Socket.IO clients can miss turns while waiting for updates. A `Roster` starts empty and lets each program register bots by name; Shuai itself only registers `shuai`. In a [duel](evaluation.md#test-a-frozen-candidate), both players run in separate processes and the server loads no bot weights. `Bot::watch` observes a skipped turn. `Bot::replay` rebuilds the bot's decisions before play resumes from a recording.

`play_whole_match` turns `GameState` into a `View` and sends at most one attack per turn. It skips up to four turns while the server's attack index is behind, because a second queued attack would delay every later one. It keeps no plan to prove, unlike `Execution`.

## Network

```text
View -> Observer -> 64 tokens -> Network -> Answer -> move, win, general
          ^                                            |
          +-------------- own move -------------------+
```

`Observer` remembers a player's game: the last known terrain and armies, and how the scores changed. It only reads that player's own views, so it cannot see through the fog. `Frame` turns the map and places it on a board of 24x24 tiles. Each token holds 3x3 tiles and the numbers that describe the whole game.

`Network` is a transformer without biases or trained norms, which keeps the backward pass short. For each token it answers eight moves per tile, where the general and the opponent's land may be, and its share in the pass and in the chance to win. The trainer uses hidden state to grade predictions. The standard policy can use the predicted general location. It never receives the hidden location as input.

`shuai-train` runs the Rust simulator, encoding and loss grading on the host and delegates neural forward, backward, multi-chip reduction, gradient clipping, `AdamW` and EMA updates to `tt_shuai.worker` over shared memory. FP32 master weights, EMA weights and optimizer moments stay on the Tenstorrent device in a flat tile-aligned layout, so training steps transfer no weights or gradients over PCIe. Custom Metalium C++ kernels fuse residual RMS normalization, 64-token multi-head attention, L1-resident K-split outer products and the `AdamW` + EMA + BF16 weight refresh step. Full FP32 optimizer state can be saved and restored via `SHUAI_CHECKPOINT` and `SHUAI_RESUME`. For live matches, `shuai` keeps the CPU `Network` as reference and accepts `SHUAI_BACKEND=tt` to run single-chip traced inference (`tt_shuai.infer`) through the `Evaluator` trait while keeping `shuai-net` free of I/O for WebAssembly.

`imitate` learns the moves of recorded games. It leaves out passes after turn 30 and games that someone did not play. People stop when they give up, and a network that learned this never moved. `practice` continues from a checkpoint for a time budget. `self-play` starts from a random network and runs a fixed number of rounds. Both use PPO and keep the quarter of positions with the most surprising results. An unfinished game at the turn limit uses its last value estimate. Report these truncations separately from decisive games.

## Lab

The simulator is for experiments on this computer, so it is a [chosen subset](decisions.md#simulate-for-experiments) of generals.io.

```text
address -> readStart -> Lab -> Sim (JSON) -> Sandbox -> Game
                         |                      |
                       board               bots, Replay
```

`Sandbox` owns one game and its timeline. `Timeline::Live` holds the game with its bots, and `Timeline::Past` holds a recording at one of its turns. `seek` makes the timeline past. Playing on from the last turn, or `branch` from an earlier one, makes it live again. Commands need the last turn, so nobody changes the past by accident.

A recording keeps moves instead of boards. Going back plays it again from the start, which takes a few milliseconds. Going live shows each new bot every view up to that turn, so it remembers what it saw. Bots decide from their views alone, so a branch repeats the original until someone acts differently.

The browser runs the module, so the lab needs no server to play. The page's address holds the players, teams and seed or map. A reload starts a new game on the same map. `arena` saves up to ten losses or draws in `replays/` and links to those recordings. First and Second identify the checkpoints in command-line order, even when they swap seats.

`Rooms` and `Match` in `web/server` offer the part of the protocol that `Session` uses in private rooms. They check the real bot end to end, and the lab opens the replays they save.

The lab follows the [design language](design-language.md) of generals.io. Its look has three layers, and lint keeps them apart.

| Layer | Holds |
| --- | --- |
| `theme.css`, and `theme.ts` for the board | Every color, size and space, as the only raw values |
| `parts.css` | Each part, such as a button or a table, styled once with those values |
| Components | Where the parts go, without a look of their own |

To give a screen something new, read the design language first, then change the theme or a part.

## Vocabulary

| Term | Meaning |
| --- | --- |
| lab | The page that plays, rewinds, branches and replays simulated games |
| branch | To forget the turns after the shown one and continue from there |
| match | One played game, from `game_start` to `game_over`. Session and gameplay use this |
| game | The server's word for a match, kept in its events and in `GameState` |
| room | A private game lobby, named by its `room_id`. It outlives a match |
| matchmaking queue | Where a session waits for a match. `QueueMode` says which |
| attack queue | The server's list of submitted moves for a player |
| turn | The server's tick counter, the `turn` of an update, at every game speed |
| tick | One step of that counter, used when counting a duration |
| attack index | How far the server has taken moves from the attack queue |
| acknowledgement | A Socket.IO reply to a request. An attack index is not one |
| plan | The timed moves of one opening |
| wave | An army that leaves the general at once in a plan, and every tile it enters |
| capture | Entering a tile that nobody owns |
| pass | Entering a tile that an earlier wave captured |
| move | One step of a wave, from a tile to a neighbor |
| attack | The command that submits a move |
| opening | The Opening bot's work at a match's start: plan it, execute the plan, then surrender |
| phase | A part of Session's lifecycle: queue, match, rematch |
| stage | A part of one opening: `Stage` |
| surrender | Giving up the match on the server, at most once, through `SurrenderOnce` |
| leave | Sending `leave_game` and discarding what the match still sends, up to a later acknowledgement |
| abandon | Gameplay giving up on a match it cannot continue: `MatchError::Abandon` |
