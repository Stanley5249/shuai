# Shuai architecture

The `shuai` command is one way to use a few parts.

```text
            page (web)   bots, other clients
                  \           /
                   Socket.IO  <- the same protocol as generals.io
                       |
shuai play/serve -> Server -> Room -> Match -> Game <- arena, training
                                                |
                                             replays
```

| Part | Crate | Owns |
| --- | --- | --- |
| `Game` | `shuai-sim` | The [rules](game.md) and the state of one game. It has no clock and no network |
| `Bot` | `shuai-sim` | A function from a player's view to a move |
| `Server` | `shuai-server` | Rooms, the 500 ms clock, spectators and replay files |
| `Session` | `shuai` | One client connection, for as many matches as it plays |
| `Store` | `shuai-store` | The [data folder](#data), accounts, settings, model archive and run history |
| `Evaluator` | `shuai-net` | Where a network runs. `shuai-openvino` has the one for processors and Intel GPUs |

Every player, bot and page is a client. So a bot plays the same way on this computer and at generals.io, and a move that arrives late misses its turn in both. Only the arena and training skip the server, because they need thousands of turns per second.

A client session plays one match at a time. The client and simulator both give the bot a player's view. During training the trainer may read the full board for labels. The bot cannot. See [decisions](decisions.md) for the trade-offs.

```text
Socket.IO -> Session -> GameState -> View -> Bot -> Attack
                                      ^
       Simulator -> fog and scores ---+
```

See [game rules](game.md) for what a player can observe, [bots](#bots) for how a move reaches the server and [evaluation](evaluation.md) for training and testing.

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

A 1v1 vote times out or ends on `DisableRematch`. Before requeueing, the session sends `leave_game` and drains packets through a later `get_username` acknowledgement. A custom game reuses its room.

## Opening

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

`pixi run verus` checks with [Verus](https://github.com/verus-lang/verus), here and in CI, that `is_optimal` keeps its promise on every map. If it is true, the moves follow the rules of the game and capture `captures` tiles, and no other moves capture more. [rules.rs](../crates/shuai-sim/src/opening/rules.rs) states this promise in about 70 lines that only talk about armies on a grid. Read that file to check what the proof claims. Verus checks the rest.

The proof has five steps:

1. `Land::new` numbers every tile that the general can reach, and misses no neighbor.
2. Any sequence of moves on the grid is also a play of the planner's own rules, which name the waves.
3. `Bound` and `can_divide` never rule out a real play.
4. `settle` tries every way to continue a partial plan, so a finished search has missed no play.
5. `replay` plays the final moves by the rules of the game and counts what they capture.

Five functions stay outside the proof: `guess`, `sample` and `place` in `opening.rs`, `good_prices`, and `replay` in `settle.rs`. They only suggest prices or moves. The proof assumes nothing about their results, so a bug there can cost time or a plan but cannot make `is_optimal` wrong.

The proof does not cover three things. Verus and its standard library have to be right. The rules in `rules.rs` have to match the game, which tests check by playing the plans of 1,000 generated maps in the simulator. [CP-SAT](../crates/shuai-cpsat/README.md) also looks for better openings with its own code, and has found none. A solver timeout leaves that map unresolved. The caller has to pass the right map, so a city that the bot takes for a free tile makes the promise worthless.

## Bots

The raw [policy](../crates/shuai-net/src/bot.rs) plays the most likely move of the network. The planned policy first checks for an immediate kill or defense, then follows its opening plan. A tactical move cancels the plan. Once the opening ends, the network decides. The rollout policy keeps the checks and the opening, then compares a few likely moves in short simulated games.

A `Bot` chooses at most one attack from each `View`. The arena calls it directly. Socket.IO clients can miss turns while waiting for updates, and `Bot::watch` observes a skipped turn. In a [duel](evaluation.md#test-a-frozen-candidate), both players run in separate processes.

`play_whole_match` turns `GameState` into a `View` and sends at most one attack per turn. It skips up to four turns while the server's attack index is behind, because a second queued attack would delay every later one. A bot plays from the next update, so a late move only costs that turn.

### Observation and action contract

The encoder can use visible tiles, remembered observations, previous moves and public score history. Keep army and land totals for both players even when neither army is visible to the other. Hidden positions can supply training labels. Predictions about hidden tiles must depend only on the player view.

An attack names a source tile, a cardinal direction and a full or half move. Pass is one action for the whole board. Transform directions with the map. Mask padding and illegal moves before choosing an action. Every legal attack must round-trip through the frame. Changing the board size or feature layout requires a matching encoder, model and checkpoint format on CPU and TT.

### Network

```text
View -> Observer -> 64 tokens -> Network -> Answer -> move, win, general
          ^                                            |
          +-------------- own move -------------------+
```

`Observer` remembers a player's game: the last known terrain and armies, and how the scores changed. It only reads that player's own views, so it cannot see through the fog. `Frame` turns the map and places it on a board of 24x24 tiles. Shuai makes no move if either dimension exceeds 24 or the game has more than two players. Each token holds 3x3 tiles and the numbers that describe the whole game.

[The encoder](../crates/shuai-net/src/observer/encode.rs) reads the memory that `Observer` updates from player views. It can encode the same observation in another `Frame` without changing that memory.

`Network` is a transformer without biases or trained norms, which keeps the backward pass short. For each token it answers eight moves per tile, where the general and the opponent's land may be, and its share in the pass and in the chance to win. The rollout policy samples hidden positions from these predictions. No policy receives the true location.

`shuai` runs the forward pass with OpenVINO, on the processor, an Intel GPU or both. On the Tenstorrent card, `shuai-train` owns the chips for [training](evaluation.md#train) and for `rollout`. The [weight reader](../crates/shuai-net/src/network/weights.rs) checks the shape and observation schema when loading a network. `Network` also has a [reference implementation in Rust](../crates/shuai-net/src/network/reference.rs). Tests compare OpenVINO with it, and no bot plays with it.

### Training

`managed` saves the launch options and checks the input files on resume. [PPO](../crates/shuai-train/src/ppo.rs) owns the training options and the order of each round. PPO and rollout share the [code that builds starting positions](../crates/shuai-train/src/starts.rs). Only PPO tracks curriculum progress and restores games from a checkpoint.

PPO prepares the update and coverage rows. The recorder writes them alongside the game records and publishes the round with one directory rename.

## Server and page

`Server` speaks the part of the Socket.IO protocol that generals.io clients use. One task owns all rooms and matches, and every client, clock and connection sends messages to it. So no state needs a lock.

```text
connection -> Event -+
clock ------> Tick --+-> rooms task -> Match -> Game
                     |                   |
connection <- packets <------------------+
```

A few events are additions. `watch_private` lets a client watch a room and see the whole map. `visit_private` does the same while the room has a running game, and otherwise joins the room as a player. The page sends it, because our bots start again by themselves and play only against one opponent.

The [rooms task](../crates/shuai-server/src/rooms.rs) dispatches each message. `lobby` tracks members, votes and notifications. `seats` starts and stops bots. `matches` handles spectators and starts and ends games.

A room has two seats that the page can fill. `give_seat` puts one of the `offers` in a seat or leaves it open, and `take_seat` puts the client there. The rooms task keeps the seat, and `shuai` loads the bot, which then joins like any client. It plays every game of the room until someone takes its seat or no person has been in the room for ten seconds. A person or another client who joins a full room also takes the place of such a bot. Only the server knows which clients it seated, so a bot from another command stays. A browser on another site cannot reach the server, because it could start bots.

`game_start` asks for `bot_thoughts` with `wants_thoughts`, except in a duel, and a client gets them after `show_thoughts`. The server keeps them with the replay, in `replays/<id>.thoughts.jsonl`. At generals.io nobody asks, so `shuai play` writes that file itself. The server ignores what it does not know, so clients of the official server work unchanged.

The page has one kind of data, a `Frame`. `advance` makes the next frame from a `game_update`. A live game keeps the newest frame. A replay holds the updates a spectator would have seen. [Playback](../web/src/game/playback.svelte.ts) picks the update and indexes bot reports by turn and player. [ReplayFrames](../web/src/game/history.ts) decodes updates on demand. It keeps every 32nd frame so a rewind needs at most 31 updates. Each checkpoint includes the history of fallen generals. [Board](../web/src/components/Board.svelte) applies the selected player's fog without changing the stored frame.

```text
Room (connecting -> lobby -> playing -> over) -> Live -> Frame -+
                                                                +-> Board
GET /api/replays/<id> -> Playback ---------------------> Frame -+
```

`Room` is the only owner of the socket and the only place that changes the stage. The page lists the running games of the server and the games in the `replays` folder, where the arena saves up to ten losses or draws.

See [the UI guide](ui.md) for controls, layout and styling.

## Data

Run `cargo shuai storage paths` to find local data, disposable caches and temporary space. `SHUAI_DATA` selects an isolated data folder. Keep working files outside the checkout. Writers stage files beside their destinations so a rename can publish a complete file.

| Path | Holds |
| --- | --- |
| `shuai.db` | Accounts, settings, [models](models.md), names, sources, parents, runs, attempts and game results |
| `backups/` | Private snapshots of accounts and settings only |
| `models/` | One read-only inference file per SHA-256 |
| `training/<id>/` | Resume state, current weights, snapshots and round tables |
| `pools/` | Map pools and human replays for training and evaluation |
| `runs/<run>/` | Replays, map samples and arena measurements |
| `replays/` | Games listed on the page |

Runs from before 2026-12-30 keep only merged tables of rounds, updates, gradients, games, players and metrics. Their states, moves and sampled decisions are gone, so read these tables with `read_parquet` instead of `recording.sql`. `training/2026-12-26` holds early runs that had no ID.

| Pool | Holds |
| --- | --- |
| `pools/dev_maps.json`, `pools/train_maps.json` | Replay maps for development games and for the starts of training |
| `pools/ladder/` | Ladder maps for formal duels, with their replays. Never train on them |
| `pools/training/` | The replays for training and their index |

[The analysis views](../scripts/catalog.sql) use a temporary, account-free export. Run `uv run scripts/sql.py "FROM scores"` to query them. See [the storage decision](decisions.md#share-one-database-for-identities-and-history).

Back up the entire private data directory with writers stopped. Keep `shuai.db` and its WAL together. Restore to the same location because historical records include absolute paths. A research export from `cargo shuai storage export` includes metadata only. Restore the weights and run folders before piping the export into `cargo shuai storage import`. Repeating an import checks for conflicts. Run `cargo shuai storage verify` to rehash the archive. If the database is damaged, preserve it and its WAL before attempting recovery.

To move the accounts and defaults to another computer, pipe one into the other. An import never replaces anything.

```sh
shuai account export | ssh <host> shuai account import
```

## Vocabulary

| Term | Meaning |
| --- | --- |
| seat | A place in a game. In a room, a person can give one of the first two to a bot |
| spectator | A client that sees the whole map of a room and cannot move |
| frame | The board of one turn as the page shows it |
| match | One played game, from `game_start` to `game_over`. Session and gameplay use this |
| game | The server's word for a match, kept in its events and in `GameState` |
| room | A private game lobby, named by its `room_id`. It outlives a match |
| matchmaking queue | Where a session waits for a match. `QueueMode` says which: the room of a custom game or the 1v1 queue |
| custom, 1v1 | The modes of `shuai play`, with their names at generals.io. A custom game has a room, on any server |
| ladder | The ranking of 1v1 games at generals.io, which counts stars. Pools hold its maps |
| pool | A file of maps from real games, for `--pool`. Generated maps are `random` or `spanning-tree` |
| model | An archived network, named by its digest or a pinned name |
| snapshot | A model that a training run saves along the way |
| checkpoint | What a training run needs to `resume`. It cannot play |
| rollout | The policy that plays short games before it decides |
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
| opening | The first 50 turns of a game, which the planner can plan as a whole |
| phase | A part of Session's lifecycle: queue, match, rematch |
| surrender | Giving up the match on the server, at most once, through `SurrenderOnce` |
| leave | Sending `leave_game` and discarding what the match still sends, up to a later acknowledgement |
| abandon | Gameplay giving up on a match it cannot continue: `MatchError::Abandon` |
