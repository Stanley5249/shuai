# Shuai design

Shuai plays one match at a time. [Decisions](decisions.md) explains the trade-offs.

| Crate | Owns |
| --- | --- |
| `shuai-client` | [Protocol](protocol/README.md) payloads, decoding, server rejections and client commands |
| `shuai-cpsat` | [Opening schedules](formulation/opening.md) over a graph, as a CP-SAT model that the bot does not use |
| `shuai-sim` | The game rules offline: turns, fog, server updates, replay files, the opening planner and bots |
| `shuai-sim-wasm` | The simulator as a WebAssembly module that takes and returns JSON |
| `web` | A local Socket.IO server over that module, and the web client |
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

`play_opening` waits for a usable map and plans once on a blocking thread, which takes half a second at most. It cannot use that time to move, because a good first path waits for more armies than that. Its loop then handles server messages, one pending send, deadlines and shutdown. It measures local decisions against a 300 ms target and records misses separately from late moves.

`plan_opening` is a depth-first search over paths from the general. It drops a branch once the armies, turns and free tiles near the general that are left cannot reach the wanted land. When no branch is left, the plan before it is proven optimal. The search counts steps instead of time, so a map always gives the same plan.

`Execution` applies the [attack queue rules](protocol/attack-queue.md) without I/O. Opening waits for server progress before surrendering and keeps receiving until match exit.

The [live match example](../crates/shuai/examples/live_match/room.rs) runs several gameplay functions in one private room and checks match counts and replay IDs.

## Fighter

`Fighter` in `shuai-sim` decides one move from each `View`, so it plays the same in the arena, in the local server and through `play_fighter`. Its `Memory` keeps what the fog hides again and guesses where the opponent's general is. After the planned opening, every round of 50 turns collects one army, pushes it toward that guess and spends the other moves on land. Defense comes first.

`play_fighter` turns `GameState` into a `View` and sends at most one attack per turn. It skips up to four turns while the server's attack index is behind, because a second queued attack would delay every later one. It keeps no plan to prove, unlike `Execution`.

## Vocabulary

| Term | Meaning |
| --- | --- |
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
| path | One army's route in a plan, with a start turn |
| move | One step of a path, from a tile to a neighbor |
| attack | The command that submits a move |
| opening | The Opening bot's work at a match's start: plan it, execute the plan, then surrender |
| phase | A part of Session's lifecycle: queue, match, rematch |
| stage | A part of one opening: `Stage` |
| surrender | Giving up the match on the server, at most once, through `SurrenderOnce` |
| leave | Sending `leave_game` and discarding what the match still sends, up to a later acknowledgement |
| abandon | Gameplay giving up on a match it cannot continue: `MatchError::Abandon` |
