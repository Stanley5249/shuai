# Shuai design

Shuai plays one match at a time. [Decisions](decisions.md) explains the trade-offs.

| Crate | Owns |
| --- | --- |
| `shuai-client` | [Protocol](protocol/README.md) payloads, decoding, server rejections and client commands |
| `shuai-cpsat` | [Opening schedules](formulation/opening.md) over a graph |
| `shuai-sim` | The game rules offline: turns, fog, server updates and replay files |
| `shuai-sim-wasm` | The simulator as a WebAssembly module that takes and returns JSON |
| `web` | A local Socket.IO server over that module, and the web client |
| `shuai` | [Game state](game-spec.md), session policy, gameplay and the executable |

The binary, examples and tests share the application library. The default `opening` feature links the solver and OR-Tools. The attack probe runs without it.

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

`play_opening` waits for a usable map, then runs one solver off the async receive path. It accepts feasible and optimal schedules. Its loop handles server messages, solver completion, one pending send, deadlines and shutdown. It measures local decisions against a 300 ms target and records misses separately from late moves.

`Execution` applies the [attack queue rules](protocol/attack-queue.md) without I/O. Opening waits for server progress before surrendering and keeps receiving until match exit. Cancellation requests a native solver stop and waits for the worker. A worker that outlives its grace period stops the session.

The [live match example](../crates/shuai/examples/live_match/room.rs) runs several gameplay functions in one private room and checks match counts and replay IDs.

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
| plan | The solver's paths for one opening |
| path | One army's route in a plan, with a start turn |
| move | One step of a path, from a tile to a neighbor |
| attack | The command that submits a move |
| opening | The Opening bot's work at a match's start: solve a plan, execute it, then surrender |
| phase | A part of Session's lifecycle: queue, match, rematch |
| stage | A part of one opening: `Stage` |
| surrender | Giving up the match on the server, at most once, through `SurrenderOnce` |
| leave | Sending `leave_game` and discarding what the match still sends, up to a later acknowledgement |
| abandon | Gameplay giving up on a match it cannot continue: `MatchError::Abandon` |
