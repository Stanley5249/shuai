# Shuai design

Shuai plays one match at a time. [Decisions](decisions.md) explains the trade-offs.

| Crate | Owns |
| --- | --- |
| `shuai-client` | [Protocol](protocol/README.md) payloads, decoding, server rejections and client commands |
| `shuai-cpsat` | [Opening schedules](formulation/opening.md) over a graph, as a CP-SAT model that the bot does not use |
| `shuai-sim` | The game rules offline: turns, fog, server updates, replay files, the sandbox, the opening planner and bots |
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

`plan_opening` builds a plan from its last wave to its first. It asks for the most captures that a round allows, then for one less, until it finds a plan. For each count it does three things:

1. A beam search looks for any plan. It keeps the best few partial plans for each number of captures and passes so far, and finds a plan on nearly every map.
2. If it finds none, `refute` tries to prove that the count is impossible. `Bound` gives an upper limit for a group of plans. While the limit is too high, `refute` divides the plans by the wave that captures one tile, and looks at both parts.
3. With tile weights, a beam search looks for a more valuable plan at that count. More land always beats weights, and nothing claims that the weights are the highest possible.

The search uses simpler rules than the game, where an army can divide in any way. These rules allow every real move, so nothing beats the best plan under them. `moves::play` then turns the waves into real moves of a whole or half army. If it cannot, the search drops that plan and `is_optimal` stays false. `refute` counts the parts it looks at instead of time, so a map always gives the same plan.

`just prove` checks the rules behind this with [Verus](https://github.com/verus-lang/verus):

| Claim                                                              | Checked by |
| ------------------------------------------------------------------ | ---------- |
| No play has a larger wave than `Target::most_entered` allows       | Proof      |
| A wave leaves the general through one neighbor and stays connected | Proof      |
| A wave passes only tiles that earlier waves captured               | Proof      |
| Prices in `Bound` never make a plan look worse than it is          | Proof      |
| `Target`, `Later` and `moved` compute what the proofs use          | Proof      |
| `Bound` adds up its tables correctly                               | Tests      |
| The search skips no plan that could win                            | Tests      |
| The moves are legal and capture the land                           | Tests      |

The tests compare plans with a brute-force search over the real rules on small maps, and replay the moves in the simulator.

`Execution` applies the [attack queue rules](protocol/attack-queue.md) without I/O. `observe` settles the moves that an update shows as run, and `next_step` decides whether another one may go out, with at most two in flight. Opening waits for server progress before surrendering and keeps receiving until match exit.

The [live match example](../crates/shuai/examples/live_match/room.rs) runs several gameplay functions in one private room and checks match counts and replay IDs.

## Fighter

`Fighter` in `shuai-sim` decides one move from each `View`, so it plays the same in the arena, in the lab and through `play_fighter`. Its `Memory` keeps what the fog hides again and guesses where the opponent's general is. After the planned opening, every round of 50 turns collects one army, pushes it toward that guess and spends the other moves on land. Defense comes first.

`play_fighter` turns `GameState` into a `View` and sends at most one attack per turn. It skips up to four turns while the server's attack index is behind, because a second queued attack would delay every later one. It keeps no plan to prove, unlike `Execution`.

## Lab

The simulator is for experiments on this computer, so it is a [chosen subset](decisions.md#simulate-for-experiments) of generals.io.

```text
address -> readStart -> Lab -> Sim (JSON) -> Sandbox -> Game
                         |                      |
                       board               bots, Replay
```

`Sandbox` owns one game and its timeline. `Timeline::Live` holds the game with its bots, and `Timeline::Past` holds a recording at one of its turns. `seek` makes the timeline past. Playing on from the last turn, or `branch` from an earlier one, makes it live again. Commands need the last turn, so nobody changes the past by accident.

A recording keeps moves instead of boards. Going back plays it again from the start, which takes a few milliseconds. Going live shows each new bot every view up to that turn, so it remembers what it saw. Bots decide from their views alone, so a branch repeats the original until someone acts differently.

The browser runs the module, so the lab needs no server to play. The page's address holds the players, teams and seed or map. A link or a reload therefore starts the same game, and `arena` prints such links for the games its first bot did not win.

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
