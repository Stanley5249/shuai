# Shuai

Shuai is a [generals.io](https://generals.io) bot named after 帥, the general in Chinese chess. It plays whole 1v1 matches from a neural network and ships with a local simulator, lab UI, and training stack.

Shuai is an independent project, unaffiliated with generals.io.

## Play against Shuai

The bot connects to the live server. Use a separate account for the bot and keep its user ID private.

1. Open generals.io with the bot account and set a username. In your browser's Network panel, look for a Socket.IO message like `42["stars_and_rank","your-user-id"]`.
2. Set `GENERALS_IO_USER_ID` to that ID in your terminal. To reuse a private room, set `GENERALS_IO_ROOM` to its room ID. Otherwise Shuai picks a new room for each match.
3. Put weights at `networks/shuai.safetensors` (or set `SHUAI_NETWORK`) and run `cargo run --bin shuai`. Open the room URL from the log with your player account.

Press Ctrl+C to stop. If a match is in progress, Shuai tries to surrender before disconnecting. Set `RUST_LOG=shuai=debug` to see each attack and why the bot waits between moves.

A lost connection ends the session. Restart the bot to join again.

## Play offline

See the [game rules](docs/game.md) and [evaluation protocol](docs/evaluation.md) to verify the simulator or compare bots.

The simulator in `crates/shuai-sim` follows the rules of generals.io. The lab is a page for experiments with it. Install [Bun](https://bun.sh/docs/installation) and [just](https://just.systems/man/en/packages.html), then start it.

```sh
cd web && bun install && cd ..
just prod
```

Open `http://127.0.0.1:8080` to play against `Shuai` with weights in `networks/shuai.safetensors`. The Lab separates live Play mode (official generals.io key bindings, turn counter in the top left) from Replay mode (timeline scrubber, step keys, and branching).

- Switch between live Play and Replay at any time, or branch from any earlier turn.
- See and change who plays each seat, or inspect one player's fog of war.
- Show what Shuai thinks of any position: where it expects the general, its top moves, and win probability.
- Start from a seed, a text map, a `.gior` file, or a replay ID from generals.io.

The address of the page starts the same game again, so you can bookmark it. Your own moves are only in the replay file, which you can save and open.

To compare two Shuai checkpoints:

```sh
cargo run --release --example arena -- networks/a.safetensors networks/b.safetensors 200
```

To test Shuai or an external bot (such as Human.exe) over Socket.IO, connect it to a room on the local server. A room named `shuai` starts a match against Shuai. Any other room waits for a second client. The Lab lists replays saved in `replays/`.

```sh
GENERALS_IO_ENDPOINT=http://127.0.0.1:8080 GENERALS_IO_USER_ID=local GENERALS_IO_ROOM=shuai cargo run --bin shuai
```

## Write your own bot

A bot is a function from what a player sees to a move. Add it to a `Roster`, and it plays in the simulator, in the Lab, and on the server.

```rust
use shuai_sim::prelude::*;

let mut roster = Roster::default();
roster.add("lazy", || Box::new(|_: &View| None));
roster.add("still", || Box::new(|_: &View| None));
let mut bots = ["lazy", "still"].map(|name| roster.create(name).unwrap());
let game = play(&random_map(&[1, 2], 7), &mut bots, 10)?;
```

Implement the `Bot` trait instead if your bot decides slowly, because `watch` then restores its memory without new decisions. A bot in another language can speak the generals.io protocol to the local server, in a room named after its opponent.

To control the connection yourself, pass an async function to `Session::run`. Shuai calls it once per match with a `MatchContext`. The [idle bot](crates/shuai/examples/live_match/room.rs) waits for the match to end. [`play_whole_match`](crates/shuai/src/whole_match.rs) plays any `Bot` on a server.

To reuse the session and game state, add the library.

```sh
cargo add --git https://github.com/Stanley5249/shuai shuai
```

For typed events and commands alone, use `shuai-client`.

```sh
cargo add --git https://github.com/Stanley5249/shuai shuai-client
```

## Train a network

Start [self-play](docs/evaluation.md#train) from random weights on a two-chip [Tenstorrent](https://tenstorrent.com) card. Install the Python environment in `tt-shuai` with `pixi install` (or set `SHUAI_PYTHON` to a Python executable with TTNN). This example runs 12 rounds and compares two policies using the resulting weights.

```sh
out=$(mktemp -d)
cargo run --release -p shuai-train -- self-play 731 "$out/model.safetensors" 12
REPLAYS="$out/dev" cargo run --release --example arena -- "search:$out/model.safetensors" "raw:$out/model.safetensors" 20
```

The live client uses CPU inference by default. Set `SHUAI_BACKEND=tt` for one Wormhole chip. See [continuing training](docs/evaluation.md#continuing-training) before reusing a checkpoint.

Use [paired Socket.IO games](docs/evaluation.md#test-a-frozen-candidate) for external evaluation.

## Resources

- [Research ideas and open questions](docs/ideas/README.md)
- [Game rules and observations](docs/game.md)
- [How Shuai plays](docs/architecture.md#bots)
- [Lab controls and styling](docs/ui.md)
- [Protocol reference](docs/protocol/README.md)
- [Contributing](CONTRIBUTING.md)

## License

MIT OR Apache-2.0.
