# Shuai

Shuai is a [generals.io](https://generals.io) bot named after 帥, the general in Chinese chess. It captures as much land as possible in the opening, with a plan that is nearly always proven optimal. Once it finishes the plan, it surrenders. A second bot, the fighter, plays whole matches against one opponent.

Shuai is an independent project, unaffiliated with generals.io.

## Play against Shuai

The bot connects to the live server. Use a separate account for the bot and keep its user ID private.

1. Open generals.io with the bot account and set a username. In your browser's Network panel, look for a Socket.IO message like `42["stars_and_rank","your-user-id"]`.
2. Set `GENERALS_IO_USER_ID` to that ID in your terminal. To reuse a private room, set `GENERALS_IO_ROOM` to its room ID. Otherwise Shuai picks a new room for each match.
3. Run `cargo run --bin shuai`. Open the room URL from the log with your player account.

Set `GENERALS_IO_BOT=fighter` to play whole matches instead of openings. To play with the network, set it to `shuai` and set `SHUAI_NETWORK` to the file with its weights.

Press Ctrl+C to stop. If a match is in progress, Shuai tries to surrender before disconnecting. Set `RUST_LOG=shuai=debug` to see each attack and why the bot waits between moves.

A lost connection ends the session. Restart the bot to join again.

## Play offline

The simulator in `crates/shuai-sim` follows the rules of generals.io. The lab is a page for experiments with it. Install [Bun](https://bun.sh/docs/installation) and [just](https://just.systems/man/en/packages.html), then start it.

```sh
cd web && bun install && cd ..
just serve
```

Open `http://127.0.0.1:8080` to play against the fighter. With a network in `networks/shuai.safetensors`, you can also choose `shuai`. The game is paused at first. Press space to play in real time, or the period key to play one turn.

- Go back to any turn, then branch from it to try something else.
- Change who plays each side, or look through the fog of one player.
- Show what the network thinks of any position: where it expects the general, its best moves and the chance to win.
- Start from a seed, a map you write as text, a `.gior` file or a replay ID from generals.io.

The address of the page starts the same game again, so you can bookmark it. Your own moves are only in the replay file, which you can save and open.

To compare two bots, let them play many games. The result lists the address of each game that the first bot did not win, up to ten.

```sh
just arena fighter expander 200
```

To test the bot with its real connection, let it join a room of the local server. A room named after a simulated bot, such as `expander`, starts against that bot. Any other room waits for a second client. The lab lists the replays, which are saved in `replays/`.

```sh
GENERALS_IO_ENDPOINT=http://127.0.0.1:8080 GENERALS_IO_USER_ID=local GENERALS_IO_ROOM=expander cargo run --bin shuai
```

## Write your own bot

A bot is a function from what a player sees to a move. Add it to a `Roster`, and it plays in the arena, in the lab and on the server.

```rust
use shuai_sim::prelude::*;

let mut roster = Roster::default();
roster.add("lazy", || Box::new(|_: &View| None));
let mut bots = ["lazy", "expander"].map(|name| roster.create(name).unwrap());
let game = play(&random_map(&[1, 2], 7), &mut bots, 2000)?;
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

`shuai-train` teaches the network of the bot `shuai`, first from recorded games and then from games against itself. The games, the losses and the optimizer are in Rust. The network runs on a [Tenstorrent](https://tenstorrent.com) card with two chips, through a Python worker that needs TTNN.

```sh
export SHUAI_PYTHON="python"  # a command with TTNN
just train imitate <folder of .gior files> imitation.safetensors 25
just train practice imitation.safetensors shuai.safetensors 480
just train compare shuai.safetensors fighter
```

The last argument of the first two is the time in minutes.

## Resources

- [Game state](docs/game-spec.md)
- [Protocol reference](docs/protocol/README.md)
- [Contributing](CONTRIBUTING.md)

## License

MIT OR Apache-2.0.
