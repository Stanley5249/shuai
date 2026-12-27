# Shuai

Shuai is a [generals.io](https://generals.io) bot named after 帥, the general in Chinese chess. It plays whole 1v1 matches from a neural network and comes with a simulator, a local server with a page, and a training stack.

Shuai is an independent project, unaffiliated with generals.io.

## Play

Install [Bun](https://bun.sh/docs/installation) and [just](https://just.systems/man/en/packages.html). Then play against the weights of a network.

```sh
cd web && bun install && cd ..
just shuai play path/to/model.safetensors
```

This starts a server on your computer, connects the bot and opens the page in your browser. Press Force Start there. The page looks and plays like generals.io, and "Show Bot Thoughts" draws where the bot expects your general and which moves it prefers.

`just shuai` builds the page and then runs the `shuai` command. Name two bots to watch them play each other.

| Command | What it does |
| --- | --- |
| `just shuai play [bot]...` | Play against a bot, or watch several |
| `just shuai join [bot]` | Let a bot join a room, on this computer or at generals.io |
| `just shuai serve` | Run only the server and its page |
| `just shuai arena <bot> <bot>...` | Compare a bot with others at full speed, without a server |
| `just shuai duel <bot> <bot> --seed <seed>` | Play [formal games](docs/evaluation.md#test-a-frozen-candidate) between processes and audit them |
| `just shuai config` | Show the default account, bot and room, or change one |
| `just shuai account` | Manage the generals.io accounts of the bots |

Every command takes the same `<bot>`, a network with an optional policy before it. `just shuai directory` prints the folder where Shuai keeps its data. Put `V4800.safetensors` in its `networks` folder and the name `V4800` is enough. After `just shuai config bot V4800`, `just shuai play` needs no name either.

| Bot                       | How it plays                                                       |
| ------------------------- | ------------------------------------------------------------------ |
| `V4800`                   | The most likely move of the network. The same as `raw:V4800`       |
| `planned:V4800`           | The network with a planned opening and tactical checks             |
| `standard:V4800`          | Adds a hand-written strategy, which only helps weaker networks     |
| `rollout[games=64]:V4800` | Plays likely moves forward on a Tenstorrent card before it decides |

The page also lists saved replays and opens `.gior` files and replay IDs from generals.io. `--device tt` moves the network to one Wormhole chip.

## Play at generals.io

The bot needs its own account. A username is permanent.

```sh
just shuai account add "My Bot"
just shuai account register "My Bot"
just shuai config account "My Bot"
just shuai join --at generals
```

Open the room URL from the log with your player account. `--room <id>` stays in one room. To use an account that you already have, set `GENERALS_IO_USER_ID` to its user ID instead. A user ID works like a password, so keep it private.

Press Ctrl+C to stop. If a match is in progress, Shuai tries to surrender before it disconnects. A lost connection ends the session. Set `RUST_LOG=shuai=debug` to see each attack and why the bot waits between moves.

## Write your own bot

A bot is a function from what a player sees to a move. It plays in the simulator and on any server.

```rust
use shuai_sim::prelude::*;

let mut bots: Vec<Box<dyn Bot>> = vec![Box::new(|_: &View| None), Box::new(|_: &View| None)];
let game = play(&random_map(&[1, 2], 7), &mut bots, 10)?;
```

Implement the `Bot` trait instead if your bot remembers earlier turns, because `watch` shows it the turns that it does not play. A bot in another language can speak the protocol of generals.io to `shuai serve`.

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
just shuai arena "planned:$out/model.safetensors" "$out/model.safetensors" --games 20
```

See [continuing training](docs/evaluation.md#continuing-training) before reusing a checkpoint.

Use [paired Socket.IO games](docs/evaluation.md#test-a-frozen-candidate) for external evaluation.

## Resources

- [Research ideas and open questions](docs/ideas/README.md)
- [Game rules and observations](docs/game.md)
- [How Shuai plays](docs/architecture.md#bots)
- [The page and its style](docs/ui.md)
- [Protocol reference](docs/protocol/README.md)
- [Contributing](CONTRIBUTING.md)

## License

MIT OR Apache-2.0.
