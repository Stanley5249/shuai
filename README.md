# Shuai

Shuai is a [generals.io](https://generals.io) bot named after 帥, the general in Chinese chess. It plays whole 1v1 matches from a neural network and comes with a simulator, a local server with a page, and a training stack.

Shuai is an independent project, unaffiliated with generals.io.

## Play

Install [Bun](https://bun.sh/docs/installation) and [just](https://just.systems/man/en/packages.html), and put the weights of a network anywhere, such as `networks/shuai.safetensors`. Then play against it.

```sh
cd web && bun install && cd ..
just shuai play networks/shuai.safetensors
```

This starts a server on your computer, connects the bot and opens the page in your browser. Press Force Start there. The page looks and plays like generals.io, and "Show Bot Thoughts" draws where the bot expects your general and which moves it prefers.

Name two bots to watch them play each other. `just shuai` builds the page and then runs the `shuai` command, so everything below also works with it.

| Command | What it does |
| --- | --- |
| `shuai play <bot>...` | Play against a bot, or watch several |
| `shuai join <bot> --at <place>` | Let a bot join a room, on this computer or at generals.io |
| `shuai serve` | Run only the server and its page |
| `shuai arena <bot> <bot>` | Compare two bots at full speed, without a server |
| `shuai duel <bot> <bot> <folder>` | Play [formal games](docs/evaluation.md#test-a-frozen-candidate) between processes and audit them |

Every command takes the same `<bot>`: a weights file, or a policy and its options before it.

| Bot | How it plays |
| --- | --- |
| `a.safetensors` | The most likely move of the network. The same as `raw:` |
| `planned:a.safetensors` | The network with a planned opening and tactical checks |
| `standard:a.safetensors` | Adds a hand-written strategy, which only helps weaker networks |
| `rollout[games=64]:a.safetensors` | Plays likely moves forward on a Tenstorrent card before it decides |

The page also lists the games in `replays/` and opens `.gior` files and replay IDs from generals.io. `--device tt` moves the network to one Wormhole chip.

## Play at generals.io

Use a separate account for the bot and keep its user ID private.

1. Open generals.io with the bot account and set a username. In your browser's Network panel, look for a Socket.IO message like `42["stars_and_rank","your-user-id"]`.
2. Set `GENERALS_IO_USER_ID` to that ID in your terminal.
3. Run `shuai join networks/shuai.safetensors --at generals` and open the room URL from the log with your player account. `--room <id>` stays in one room.

`--at ladder` queues for 1v1 on the bot server instead. Press Ctrl+C to stop. If a match is in progress, Shuai tries to surrender before it disconnects. A lost connection ends the session. Set `RUST_LOG=shuai=debug` to see each attack and why the bot waits between moves.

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
