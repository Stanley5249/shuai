# Shuai

Shuai is a [generals.io](https://generals.io) bot named after 帥, the general in Chinese chess. It plays whole 1v1 matches from a neural network and comes with a simulator, a local server with a page, and a training stack.

Shuai is an independent project, unaffiliated with generals.io.

## Play

Install [Bun](https://bun.sh/docs/installation), [just](https://just.systems/man/en/packages.html) and [Pixi](https://pixi.sh). Download [N53000.safetensors](https://github.com/Stanley5249/shuai/releases/download/v0.2.0/N53000.safetensors) and [SHA256SUMS](https://github.com/Stanley5249/shuai/releases/download/v0.2.0/SHA256SUMS) into the `networks/` folder at the repository root. Create the folder if needed.

```sh
(cd networks && sha256sum -c SHA256SUMS)
pixi install
cd web && bun install && cd ..
just build-web
cargo shuai play custom ./networks/N53000.safetensors
```

This starts a server on your computer and opens the page in your browser, where the bot sits opposite you. Press Start there. Under the button you can choose another bot, or let two bots play and watch them. The page looks and plays like generals.io, and "Bot Thoughts" draws where the bot expects your general and which moves it prefers.

`cargo shuai` builds and runs the `shuai` command.

| Command | What it does |
| --- | --- |
| `cargo shuai play` | Play against the default bot on this computer |
| `cargo shuai play custom [bot] [bot]` | Play a custom game against a bot, or watch two. `--server generals.io` plays there |
| `cargo shuai play 1v1 [bot]` | Let a bot queue for the 1v1 of generals.io |
| `cargo shuai serve` | Run the server without opening the page |
| `cargo shuai arena <bot> <bot>...` | Compare a bot with others at full speed, without a server |
| `cargo shuai duel <bot> <bot> --seed <seed>` | Play [formal games](docs/evaluation.md#test-a-frozen-candidate) between processes and audit them |
| `cargo shuai config` | Show the default account, bot and room, or change one |
| `cargo shuai account` | Manage the generals.io accounts of the bots |

Every command takes the same `<bot>`, a network with an optional policy before it. `cargo shuai directory` prints the folder where Shuai keeps its data. Run `cargo shuai model import networks/N53000.safetensors`, then `cargo shuai model pin N53000 <digest>` using the digest in the printed filename. See [model storage](docs/models.md). After `cargo shuai config bot N53000`, `just prod` builds the page and plays against it.

| Bot              | How it plays                                                  |
| ---------------- | ------------------------------------------------------------- |
| `N53000`         | The most likely move of the network. The same as `raw:N53000` |
| `planned:N53000` | The network with a planned opening and tactical checks        |
| `rollout:N53000` | Plays likely moves forward before it decides. The strongest   |

The page also lists running games and saved replays, and opens `.gior` files and replay IDs from generals.io. Replays of games that a bot played from this computer also show its thoughts, move by move.

## Choose a device

`--device` picks where the networks run, and `cargo shuai config device <name>` keeps the choice.

| Device         | What it needs                                                       |
| -------------- | ------------------------------------------------------------------- |
| `openvino`     | Runs on an Intel GPU and the processor together. Best for `rollout` |
| `openvino-gpu` | An Intel GPU. Leaves the processor free for other work              |
| `openvino-cpu` | Any x86-64 processor. The default                                   |
| `tt`           | A Tenstorrent Wormhole card on Linux. Only runs `rollout`           |

[Pixi](https://pixi.sh) installs OpenVINO in the project, where Shuai finds it.

```sh
pixi install
cargo shuai play custom rollout:N53000 --device openvino
```

Each move has to fit in a 500 ms turn. On a slower computer, let the bot search less or use fewer threads. `rollout` alone looks at the board from eight sides, plays 64 short games per move and starts no new batch after 150 ms.

```sh
cargo shuai play custom "rollout[games=32]:N53000" --device openvino --cpu-threads 4
```

## Play at generals.io

The bot needs its own account. A username is permanent.

```sh
cargo shuai account add "My Bot"
cargo shuai account register "My Bot"
cargo shuai config account "My Bot"
cargo shuai play custom rollout:N53000 --server generals.io --room my-room --device openvino
```

Open the room URL that it prints with your player account and press Force Start. Without `--room`, the bot picks a random room and stays in it. `cargo shuai play 1v1` queues for the public 1v1 instead. The [official FAQ](https://dev.generals.io/faq) allows bots only on the bot server, so get permission first. `--games <n>` stops after that many. After a game, the log prints the replay at generals.io and the address on your own page, which adds the bot's thoughts. To use an account that you already have, set `GENERALS_IO_USER_ID` to its user ID instead. A user ID works like a password, so keep it private.

Press Ctrl+C to stop. If a match is in progress, Shuai tries to surrender before it disconnects. A lost connection ends the session. Set `RUST_LOG=shuai=debug` to see each attack and why the bot waits between moves.

## Write your own bot

A bot is a function from what a player sees to a move. It plays in the simulator and on any server.

```rust
use shuai_sim::prelude::*;

let mut bots: Vec<Box<dyn Bot>> = vec![Box::new(|_: &View| None), Box::new(|_: &View| None)];
let game = play(&random_map(&[1, 2], 7), &mut bots, 10)?;
```

Implement the `Bot` trait instead if your bot remembers earlier turns, because `watch` shows it the turns that it does not play. A bot in another language can speak the protocol of generals.io to `shuai serve`.

To control the connection yourself, pass an async function to `Session::run`. Shuai calls it once per match with a `MatchContext`. [`play_whole_match`](crates/shuai/src/whole_match.rs) plays any `Bot` on a server.

To reuse the session and game state, add the library.

```sh
cargo add --git https://github.com/Stanley5249/shuai shuai
```

For typed events and commands alone, use `shuai-client`.

```sh
cargo add --git https://github.com/Stanley5249/shuai shuai-client
```

## Train a network

Start [training](docs/evaluation.md#train) from random weights on a two-chip [Tenstorrent](https://tenstorrent.com) card. Install the Python environment with `pixi install -e tt` (or set `SHUAI_PYTHON` to a Python executable with TTNN). This example runs 300 rounds and compares two policies using the resulting weights.

```sh
cargo build --release -p shuai-train
tt-pilot run target/release/shuai-train start 731 300
# Set id to the run ID printed by the trainer.
out="$(cargo shuai directory)/training/$id"
cargo shuai arena "planned:$out/model.safetensors" "$out/model.safetensors" --games 20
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
