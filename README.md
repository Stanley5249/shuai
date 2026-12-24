# Shuai

Shuai is a [generals.io](https://generals.io) bot named after 帥, the general in Chinese chess. It uses CP-SAT to capture as much land as possible in the opening. Once it finishes the plan, it surrenders.

Shuai is an independent project, unaffiliated with generals.io.

## Try the solver offline

Install the [build tools for cpsat](https://github.com/Stanley5249/cpsat#installation). The first build downloads OR-Tools and compiles a C++ bridge. Run this from the repository root.

```sh
cargo run -p shuai-cpsat --example opening
```

The solver prints the paths and the number of tiles they reach, excluding the starting tile. See the [opening model](docs/formulation/opening.md) to try a larger map.

## Play against Shuai

The bot connects to the live server. Use a separate account for the bot and keep its user ID private.

1. Open generals.io with the bot account and set a username. In your browser's Network panel, look for a Socket.IO message like `42["stars_and_rank","your-user-id"]`.
2. Set `GENERALS_IO_USER_ID` to that ID in your terminal. To reuse a private room, set `GENERALS_IO_ROOM` to its room ID. Otherwise Shuai picks a new room for each match.
3. Run `cargo run --bin shuai`. Open the room URL from the log with your player account.

Press Ctrl+C to stop. If a match is in progress, Shuai tries to surrender before disconnecting. Set `RUST_LOG=shuai=debug` to see each attack and why the bot waits between moves.

A lost connection ends the session. Restart the bot to join again. If you deploy a compiled binary, copy the [OR-Tools runtime libraries](https://github.com/Stanley5249/cpsat/blob/main/docs/build.md#deployment) alongside it.

## Play offline

The simulator in `crates/shuai-sim` follows the rules of generals.io. A local server puts it behind the same protocol, with a web client to play, watch and replay games. Install [Bun](https://bun.sh/docs/installation) and [just](https://just.systems/man/en/packages.html), then start it.

```sh
cd web && bun install && cd ..
just serve
```

Open `http://127.0.0.1:8080`. To play against Shuai there, set `GENERALS_IO_ENDPOINT` to that address, `GENERALS_IO_USER_ID` to any text and `GENERALS_IO_ROOM` to the last part of the lobby's address. Then run `cargo run --bin shuai`.

Finished games are saved in `replays/`. The replay page also opens `.gior` files and replay IDs from generals.io.

To compare two bots without a server, let them play many games in one process.

```sh
cargo run --release -p shuai-sim --example arena -- expander idle 200
```

## Write your own bot

Pass an async function to `Session::run`. Shuai calls it once per match with a `MatchContext`. Your function reads server events and sends moves. The session handles joining and leaving rooms.

The [idle bot](crates/shuai/examples/live_match/room.rs) waits for the match to end or the session to stop. The [bot entry point](crates/shuai/src/main.rs) shows how to pass a strategy to the session.

To reuse the session and game state without OR-Tools, disable the default features.

```sh
cargo add --git https://github.com/Stanley5249/shuai shuai --no-default-features
```

For typed events and commands alone, use `shuai-client`. It also works without OR-Tools.

```sh
cargo add --git https://github.com/Stanley5249/shuai shuai-client
```

## Resources

- [Game state](docs/game-spec.md)
- [Protocol reference](docs/protocol/README.md)
- [Contributing](CONTRIBUTING.md)

## License

MIT OR Apache-2.0.
