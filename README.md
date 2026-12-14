# Shuai

Shuai is a [generals.io](https://generals.io) bot named after 帥, the general in Chinese chess. It uses CP-SAT to capture as much land as possible in the opening. Once it finishes the plan, it surrenders.

Shuai is an independent project, unaffiliated with generals.io.

## Try the solver offline

Install [Rust](https://rustup.rs/) and the [build tools for cpsat](https://github.com/Stanley5249/cpsat#installation). The first build downloads OR-Tools and compiles a C++ bridge. Run this from the repository root.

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

## Write your own bot

Pass an async function to `Session::run`. Shuai calls it once per match with a `MatchContext`. Your function reads server events and sends moves. The session handles joining and leaving rooms.

Start with [`play_idle`](crates/shuai/examples/live_match/room.rs), which waits for the match to end or the session to stop. The [Shuai executable](crates/shuai/src/main.rs) shows how to run a strategy.

To reuse the session and [game state](docs/game-spec.md) without the opening solver, run this in your Rust project.

```sh
cargo add --git https://github.com/Stanley5249/shuai shuai --no-default-features
```

If you only need typed [generals.io events and commands](docs/protocol/README.md), use `shuai-client` on its own. Neither option requires OR-Tools.

```sh
cargo add --git https://github.com/Stanley5249/shuai shuai-client
```

See [Contributing](CONTRIBUTING.md) for development setup and tests.

## License

[MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE).
