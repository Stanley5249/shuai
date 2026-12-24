# Shuai

Shuai is a [generals.io](https://generals.io) bot named after 帥, the general in Chinese chess. It captures as much land as possible in the opening, with a plan that is nearly always proven optimal. Once it finishes the plan, it surrenders. A second bot, the fighter, plays whole matches against one opponent.

Shuai is an independent project, unaffiliated with generals.io.

## Play against Shuai

The bot connects to the live server. Use a separate account for the bot and keep its user ID private.

1. Open generals.io with the bot account and set a username. In your browser's Network panel, look for a Socket.IO message like `42["stars_and_rank","your-user-id"]`.
2. Set `GENERALS_IO_USER_ID` to that ID in your terminal. To reuse a private room, set `GENERALS_IO_ROOM` to its room ID. Otherwise Shuai picks a new room for each match.
3. Run `cargo run --bin shuai`. Open the room URL from the log with your player account.

Set `GENERALS_IO_BOT=fighter` to play whole matches instead of openings.

Press Ctrl+C to stop. If a match is in progress, Shuai tries to surrender before disconnecting. Set `RUST_LOG=shuai=debug` to see each attack and why the bot waits between moves.

A lost connection ends the session. Restart the bot to join again.

## Play offline

The simulator in `crates/shuai-sim` follows the rules of generals.io. The lab is a page for experiments with it. Install [Bun](https://bun.sh/docs/installation) and [just](https://just.systems/man/en/packages.html), then start it.

```sh
cd web && bun install && cd ..
just serve
```

Open `http://127.0.0.1:8080` to play against the fighter. The game is paused at first. Press space to play in real time, or the period key to play one turn.

- Go back to any turn, then branch from it to try something else.
- Change who plays each side, or look through the fog of one player.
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

Pass an async function to `Session::run`. Shuai calls it once per match with a `MatchContext`. Your function reads server events and sends moves. The session handles joining and leaving rooms.

The [idle bot](crates/shuai/examples/live_match/room.rs) waits for the match to end or the session to stop. The [fighter](crates/shuai/src/fighter.rs) shows how a bot from the simulator plays on a server. The [bot entry point](crates/shuai/src/main.rs) shows how to pass a strategy to the session.

To reuse the session and game state, add the library.

```sh
cargo add --git https://github.com/Stanley5249/shuai shuai
```

For typed events and commands alone, use `shuai-client`.

```sh
cargo add --git https://github.com/Stanley5249/shuai shuai-client
```

## Resources

- [Game state](docs/game-spec.md)
- [Protocol reference](docs/protocol/README.md)
- [Contributing](CONTRIBUTING.md)

## License

MIT OR Apache-2.0.
