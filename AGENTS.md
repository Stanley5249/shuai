# Agent instructions

## Project

A generals.io bot, unaffiliated with generals.io.

## Build and test

Use the root `justfile`. Run `just fmt` before committing, `just check` for a quick check and `just ci` for full validation. Follow the [opening planner checks](CONTRIBUTING.md#changing-the-bot) after changing `crates/shuai-sim/src/opening`. Investigate intermittent failures with `just test-targets --stress-count 10`. Keep retries off so you can see each failure.

## Game rules and bot experiments

- Keep [research ideas](docs/ideas/README.md#how-to-maintain-the-index) and their evidence together. Update the question when an experiment changes the answer.
- Check [past experiments](docs/experiments/README.md) before changing the bot. [Query existing runs and test the hypothesis](docs/evaluation.md#before-training) before starting a long training run. Record results that change a decision, including failed approaches.
- Check [game rules](docs/game.md) for turn behavior and [game data](docs/game.md#client-data) for wire fields. When a rule changes, add a failing example first, update the spec and run `cargo test -p shuai-sim -- --include-ignored`. If the simulator disagrees with a capture, isolate the first difference before using its results.
- Follow the [evaluation protocol](docs/evaluation.md). Train new candidates from random weights with `cargo run --release -p shuai-train -- self-play`. Use only a player's observations and memory for decisions. Keep hidden state in the simulator and training labels.
- Select changes on paired development maps with `cargo run --release --example arena --`. Compare search on and off with identical weights. Stop an experiment if its gains depend on identifying an opponent or tuning against evaluation games.
- Freeze the candidate and ladder pool before `bun web/server/duel.ts`. Use generated maps only for development. Both clients play over Socket.IO. Report audited wins, losses and draws per opponent. Keep invalid runs and smoke tests separate from formal results. Never substitute a different model for an unavailable opponent.

## Running

```bash
GENERALS_IO_USER_ID=<id> cargo run --bin shuai
```

The default level is `info`, which shows each phase, why a match ended and what follows. `shuai=debug` adds each attack and what the plan waits for, `shuai=trace` adds every event, and `sioc=trace` adds packet kinds and lengths, without contents. `cargo run --example attack_probe --` records the JSON of each event and command. Logs carry a `session` span with the account's username, and a `match` span with its number and replay ID, which also covers leaving the match. Each opening ends with an `opening ended` line. Log errors where they are handled, not where they are propagated.

`GENERALS_IO_ROOM=<id>` keeps the bot in one private room. Without it, every match gets a new random room.

`GENERALS_IO_QUEUE=1v1` queues for the ladder of the bot server instead. The [official FAQ](https://dev.generals.io/faq) allows bots only there, under a username that starts with `[Bot]`.

`SHUAI_NETWORK=<path>` sets the weights file for `Shuai` (defaults to `networks/shuai.safetensors`). `SHUAI_BACKEND=tt` runs live inference on one Wormhole chip via `tt-shuai` (`cpu` is the default reference).

`just prod` opens the lab for simulated games on `http://127.0.0.1:8080`. To try a bot there over Socket.IO instead of on the production server, set `GENERALS_IO_ENDPOINT` to that address and `GENERALS_IO_ROOM=shuai` (or a shared room name for two external bots).

`cargo run --release --example arena -- <first weights> <second weights> [games]` accepts `raw:`, `planned:`, `search:` and `hybrid:` before either path. An unprefixed path uses the standard policy. For the `shuai` executable, set `SHUAI_POLICY` to `raw`, `planned`, `search`, `hybrid` or `standard`. `cargo run --release --example results -- <folder> <player>` counts the wins in a folder of replays.

Never commit weights or replays. Put `tt-pilot run` before each command that opens the N300d, such as one `shuai-train rollout`, not before the whole sweep. It waits for the card and lets other jobs run in between. Add `-d` for long training, and reset with `tt-pilot run tt-smi -r`. For TT changes, work in `tt-shuai/`. Run `pixi run check` and, on an N300d, `tt-pilot run pixi run pytest -m device`. Follow the [continuation contract](docs/evaluation.md#continuing-training) when changing training state. After changing `crates/shuai-train/device/model.py`, run `crates/shuai-train/device/check.py` with the same Python.

`RUST_LOG=shuai=info cargo run --example live_match -- [matches] [--new-room]` plays the real bot against an idle bot on the production server, and prints the replay URLs. It is not part of `just ci`. A bot is a gameplay function, so another bot is another argument to `LiveRoom::run_bot` in `examples/live_match/room.rs`.

Live test accounts are in `accounts.db`, a Turso database in `~/.local/share/shuai` on Linux and `%LOCALAPPDATA%\shuai\data` on Windows. Never copy it into the repository or print a `user_id`. Only one process can open the database at a time, so close other tools first. An entry with a `user_id` is registered. `cargo run --example attack_probe -- register <name>` registers a listed name, saving and backing up its ID before anything remote. Run it again after a failure: it reuses the saved ID.

### Recovering accounts

Each change writes a JSON snapshot to `backups/` beside the database. They are local, so they do not protect against losing the disk. Copy the directory elsewhere if that matters.

1. Delete nothing. Move `accounts.db` and `accounts.db-wal` to a new `damaged-<date>/` beside them.
2. Run `cargo run --example attack_probe -- import-accounts <newest snapshot>`.
3. Run `cargo run --example attack_probe -- check-accounts`.
4. Before registering anything, compare with the other snapshots, because a new ID cannot recover a name already registered. If an ID exists only in another snapshot, combine them by hand into one JSON file in the same format, keeping every ID and resolving any conflict. Move the restored database aside too, and import the combined file, because import refuses a store that has entries.

## Dependencies

Use `cargo add -p <member> <crate>`. All deps go through `[workspace.dependencies]`.

## Code style

- Follow the [architecture](docs/architecture.md) for ownership and terminology.
- Follow the [Lab UI guide](docs/ui.md) for controls and styling.
- Check [past decisions](docs/decisions.md) before revisiting a design choice.
- Read the [attack queue evidence](docs/protocol/attack-queue.md) before changing attack handling.

Re-export public surface through `prelude`, excluding `Result` and `Error` aliases. Import those by explicit path.

Name protocol types and channel ends after the sender (client or server). Use message for a receiver outcome, event for an application event and packet for Socket.IO framing. Keep wire names intact.

Descriptive names over abbreviations: `packet` and `event`, not `pkt` and `evt`. Single letters are fine for short-lived bindings.

## Documentation

Use ASCII punctuation in project documentation. Write doc comments in the third person. Doctests must compile and run.

## Comments

Write code that does not need them. When one is warranted, explain why, not what.
