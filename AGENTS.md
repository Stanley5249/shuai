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
- Select changes on paired development maps with `just shuai arena <bot> <bot> --games <n>`. Compare search on and off with identical weights. Stop an experiment if its gains depend on identifying an opponent or tuning against evaluation games.
- Freeze the candidate and ladder pool before `shuai duel`. Use generated maps only for development. Both clients play over Socket.IO. Report audited wins, losses and draws per opponent. Keep invalid runs and smoke tests separate from formal results. Never substitute a different model for an unavailable opponent.

## Running

`just shuai <args>` builds the page and runs the `shuai` command. `just shuai --help` lists its commands and describes a `<bot>`. Only `account register`, `account check` and `join --at generals` leave this computer.

`shuai directory` prints the [data folder](docs/architecture.md#data), which holds the accounts, networks, runs and replays. `just sql "FROM runs"` queries every run in it with DuckDB. Never commit weights or replays.

The default level is `info`, which shows each phase, why a match ended and what follows. `shuai=debug` adds each attack and what the plan waits for, `shuai=trace` adds every event, and `sioc=trace` adds packet kinds and lengths, without contents. `cargo run --example attack_probe --` records the JSON of each event and command. Logs carry a `session` span with the account's username, and a `match` span with its number and replay ID, which also covers leaving the match. Each opening ends with an `opening ended` line. Log errors where they are handled, not where they are propagated.

`--device tt` runs inference on one Wormhole chip through `tt-shuai` (`cpu` is the reference). `cargo run --release --example results -- <folder> <player>` counts the wins in a folder of replays.

For TT changes, work in `tt-shuai/`. Run `pixi run check` and, on an available N300d, `pixi run pytest -m device`. Follow the [continuation contract](docs/evaluation.md#continuing-training) when changing training state. After changing `crates/shuai-train/device/model.py`, run `crates/shuai-train/device/check.py` with the same Python.

`RUST_LOG=shuai=info cargo run --example live_match -- [matches] [--new-room]` plays the real bot against an idle bot on the production server, and prints the replay URLs. It is not part of `just ci`. A bot is a gameplay function, so another bot is another argument to `LiveRoom::run_bot` in `examples/live_match/room.rs`.

### Accounts

The accounts are in `shuai.db` in the data folder. Never copy it into the repository, print a `user_id` or pass one as an argument. Manage them with `shuai account`. Registering saves the ID before it asks generals.io, so run it again after a failure.

Each change also writes a private JSON snapshot to `backups/` beside the database. If the database is damaged, delete nothing. Move it to another folder and import the snapshots with `shuai account import < <snapshot>`. An import only adds what is missing and stops on a conflict. Finish with `shuai account check`. Never register a name whose ID may be in another snapshot, because a new ID cannot recover it.

## Dependencies

Use `cargo add -p <member> <crate>`. All deps go through `[workspace.dependencies]`.

## Code style

- Follow the [architecture](docs/architecture.md) for ownership and terminology.
- Follow the [UI guide](docs/ui.md) for controls and styling.
- Check [past decisions](docs/decisions.md) before revisiting a design choice.
- Read the [attack queue evidence](docs/protocol/attack-queue.md) before changing attack handling.

Re-export public surface through `prelude`, excluding `Result` and `Error` aliases. Import those by explicit path.

Name protocol types and channel ends after the sender (client or server). Use message for a receiver outcome, event for an application event and packet for Socket.IO framing. Keep wire names intact.

Descriptive names over abbreviations: `packet` and `event`, not `pkt` and `evt`. Single letters are fine for short-lived bindings.

## Documentation

Use ASCII punctuation in project documentation. Write doc comments in the third person. Doctests must compile and run.

## Comments

Write code that does not need them. When one is warranted, explain why, not what.
