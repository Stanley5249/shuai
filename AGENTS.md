# Agent instructions

## Project

A generals.io bot, unaffiliated with generals.io.

## Build and test

Use the root `justfile`. Run `just fmt` before committing, `just check` for a quick check and `just ci` for full validation. Follow the [opening planner checks](CONTRIBUTING.md#changing-the-bot) after changing `crates/shuai-sim/src/opening`. Investigate intermittent failures with `just test-targets --stress-count 10`. Keep retries off so you can see each failure.

## Game rules and bot experiments

- Keep [research ideas](docs/ideas/README.md#how-to-maintain-the-index) and their evidence together. Update the question when an experiment changes the answer.
- Check [past experiments](docs/experiments/README.md) before changing the bot. [Query existing runs and test the hypothesis](docs/evaluation.md#before-training) before starting a long training run. Record results that change a decision, including failed approaches.
- Check [game rules](docs/game.md) for turn behavior and [game data](docs/game.md#client-data) for wire fields. When a rule changes, add a failing example first, update the spec and run `cargo test -p shuai-sim -- --include-ignored`. If the simulator disagrees with a capture, isolate the first difference before using its results.
- Follow the [evaluation protocol](docs/evaluation.md). Train new candidates from random weights with `tt-pilot run cargo run --release -p shuai-train -- start self-play`. Use only a player's observations and memory for decisions. Keep hidden state in the simulator and training labels.
- Select changes on paired development maps with `cargo shuai arena <bot> <bot> --games <n>`. Compare search on and off with identical weights. Stop an experiment if its gains depend on identifying an opponent or tuning against evaluation games.
- Freeze the candidate and ladder pool before `shuai duel`. Use generated maps only for development. Both clients play over Socket.IO. Report audited wins, losses and draws per opponent. Keep invalid runs and smoke tests separate from formal results. Never substitute a different model for an unavailable opponent.

## Running

`cargo shuai <args>` runs the `shuai` command, and `cargo shuai --help` lists its commands and describes a `<bot>`. `just build-web` updates its page. Only `account register`, `account check` and `join --at generals` leave this computer.

`cargo shuai directory` prints the [data folder](docs/architecture.md#data), which holds the accounts, networks, runs and replays. `uv run scripts/sql.py "FROM runs"` queries every run in it with DuckDB. Never commit weights or replays.

Only `shuai` and `shuai-train start` write to the data folder. Never create a folder or copy a file there by hand. Keep the scripts, logs, tables and binaries of an experiment in the scratch directory and delete them when it ends. [Name a model](docs/models.md#name-a-model) that is worth keeping, and record the conclusion in `docs/experiments`.

The default level is `info`, which shows each phase, why a match ended and what follows. `shuai=debug` adds each attack, `shuai=trace` adds every event, and `sioc=trace` adds packet kinds and lengths, without contents. `cargo run --example attack_probe --` records the JSON of each event and command. Logs carry a `session` span with the account's username, and a `match` span with its number and replay ID, which also covers leaving the match. Log errors where they are handled, not where they are propagated.

`--device` picks where networks run, and `cpu` is the reference. The OpenVINO devices need `pixi run`. `tt` runs inference on Wormhole through `tt-shuai`.

`pyproject.toml` declares the environments of OpenVINO (the default), `tt` and `verus`.

After changing `python/`, run `pixi run -e tt check` and, on an available N300d, `tt-pilot run pixi run -e tt pytest -m device`. Use [tt-pilot](https://github.com/Stanley5249/tt-pilot/blob/main/docs/usage.md) for N300d jobs and recovery. Follow the [continuation contract](docs/evaluation.md#continuing-training) when changing training state.

### Accounts

The accounts are in `shuai.db` in the data folder. Never copy it into the repository, print a `user_id` or pass one as an argument. Manage them with `shuai account`. Registering saves the ID before it asks generals.io, so run it again after a failure.

Account and settings changes write private JSON snapshots to `backups/`. For research history, follow the [full data backup procedure](docs/architecture.md#data). If the database is damaged, delete nothing. Move it to another folder and import the snapshots with `shuai account import < <snapshot>`. An import only adds what is missing and stops on a conflict. Finish with `shuai account check`. Never register a name whose ID may be in another snapshot, because a new ID cannot recover it.

## Dependencies

Use `cargo add -p <member> <crate>`. All deps go through `[workspace.dependencies]`.

## Code style

- Follow the [architecture](docs/architecture.md) for ownership and terminology.
- Clippy rejects `unwrap` outside tests. Use `expect` and say why the value has to be there.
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
