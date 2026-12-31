# Agent instructions

## Project

A generals.io bot, unaffiliated with generals.io.

## Build and test

Use the root `justfile`. Run `just fmt` before committing, `just check` for a quick check and `just ci` for full validation. [CONTRIBUTING.md](CONTRIBUTING.md) lists the extra checks for the page, the opening planner, the simulator, `python/` and intermittent failures.

## Game rules and bot experiments

- Check [past experiments](docs/experiments/README.md) before changing the bot, and [query existing runs](docs/evaluation.md#before-training) before a long training run. Record a result that changes a decision, including a failed approach, and update its [research question](docs/ideas/README.md#how-to-maintain-the-index).
- Check [game rules](docs/game.md) for turn behavior and [game data](docs/game.md#client-data) for wire fields. When a rule changes, add a failing example first, then update the spec. If the simulator disagrees with a capture, isolate the first difference before using its results.
- Use only a player's observations and memory for decisions. Keep hidden state in the simulator and training labels.
- [Train](docs/evaluation.md#train) with `shuai-train start` and `resume` through tt-pilot. A development run may continue from a named model. A formal candidate starts from random weights.
- Select changes on paired [development maps](docs/evaluation.md#select-on-development-games) with `cargo shuai arena`. Change either the weights or the search, not both. Stop an experiment if its gains depend on identifying an opponent or tuning against evaluation games.
- Freeze the candidate and ladder pool before a [formal duel](docs/evaluation.md#test-a-frozen-candidate). Report audited wins, losses and draws per opponent, apart from invalid runs and smoke tests. Never substitute a different model for an unavailable opponent.

## Running

`cargo shuai <args>` runs the `shuai` command, and `cargo shuai --help` lists its commands and describes a `<bot>`. `just build-web` updates its page. Only `account register`, `account check` and `play` with `1v1` or `--server generals.io` leave this computer.

`cargo shuai directory` prints the [data folder](docs/architecture.md#data), which holds the accounts, networks, runs and replays. `uv run scripts/sql.py "FROM runs"` queries every run in it with DuckDB. Never commit weights or replays.

Only `shuai` and `shuai-train start` write to the data folder. Never create a folder or copy a file there by hand. Keep the scripts, logs, tables and binaries of an experiment in the scratch directory and delete them when it ends. [Name a model](docs/models.md#name-a-model) that is worth keeping, and record the conclusion in `docs/experiments`.

The default level is `info`, which shows each phase, why a match ended and what follows. `shuai=debug` adds each attack, `shuai=trace` adds every event, and `sioc=trace` adds packet kinds and lengths, without contents. `cargo run --example attack_probe --` records the JSON of each event and command. Logs carry a `session` span with the account's username, and a `match` span with its number and replay ID, which also covers leaving the match. Log errors where they are handled, not where they are propagated.

`--device` picks where networks run. `openvino-cpu` is the default and gives the same games each time. Run `pixi install` once for OpenVINO. `tt` runs `rollout` through `shuai-train`.

`pyproject.toml` declares the environments of OpenVINO (the default), `tt` and `verus`.

Use [tt-pilot](https://github.com/Stanley5249/tt-pilot/blob/main/docs/usage.md) for N300d jobs and recovery. Build before `tt-pilot run`, because a job holds the card while Cargo compiles. Follow the [continuation contract](docs/evaluation.md#continuing-training) when changing training state.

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
