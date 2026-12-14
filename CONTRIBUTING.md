# Contributing to Shuai

Start with the [build requirements](README.md#try-the-solver-offline). Install [just](https://just.systems/man/en/packages.html), [cargo-nextest](https://nexte.st/docs/installation/pre-built-binaries/) and [Bun](https://bun.sh/docs/installation). Bun runs Oxfmt for documentation and configuration files.

## Check a change

Run `just` to list commands. Use `just fmt` before committing, `just check` for a quick check and `just ci` for the full test suite and API docs. On Windows without PowerShell 7, select Command Prompt with `just --shell cmd.exe --shell-arg /c check`.

Two test commands work without OR-Tools.

- Run `cargo test -p shuai-client` for protocol changes.
- Run `cargo test -p shuai --no-default-features` for game state and sessions.

On Windows, run solver examples through Cargo so they can find the OR-Tools DLLs.

To investigate an intermittent failure, run `just test-targets --stress-count 10`. Leave retries off so you can see each failure.

## Changing the bot

Read the [design](docs/design.md) for how sessions, gameplay and the solver share work. See the [decisions](docs/decisions.md) for the trade-offs. When changing the protocol, check the [event index](docs/protocol/README.md) and keep the server's wire names intact.

`just ci` needs no live account. Run `just live-match` only when you intend to play on the production server. It runs Shuai against an idle bot in a private room. Never commit `user/`. Remove user IDs from logs before sharing them.
