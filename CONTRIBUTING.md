# Contributing

For the full workspace, follow the [solver build requirements](README.md#try-the-solver-offline).

- Run project commands with [just](https://just.systems/man/en/packages.html).
- Formatting uses [Bun](https://bun.sh/docs/installation) to run Oxfmt.
- The web client and local server in `web/` need `bun install` there once.
- Workspace tests use [cargo-nextest](https://nexte.st/docs/installation/pre-built-binaries/).

## Check a change

Run `just` to list commands. Use `just fmt` before committing, `just check` for a quick check and `just ci` for the full test suite and API docs.

Two test commands work without OR-Tools.

- Run `cargo test -p shuai-client` for protocol changes.
- Run `cargo test -p shuai --no-default-features` for game state and sessions.

On Windows, run solver examples through Cargo so they can find the OR-Tools DLLs.

To investigate an intermittent failure, run `just test-targets --stress-count 10`. Leave retries off so you can see each failure.

## Changing the web client

Run `just dev` and open `http://localhost:5173`. It reloads the client and restarts the server as you edit. Restart it after changing Rust code.

## Changing the bot

Read the [design](docs/design.md) for session and gameplay ownership. The [decisions](docs/decisions.md) explain the trade-offs.

For protocol changes, check the [event index](docs/protocol/README.md) and preserve wire names.

`just ci` needs no live account. Run `just live-match` only when you intend to play on the production server. It runs Shuai against an idle bot in a private room. Never commit `user/`. Remove user IDs from logs before sharing them.
