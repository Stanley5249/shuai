# Contributing

- Run shared development tasks with [just](https://just.systems/man/en/packages.html).
- Formatting uses [Bun](https://bun.sh/docs/installation) to run Oxfmt.
- The page in `web/` needs `bun install` and `bun run playwright install chromium` there once.
- Workspace tests use [cargo-nextest](https://nexte.st/docs/installation/pre-built-binaries/).

## Check a change

Run `just` to list commands. Use `just fmt` before committing, `just check` for a quick check and `just ci` for checks, tests, API docs and [cargo-deny](https://embarkstudios.github.io/cargo-deny/). After changing `python/`, run `pixi run -e tt fmt` and `pixi run -e tt check` on Linux and, on an available N300d, `tt-pilot run pixi run -e tt pytest -m device`.

To investigate an intermittent failure, run `just test-targets --stress-count 10`. Leave retries off so you can see each failure.

## Changing the page

Read the [UI guide](docs/ui.md) before changing controls or styles. Run `just dev` and open `http://localhost:5173`. It reloads the page as you edit. Restart it after changing Rust code. `bun tests/layout.ts` in `web/` checks every screen in widths from 320 to 1920 pixels. `just review-web <folder>` plays a real game, takes a picture of every screen and then acts at random. The guide explains [how to review a change](docs/ui.md#review-a-change).

## Changing the bot

Read the [architecture guide](docs/architecture.md) for session and gameplay ownership. After changing the rules of the opening planner, run `pixi run verus`. It needs [Pixi](https://pixi.sh/latest/installation/), which installs the prover too. Run `cargo test --release -p shuai-cpsat --features solver -- --ignored --nocapture` too. It takes a few minutes to [look for better openings](crates/shuai-cpsat/README.md) with CP-SAT. The [decisions](docs/decisions.md) explain the trade-offs.

When reducing code size, list any theorems you would remove and get approval first. The Shuai size targets are 10,000 lines of code, 6,000 of proofs (including proof conditions) and 4,300 of tests, excluding blanks and comments.

For simulator changes, check the [game rules](docs/game.md) and run `cargo test -p shuai-sim -- --include-ignored`. It needs curl and public replay access. Use the [evaluation protocol](docs/evaluation.md) to compare bot changes.

For protocol changes, check the [event index](docs/protocol/README.md) and preserve wire names.

`just ci` needs no live account. `cargo shuai play` at generals.io and the `attack_probe` example play on the production server, so run them only when you intend to. Remove user IDs from logs before sharing them.
