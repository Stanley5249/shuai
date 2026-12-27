# Contributing

The full workspace includes `shuai-cpsat`, which needs the [build tools for cpsat](https://github.com/Stanley5249/cpsat#installation). The first build downloads OR-Tools and compiles a C++ bridge.

- Run shared development tasks with [just](https://just.systems/man/en/packages.html).
- Formatting uses [Bun](https://bun.sh/docs/installation) to run Oxfmt.
- The page in `web/` needs `bun install` and `bunx playwright install chromium` there once.
- Workspace tests use [cargo-nextest](https://nexte.st/docs/installation/pre-built-binaries/).

## Check a change

Run `just` to list commands. Use `just fmt` before committing, `just check` for a quick check and `just ci` for checks, tests and API docs. On Linux, switch to `tt-shuai/` and run `pixi run fmt` and `pixi run check`.

Only `shuai-cpsat` needs OR-Tools. To test one other crate without it, name the crate, as in `cargo test -p shuai`.

To investigate an intermittent failure, run `just test-targets --stress-count 10`. Leave retries off so you can see each failure.

## Changing the page

Read the [UI guide](docs/ui.md) before changing controls or styles. Run `just dev` and open `http://localhost:5173`. It reloads the page as you edit. Restart it after changing Rust code. `bun tests/layout.ts` in `web/` checks every screen in widths from 320 to 1920 pixels.

## Changing the bot

Read the [architecture guide](docs/architecture.md) for session and gameplay ownership. After changing the rules of the opening planner, run `pixi run --manifest-path spec/pixi.toml verus`. It needs [Pixi](https://pixi.sh/latest/installation/), which installs the prover into `spec/.pixi`. Run `cargo test --release -p shuai-cpsat --test planner -- --ignored --nocapture` too. It takes a few minutes to [look for better openings](docs/formulation/opening.md) with CP-SAT. The [decisions](docs/decisions.md) explain the trade-offs.

When reducing code size, list any theorems you would remove and get approval first. The Shuai size targets are 10,000 lines of code, 6,000 of proofs (including proof conditions) and 4,300 of tests, excluding blanks and comments.

For simulator changes, check the [game rules](docs/game.md) and run `cargo test -p shuai-sim -- --include-ignored`. It needs curl and public replay access. Use the [evaluation protocol](docs/evaluation.md) to compare bot changes.

For protocol changes, check the [event index](docs/protocol/README.md) and preserve wire names.

`just ci` needs no live account. Run `RUST_LOG=shuai=info cargo run --example live_match --` only when you intend to play on the production server. It runs Shuai against an idle bot in a private room. Remove user IDs from logs before sharing them.
