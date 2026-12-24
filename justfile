set default-list

[windows]
set shell := ["pwsh", "-NoLogo", "-NoProfile", "-Command"]

# Format Rust, documents, configuration, and recipes.
[parallel]
fmt: _fmt-rust _fmt-oxfmt _fmt-just

# Check formatting, lints and types without changing sources.
[parallel]
check: (_fmt-rust "--check") (_fmt-oxfmt "--check") (_fmt-just "--check") lint lint-web typecheck-web typecheck-server

# Lint every target, and game state, Session and the probe without the solver.
lint: (_clippy "--workspace") (_clippy "-p shuai --no-default-features")

# Lint the local server and the web client.
[working-directory("web")]
lint-web:
    bun run eslint . --max-warnings 0

# Check the types of the web client.
[working-directory("web")]
typecheck-web:
    bun run svelte-check --tsconfig tsconfig.app.json --fail-on-warnings --output human

# Check the types of the local server.
[working-directory("web")]
typecheck-server:
    bun run tsc -p tsconfig.server.json

# Run workspace target tests, doctests and web tests.
test: test-targets test-docs test-web

# Run workspace target tests, such as `just test-targets --stress-count 10`.
test-targets *args:
    cargo nextest run --workspace --all-targets {{ args }}

# Run workspace doctests.
test-docs:
    cargo test --quiet --workspace --doc

# Test the web client's logic, and the local server with real Socket.IO clients.
[working-directory("web")]
test-web: _sim-wasm
    bun test

# Build API documentation with warnings treated as errors.
[env("RUSTDOCFLAGS", "-D warnings")]
gen-docs:
    cargo doc --quiet --no-deps --workspace

# Run the complete local validation gate.
ci: check test gen-docs

# Play simulated games on http://127.0.0.1:8080, with the generals.io protocol for bots.
[working-directory("web")]
serve: _sim-wasm
    bun run vite build --logLevel warn
    bun server/main.ts

# Work on the web client at http://localhost:5173, beside a local server.
[parallel]
dev: _dev-server _dev-web

# Play the real bot against an idle bot on the production server.
[env("RUST_LOG", "shuai=info")]
live-match *args:
    cargo run --example live_match -- {{ args }}

# Capture attack-queue scenarios, or manage live accounts, without the solver.
probe *args:
    cargo run -p shuai --no-default-features --example attack_probe -- {{ args }}

[working-directory("web")]
_dev-server: _sim-wasm
    bun --watch server/main.ts

[working-directory("web")]
_dev-web:
    bun run vite

_sim-wasm:
    cargo build --quiet --release --target wasm32-unknown-unknown -p shuai-sim-wasm

_clippy *args:
    cargo clippy --quiet --all-targets {{ args }} -- -D warnings

_fmt-rust *args:
    cargo fmt --all {{ args }}

_fmt-oxfmt *args:
    bunx oxfmt@latest {{ args }}

_fmt-just *args:
    just --fmt {{ args }}
