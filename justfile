set default-list

[windows]
set shell := ["pwsh", "-NoLogo", "-NoProfile", "-Command"]

# Format Rust, documents, configuration, and recipes.
[parallel]
fmt: _fmt-rust _fmt-oxfmt _fmt-just

# Check formatting, lints and types without changing sources.
[parallel]
check: (_fmt-rust "--check") (_fmt-oxfmt "--check") (_fmt-just "--check") lint lint-web lint-styles typecheck-web typecheck-server

# Check Rust formatting and clippy only (fast loop when web files did not change).
[parallel]
check-rust: (_fmt-rust "--check") lint

# Lint every Rust target.
lint:
    cargo clippy --quiet --workspace --all-targets -- -D warnings

# Lint the lab and the local server.
[working-directory("web")]
lint-web:
    bun run eslint . --max-warnings 0

# Reject colors, sizes and spaces outside the lab's theme.
[working-directory("web")]
lint-styles:
    bun run stylelint "src/**/*.{css,svelte}" --max-warnings 0

# Check the types of the lab.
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

# Run fast bot, search, and training unit tests (skipping slow opening/Socket.IO suites).
test-bot *args:
    cargo nextest run -p shuai-net -p shuai-train {{ args }}

# Run workspace doctests.
test-docs:
    cargo test --quiet --workspace --doc

# Test the lab's logic, and the local server with real Socket.IO clients.
[working-directory("web")]
test-web: _sim-wasm
    bun test

# Prove the rules of the opening planner with Verus, which Pixi installs into `spec`.
prove:
    pixi run --manifest-path spec/pixi.toml verus

# Compare the opening planner with CP-SAT on 1,000 maps, which takes several minutes.
cross-check:
    cargo test --release -p shuai-cpsat --test planner -- --ignored --nocapture

# Build API documentation with warnings treated as errors.
[env("RUSTDOCFLAGS", "-D warnings")]
gen-docs:
    cargo doc --quiet --no-deps --workspace

# Run the complete local validation gate.
ci: check test gen-docs

# Open the lab on http://127.0.0.1:8080, beside rooms for bots that speak the generals.io protocol.
[working-directory("web")]
serve: _sim-wasm
    bun run vite build --logLevel warn
    bun server/main.ts

# Work on the lab at http://localhost:5173, beside a local server.
[parallel]
dev: _dev-server _dev-web

# Compare two Shuai checkpoints, such as `just arena networks/a.safetensors networks/b.safetensors 200`.
arena *args:
    cargo run --quiet --release -p shuai-net --example arena -- {{ args }}

# Compare two Shuai checkpoints on a single Wormhole chip with concurrent batching.
tt-arena *args:
    cargo run --quiet --release -p shuai --example tt_arena -- {{ args }}

# Replay and audit all Parquet recordings in one or two `SHUAI_RECORD` directories.
replay-audit *args:
    cargo run --quiet --release -p shuai-train --example replay_audit -- {{ args }}

# Report who won the recorded games of a bot, such as `just results replays shuai`.
results *args:
    cargo run --quiet --release -p shuai-sim --example results -- {{ args }}

# Train the Shuai network, such as `just train imitate <replays> <output> 60`.
train *args:
    cargo run --quiet --release -p shuai-train -- {{ args }}

# Play the real bot against an idle bot on the production server.
[env("RUST_LOG", "shuai=info")]
live-match *args:
    cargo run --example live_match -- {{ args }}

# Capture attack-queue scenarios, or manage live accounts.
probe *args:
    cargo run -p shuai --example attack_probe -- {{ args }}

[working-directory("web")]
_dev-server: _sim-wasm
    bun --watch server/main.ts

[working-directory("web")]
_dev-web:
    bun run vite

[env("RUSTFLAGS", "-C target-feature=+simd128")]
_sim-wasm:
    cargo build --quiet --release --target wasm32-unknown-unknown -p shuai-sim-wasm

_fmt-rust *args:
    cargo fmt --all {{ args }}

_fmt-oxfmt *args:
    bunx oxfmt@latest {{ args }}

_fmt-just *args:
    just --fmt {{ args }}

# Play two external Socket.IO clients twice per map.
duel first second folder seed pairs: _sim-wasm
    bun web/server/duel.ts "{{ first }}" "{{ second }}" "{{ folder }}" "{{ seed }}" "{{ pairs }}"
    just audit "{{ folder }}"

# Compare captured live updates and public ladder results with the simulator.
oracle:
    cargo test -p shuai-sim --lib --test live
    cargo run --quiet -p shuai-sim --example oracle

# Verify the schedule, moves and outcomes of a finished duel.
audit folder:
    cargo run --quiet -p shuai-sim --example audit -- "{{ folder }}"

# Check formatting, lints, types and CPU reference tests for `tt-shuai`.
[working-directory("tt-shuai")]
tt-check:
    pixi run ruff format --check .
    pixi run ruff check .
    pixi run pyrefly check
    pixi run pytest

# Run Wormhole N300d device correctness and inference tests for `tt-shuai`.
[working-directory("tt-shuai")]
tt-test-device:
    pixi run pytest -m device -v
