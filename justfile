set default-list
set quiet

[windows]
set shell := ["pwsh", "-NoLogo", "-NoProfile", "-Command"]

# Format Rust, docs, configuration and recipes.
[parallel]
fmt: _fmt-rust _oxfmt _just-fmt

# Format first, then apply Rust and web lint fixes.
fix: fmt (_clippy "--fix" "--allow-dirty" "--allow-staged") (_eslint "--fix") (_stylelint "--fix")

# Check formatting, lints and types.
[parallel]
check: (_fmt-rust "--check") (_oxfmt "--check") (_just-fmt "--check") lint typecheck

# Lint Rust, the lab and the server.
[parallel]
lint: _clippy _eslint _stylelint

# Check Svelte and server types.
[parallel]
typecheck: _typecheck-web _typecheck-server

# Run workspace tests, doctests and web tests.
test: test-targets test-docs test-web

# Run checks, tests, the lab build and API docs.
ci: check test _build-web _gen-docs

# Run the lab with hot reload and a local server.
[parallel]
dev: _dev-server _dev-web

# Serve the built lab and bot rooms on http://127.0.0.1:8080.
[working-directory("web")]
prod: _build-web
    bun server/main.ts

# Run Rust targets with optional nextest flags.
test-targets *args:
    cargo nextest run --workspace --all-targets --status-level fail --final-status-level fail {{ args }}

# Run Rust doctests.
test-docs:
    cargo test --quiet --workspace --doc

# Test the lab and local Socket.IO server.
[working-directory("web")]
test-web: _build-wasm
    bun test --only-failures

# Build API docs and reject warnings.
[env("RUSTDOCFLAGS", "-D warnings")]
_gen-docs:
    cargo doc --quiet --no-deps --workspace

_fmt-rust *args:
    cargo fmt --all {{ args }}

_oxfmt *args:
    bunx oxfmt@latest {{ args }}

_just-fmt *args:
    just --fmt {{ args }}

_clippy *args:
    cargo clippy --quiet --workspace --all-targets {{ args }} -- -D warnings

[working-directory("web")]
_eslint *args:
    bun run eslint . --max-warnings 0 {{ args }}

[working-directory("web")]
_stylelint *args:
    bun run stylelint "src/**/*.{css,svelte}" --max-warnings 0 {{ args }}

[working-directory("web")]
_typecheck-web:
    bun run svelte-check --tsconfig tsconfig.app.json --fail-on-warnings --output human

[working-directory("web")]
_typecheck-server:
    bun run tsc -p tsconfig.server.json

[working-directory("web")]
_dev-server: _build-wasm
    bun --watch server/main.ts

[working-directory("web")]
_dev-web:
    bun run vite

[working-directory("web")]
_build-web: _build-wasm
    bun run vite build --logLevel warn

_build-wasm:
    cargo build --quiet --release --target wasm32-unknown-unknown -p shuai-sim-wasm
