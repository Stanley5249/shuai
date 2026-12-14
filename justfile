set default-list

[windows]
set shell := ["pwsh", "-NoLogo", "-NoProfile", "-Command"]

# Format Rust, documents, configuration, and recipes.
[parallel]
fmt: _fmt-rust _fmt-oxfmt _fmt-just

# Check formatting and Rust lints without changing sources.
[parallel]
check: (_fmt-rust "--check") (_fmt-oxfmt "--check") (_fmt-just "--check") lint

# Lint every target, and game state, Session and the probe without the solver.
lint: (_clippy "--workspace") (_clippy "-p shuai --no-default-features")

# Run workspace target tests and doctests.
test: test-targets test-docs

# Run workspace target tests, such as `just test-targets --stress-count 10`.
test-targets *args:
    cargo nextest run --workspace --all-targets {{ args }}

# Run workspace doctests.
test-docs:
    cargo test --quiet --workspace --doc

# Build API documentation with warnings treated as errors.
[env("RUSTDOCFLAGS", "-D warnings")]
gen-docs:
    cargo doc --quiet --no-deps --workspace

# Run the complete local validation gate.
ci: check test gen-docs

# Play the real bot against an idle bot on the production server.
[env("RUST_LOG", "shuai=info")]
live-match *args:
    cargo run --example live_match -- {{ args }}

# Capture attack-queue scenarios, or manage live accounts, without the solver.
probe *args:
    cargo run -p shuai --no-default-features --example attack_probe -- {{ args }}

_clippy *args:
    cargo clippy --quiet --all-targets {{ args }} -- -D warnings

_fmt-rust *args:
    cargo fmt --all {{ args }}

_fmt-oxfmt *args:
    bunx oxfmt@latest {{ args }}

_fmt-just *args:
    just --fmt {{ args }}
