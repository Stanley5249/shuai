set default-list
set quiet

[windows]
set shell := ["pwsh", "-NoLogo", "-NoProfile", "-Command"]

# Format Rust, Python, docs, configuration and recipes.
[parallel]
fmt: _fmt-rust _fmt-python _oxfmt _just-fmt

# Format first, then apply Rust and web lint fixes.
fix: fmt (_clippy "--fix" "--allow-dirty" "--allow-staged") (_ruff "--fix") (_eslint "--fix") (_stylelint "--fix")

# Check formatting, lints and types.
[parallel]
check: (_fmt-rust "--check") (_fmt-python "--check") (_oxfmt "--check") (_just-fmt "--check") lint typecheck

# Lint Rust, Python, TOML and the page.
[parallel]
lint: _clippy _ruff _tombi _eslint _stylelint

# Check the types of the page.
[working-directory("web")]
typecheck:
    bun run svelte-check --incremental --fail-on-warnings --output human

# Run workspace tests, doctests and web tests.
test: test-targets test-docs test-web

# Run checks, tests, API docs and the dependency audit.
ci: check test _gen-docs _cargo-deny

# Build the page and play against the default bot.
prod: build-web
    cargo shuai play

# Serve the page with hot reload, beside a server on port 8080.
[parallel]
dev: _dev-server _dev-web

# Run Rust targets with optional nextest flags.
test-targets *args:
    cargo nextest run --workspace --all-targets --status-level fail --final-status-level fail {{ args }}

# Run Rust doctests.
test-docs:
    cargo test --quiet --workspace --doc

# Test the page, also in a browser. Run `bunx playwright install chromium` in web/ once.
[working-directory("web")]
test-web:
    bun test --only-failures
    bun tests/layout.ts

# Play the page with two browsers, take pictures of each screen and then act at random.
[working-directory("web")]
review-web folder seed="1" steps="300": build-web
    bun tests/review.ts {{ quote(absolute_path(folder)) }} {{ seed }} {{ steps }}

# Build the page that `shuai play` and `shuai serve` show.
[working-directory("web")]
build-web:
    bun run vite build --logLevel warn

# Build API docs and reject warnings.
[env("RUSTDOCFLAGS", "-D warnings")]
_gen-docs:
    cargo doc --quiet --no-deps --workspace

_fmt-rust *args:
    cargo fmt --all {{ args }}

_fmt-python *args:
    uvx ruff@latest format --quiet {{ args }} python scripts

_oxfmt *args:
    bunx oxfmt@latest {{ args }}

_just-fmt *args:
    just --fmt {{ args }}

_clippy *args:
    cargo clippy --quiet --workspace --all-targets {{ args }} -- -D warnings

_ruff *args:
    uvx ruff@latest check --quiet {{ args }} python scripts

_tombi:
    uvx tombi@latest lint --quiet --error-on-warnings

_cargo-deny:
    cargo deny --log-level error check

[working-directory("web")]
_eslint *args:
    bun run eslint . --max-warnings 0 {{ args }}

[working-directory("web")]
_stylelint *args:
    bun run stylelint "src/**/*.{css,svelte}" --max-warnings 0 {{ args }}

_dev-server:
    cargo run --quiet --bin shuai -- serve

[working-directory("web")]
_dev-web:
    bun run vite
