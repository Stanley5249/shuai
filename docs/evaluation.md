# Evaluate Shuai

Run [the rules checks](game.md#evidence) before measuring strength. A game recorded on a public server can test the simulator. Keep those games out of training and checkpoint selection.

## Before training

Look up the question in [past experiments](experiments/README.md). State the baseline, what you expect to change and which result would rule out the idea. Query existing recordings first. Check the denominator, missing games and whether the runs used the same training schedule.

Run the cheapest test that could change the decision. Replay a position, transform an input or compare search budgets with fixed weights. If the question requires learning, start with a short matched run. Before a long run, explain what remains unknown and how the result will determine the next change.

Save the revision, local changes, settings, seeds, checkpoint hashes and outputs outside the checkout in persistent storage. Keep training and external evaluation data separate. [Record the evidence](experiments/README.md#record-a-decision) when it changes a decision.

## Train

Start independent candidates with `self-play` from random weights. Keep imitation from recordings and timed `practice` runs separate. Never train on external evaluation games.

```text
Rust simulator -> player views -> shared memory -> TT forward
Rust search    <- predictions  <- shared memory <- TT
Rust loss gradients -> TT backward -> two-chip reduction -> AdamW and EMA
```

Rust starts a Python worker and shares a memory-mapped file with it. The worker runs TTNN traces. With the native optimizer, weights and gradients stay on the device between updates. The host still transfers inputs, predictions and loss gradients. See [optimizer ownership](decisions.md#keep-optimizer-state-on-the-tenstorrent-card).

Run `pixi install` in `tt-shuai` on a two-chip N300d host or set `SHUAI_PYTHON` to a compatible Python executable. Run the examples from the repository root in the same shell.

```sh
out=$(mktemp -d)
cargo run --release -p shuai-train -- self-play 731 "$out/model.safetensors" 12
```

Each round advances 512 games by 128 ticks. Search guides move selection. The curriculum moves from tactical positions to full maps. Only completed games with a winner enter the replay buffer. The trainer learns from these moves and discounted outcomes once it has at least 16 episodes. Report truncations and actual update counts. Frequent truncation reduces the supply of training labels. Equal round budgets can yield different amounts of learning.

Use generated maps for training, arena games and smoke tests. A new generator seed cannot test whether the generator matches the current ladder. Full training maps use seeds above the 32-bit range. Only the trainer may use hidden state for labels. Keep decisions limited to the player's view and memory.

### Continuing training

For a fixed round budget, use the native TT optimizer and keep the checkpoint separate from the inference export. To continue an interrupted run, reuse the original seed and **total** round count, including completed rounds.

```sh
export SHUAI_CHECKPOINT="$out/state.safetensors"
cargo run --release -p shuai-train -- self-play 731 "$out/model.safetensors" 12
# After an interruption with a saved round:
SHUAI_RESUME="$SHUAI_CHECKPOINT" cargo run --release -p shuai-train -- self-play 731 "$out/model.safetensors" 12
unset SHUAI_CHECKPOINT
```

The trainer replaces the checkpoint after round one, every ten rounds and at completion. A restart begins after the last saved round. Active games and player memories are rebuilt from their initial random states and moves. The same file holds the replay buffer, reader positions, random streams, schedule progress, FP32 weights, EMA, AdamW moments and update count.

Use the same code, device configuration and dependencies. Map generation, action encoding and search must agree with the saved games. A resumed round must produce the same samples and parameter updates as the uninterrupted run. An export, an optimizer-only checkpoint or a completed schedule cannot resume a fixed-budget run. Timed `practice` restores only optimizer state and starts a new schedule. The legacy worker and CPU optimizer do not support checkpoints.

On an idle N300d, compare three continuous rounds with a new process that resumes after round one. The test compares every tensor and metadata field in the final training state and inference export.

```sh
cargo test --release -p shuai-train --test checkpoint resumed_self_play -- --ignored
```

## Select on development games

Choose the baseline and the change you want to test before running games. Compare the same map pairs. A search experiment keeps the weights fixed and changes only the move selector. A training experiment changes only the checkpoint.

```sh
p="$out/model.safetensors"
REPLAYS="$out/dev" cargo run --release --example arena -- "search:$p" "raw:$p" 20
```

The arena starts at seed 0 and swaps seats after each game. Use an even count. It measures decisions without network deadlines. Repeat against frozen earlier checkpoints. Record wins, losses and draws separately. Use land and army counts to diagnose play. A lead on either measure does not count as a win.

For a change to the standard fighter, freeze the previous fighter and aim for 55% wins in 1,000 games with swapped seats. Stop after five ideas without improvement. This target measures development progress only.

If all games hit the turn limit, report the lack of decisive results. Check whether training ever sees a terminal reward before scaling up. If a change helps only against one opponent, keep the baseline and test the hypothesis on other development opponents. A policy can adapt to moves observed in the current game. Stop if the change depends on the opponent name, a known replay or a test seed.

- `raw:` picks the highest policy probability.
- `search:` uses beam search guided by the policy and estimated enemy positions. It evaluates a shortlist with the value head.
- `hybrid:` adds tactical checks and the opening planner before search. Compare it with `search:` to isolate those additions.
- An unprefixed path uses the existing opening, tactical checks and strategy. Earlier work used Human.exe to develop that strategy. Treat those matches as regressions even with fresh weights.

## Freeze a ladder map pool

Use recent public 1v1 ladder starts for formal duels. Keep the cache outside the repository. The training folder contains the original `index.json` with replay IDs and start times in milliseconds, and the corresponding `gior/<id>.gior` files.

```sh
bun web/server/fetch-replays.ts "$cache" 10200 "$training"
cargo run --release --example maps -- pool "$cache" "$training" > "$out/pool.json"
sha256sum "$out/pool.json"
```

The count limits the recent index, not the number of eligible games. The downloader scans up to 30 days and fetches only games after the last training start. Reuse the cache to resume or use a new directory to refresh. The public feed can overrepresent active players. The sample describes available ladder games in that window.

Pass every previous ladder run directory after `"$training"`, including failed runs and smoke tests. The builder excludes their sampled IDs and boards. It also excludes training IDs and all decodable training boards. Old or unsupported training games are excluded by ID and time. The pool contains only IDs, start times and unique starting boards. Keep the original cache for verification. Never select maps by player, result or game length.

Record the pool hash and candidate before drawing one random seed. Keep the first draw. The sampler ranks boards by SHA-256 of the four big-endian seed bytes followed by the UTF-8 board text. It takes the first 100 without replacement and plays both seats on each. If the pool is too small, collect more games before drawing. Keep large synthetic maps in a separate development suite.

## Test a frozen candidate

Use a trusted local checkout of [Human.exe](https://github.com/EklipZgit/generals-bot) with its dependencies built. Set `HUMAN_DIR` to its root and `HUMAN_PYTHON` to its Python executable. The adapter checks for a clean tracked tree and uses the local endpoint built into revision `8e41f136b5ee1b089c89bc3d1cf3f69458009b32`. Stop the lab first. The example is a two-game smoke test.

```sh
cargo build --release --bin shuai
export SHUAI_NETWORK="$out/model.safetensors"
export SHUAI_POLICY=search
bun web/server/duel.ts target/release/shuai scripts/human "$out/smoke" 3100000000 1
```

For a formal run, append the frozen pool. Use a new output directory and a seed from the reserved range.

```sh
seed=$(bun -e 'console.log(require("node:crypto").randomInt(2 ** 31, 2 ** 32 - 99))')
bun web/server/duel.ts target/release/shuai scripts/human "$out/formal" "$seed" 100 "$out/pool.json"
```

The duel runner builds the simulator and audits the results automatically. To verify a saved run again, use `cargo run --example audit -- "$out/smoke"`. The example seed is public. Exclude it from formal reports.

Both executables receive a loopback endpoint, room and temporary identity through `GENERALS_IO_ENDPOINT`, `GENERALS_IO_ROOM` and `GENERALS_IO_USER_ID`. Each joins the room and votes to start. The default port is 8080 for Human.exe. Other clients can use `DUEL_PORT=0` for a free port. The server assigns seats before arrival, disables built-in players and hides lab routes. It waits 1,500 ms and ticks every 500 ms. Each game uses fresh processes. This tests real client latency on one machine. Processes share the host and filesystem.

Reserve seeds from 2^31 through 2^32 - 1 for external games. Choose the first seed, candidate, opponent revision and pair count before playing. Keep a fresh seed range per run. For a formal report use 100 complete ladder map pairs per opponent. The Human.exe target is at least 110 wins. Count wins over all 200 games, including draws in the denominator. Against a strong opponent, also report the non-loss rate (wins plus draws divided by valid games) to distinguish holding a draw from losing. Keep the win rate separate. The audit reports a percentile interval from 10,000 bootstrap samples of whole pairs. Report each opponent separately. Keep evaluation replays, moves and results out of training, reward design, search tuning and checkpoint selection. Changing seeds cannot undo tuning against an opponent.

Record the code revision, checkpoint hash, training seed and budget, policy, opponent revision, seed range and audit result. Label short runs as smoke tests. If the audit fails, preserve the failed run and investigate it before reporting a score. A failed game cannot be replaced by dropping its map or keeping only the other seat.

The runner records the schedule and file hashes in `run.json`, results from the first executable's perspective in `games.jsonl` and one replay per game. Record dependencies behind wrappers separately. A game without a winner at turn 2,000 is a draw. A crash, disconnect or wall timeout invalidates the run. For ladder runs the audit checks the hash of `pool.json`, recomputes `sample.json` and checks each replay against its assigned board. Without a pool it labels the run as development only and regenerates maps from seeds. In both modes it checks both seats, requires executed moves from both players and replays each result. A replay omits idle turns after the final order, so only the server log establishes the draw deadline.

[Average Joe](https://github.com/strakam/AverageJoe) and [Zerov3](https://github.com/strakam/Zerov3) remain unverified until each has an authenticated checkpoint and a tested client. A retrained or distilled model gets its own name and belongs in development.
