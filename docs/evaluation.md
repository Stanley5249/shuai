# Evaluate Shuai

Run [the rules checks](game.md#evidence) before measuring strength. A game recorded on a public server can test the simulator. Keep those games out of training and checkpoint selection.

## Before training

Find the [research question](ideas/README.md) and check [past experiments](experiments/README.md). State the baseline, what you expect to change and which result would rule out the idea. Query existing recordings first. Check the denominator, missing games and whether the runs used the same training schedule.

Run the cheapest test that could change the decision. Replay a position, transform an input or compare search budgets with fixed weights. If the question requires learning, start with a short matched run. Before a long run, explain what remains unknown and how the result will determine the next change.

Save the revision, local changes, settings, seeds, checkpoint hashes and outputs outside the checkout in persistent storage. Keep training and external evaluation data separate. [Record the evidence](experiments/README.md#record-a-decision) when it changes a decision.

The [latent economy experiment](experiments/2026-12-27-latent-economy.md) left four rules:

- Compare training ideas at equal time as well as at equal rounds.
- Stop a PPO run whose `first_kl` is not zero. It is learning from moves that another network made.
- Let a live smoke test play games to the end, with a win and a loss.
- Test a search live before relying on it. A gain against the same network may not carry over.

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

### Train with PPO

`ppo` replaces search targets with proximal policy optimization on games between copies of one policy. Each decision needs one forward pass, so a round of 65,536 decisions takes about five seconds. The rewards read true land, army and cities from the simulator. The policy reads only its own observations. Full maps start where the planned opening ends, so judge the weights with `planned:`.

```sh
SHUAI_RECORD="$out" SHUAI_SNAPSHOTS="$out/snaps" SHUAI_CHECKPOINT="$out/state.safetensors" \
    cargo run --release -p shuai-train -- ppo 731 "$out/model.safetensors" 300
```

A path after the round count continues from those weights. `SHUAI_PPO="rate=1e-4,entropy=0.001"` overrides the settings that `metrics.jsonl` lists on its first line. Read these fields before trusting a run.

- `value_explained` compares the critic with the shaped, bootstrapped return target. Check match results separately.
- `entropy` close to `uniform_entropy` means random play.
- `kl` compares the rollout distribution with the policy just before each update over all legal moves. The round log averages those batches. `ratio_outside_clip` counts the fraction of chosen action ratios outside the PPO interval, even when the loss still has a gradient.

Set `keep_percent` in `SHUAI_PPO` to 25, 50 or 100 (default). PPO normalizes advantages across the full rollout and keeps the largest absolute values before shuffling. Ties favor earlier decisions. With 64 ticks and one epoch this gives 16, 32 or 64 optimizer updates. Choose a tick count that keeps whole batches. Repeat the setting on resume.

A resumed run keeps the schedule and starts new games, so it does not repeat the uninterrupted run.

### Learn dynamics and the economy

A network with dynamics also predicts the position after both players move. `SHUAI_DYNAMICS=1` adds one layer for that to the first weights. The run then needs `dreams`, because nothing else trains the layer.

```sh
export SHUAI_DYNAMICS=1 SHUAI_LEAGUE="$guests"
export SHUAI_PPO="sharpness=4,small_maps=0,shaping=0,keep_percent=25,rate=1e-4,critic_rounds=5,rival=0.2,league=0.5,economy=1,dreams=256,dream_critic=20,dream_latent=4"
cargo run --release -p shuai-train -- ppo 51 "$out/model.safetensors" 10000 "$first"
```

- `shaping=0` rewards only the result of a game.
- `economy` weighs the prediction of both players' land and army over 10, 50 and 200 ticks.
- `dreams` boards of each batch follow the recorded moves for `dream_steps` ticks without a new observation. They learn the true board, the economy and the result. `dream_critic` also matches the critic at the real position that followed, and `dream_latent` its latent position.
- `league` lets earlier snapshots play in a share of every second table's games. `SHUAI_LEAGUE` names a folder of frozen networks that join them.

Load [dream_history.sql](../crates/shuai-train/dream_history.sql) to query these runs. `dreams` compares each depth with expecting no change, `economy` does so for each horizon and `league` counts wins against earlier snapshots. `first_kl` must stay near zero. A larger value means that the policy learns from moves that another network made.

Two probes play new maps with a snapshot and write CSV tables outside the repository.

```sh
cargo run --release --example foresee -- "$p" "$p" 24 7600000 "$out/foresee"
cargo run --release --example verdict -- "$p" 16 7400000 16 20 8 "$out/verdict.csv" sims=64
```

`foresee` measures how far the imagined positions drift and how well the economy fits games that nobody trained on. `verdict` plays each likely move forward with the exact rules and compares the result with what the network imagined. It judges one half of the playouts by the other, because the same luck would otherwise count twice. `habits` counts waiting, loops, captures and the largest army in replays.

Both trainers publish the Parquet tables below. PPO also appends to `metrics.jsonl` for live readers. Each attempt starts with its settings. Use Parquet for rollback-aware analysis. Burn-in games that finish before round one are excluded. Games still in progress retain their opening and burn-in moves for replay. Sampled decisions begin at `warmup_ticks`.

For older PPO runs with only JSONL, set `runs` as below and load [ppo_history.sql](../crates/shuai-train/ppo_history.sql) instead of `recording.sql`. It numbers attempts by run header and keeps rolled-back rows. Use `FROM ppo_history, unnest(gradients) AS t(g) WHERE g.matrix = 'answer'` to inspect samples. Older logs lack individual minibatches and replays.

### Inspect self-play

Use a fresh directory per run outside the repository. Recording is optional. Keep the same directory and total round count when you resume.

```sh
out=$(mktemp -d)
export SHUAI_RECORD="$out" SHUAI_CHECKPOINT="$out/state.safetensors" SHUAI_SNAPSHOTS="$out/checkpoints"
cargo run --release -p shuai-train -- self-play 731 "$out/model.safetensors" 60
```

After the first round, run this from the repository root in another shell. Set `SHUAI_RECORD` there to the same directory. A glob such as `/path/to/runs/*` compares runs. Keep `run` in cross-run joins.

```sh
uv run --no-project --with duckdb python - <<'PY'
import os
from pathlib import Path
import duckdb

db = duckdb.connect()
db.execute("SET VARIABLE runs = ?", [os.environ["SHUAI_RECORD"]])
db.execute(Path("crates/shuai-train/recording.sql").read_text())
db.sql("FROM outcomes ORDER BY round_id DESC LIMIT 12").show()
db.sql("""
    SELECT run, tier, truncated, count(*) AS seats,
           countif(first_contact_tick IS NULL) AS never_saw_enemy,
           countif(first_sighting_tick IS NULL) AS never_saw_general,
           countif(first_general_attack_tick IS NOT NULL) AS attacked_general
    FROM player_games GROUP BY ALL
""").show()
game = db.execute("""
    SELECT run, game_id FROM games
    ORDER BY truncated DESC, round_id DESC, game_id LIMIT 1
""").fetchone()
if game:
    replay = db.execute("SELECT to_json(r) FROM replay(?, ?) r", game).fetchone()[0]
    path = Path(game[0]) / (game[1] + ".json")
    path.write_text(replay)
    print(path)
PY
```

Open the exported JSON in the Lab under Replay > Choose File. The Lab checks the executed moves and winner against the simulator. JSON preserves the final tick even if both players waited. To share a standard `.gior`, use the Lab download or run `cargo run -p shuai-train -- export-replay <game.json> <output.gior>`. Keep the JSON for trailing waits and keep original server files for audits.

The trainer writes Parquet with Zstd level 1. DuckDB reads completed rounds directly, including older Snappy files. Schema 2 records all finished games, including timeouts. Start a new recording directory if resuming a checkpoint from schema 1. Keep the earlier directory for its sampled `.gior` files.

- `maps.setup` holds the original setup, including tile order, teams and speed. Join on `(run, game_id)`. Sort `moves` and `exits` by `sequence` within a game to preserve same-tick order. Both use zero-based ticks.
- `decisions` contains both players' choices for about one game in 32. A null source means pass. Compare with executed `moves` by player and tick. Search advantages are signed integers in units of 1/127. They are null when the trainer stored no search target.
- `rounds` counts per-round simulator ticks across all tables, excluding warmup and search. Each tick gives both players a decision. Two ticks advance the displayed turn by one. `round_id` on a game marks the round it ended.
- `updates` records optimizer steps, pre-clip gradient norms and batch means. `general_probability` is the mean probability assigned to the true location.
- `games` includes timeouts with a null winner. `player_games` records the first observed enemy tile, first observed enemy general and first executed attack on that general. Attack and final score data come from the simulator after play.

The trainer publishes each complete directory under `rounds/` by rename. `run.json` records settings and restart points. On resume, rounds after the restored checkpoint move to `superseded/`. A recording failure prints a warning and stops recording. Training and checkpointing continue independently. Check for missing round numbers before comparing results.

### Diagnose a training update

Run [diagnostics.sql](../crates/shuai-train/diagnostics.sql) after loading the views. The query groups PPO updates by round and epoch. Compare `max_kl` with `mean_kl` and inspect the actual learning rate in `updates`. Missing fields stay null. `policy_behavior` counts passes, half moves and immediate reversals in sampled decisions by ending round and map tier. Use the [fixed CPU benchmark](experiments/2026-12-26-belief.md) to isolate the general loss.

With `SHUAI_RECORD`, the TT optimizer samples every 64th update across restarts. Set `SHUAI_GRADIENT_INTERVAL=1` for a short probe or `0` to disable it. After loading the views, query runs that contain `gradients.parquet`.

```sql
FROM matrix_diagnostics() ORDER BY run, epoch, median_update;

SELECT run, attempt_id, round_id, optimizer_step, epoch, kl, update_ratio
FROM gradients() WHERE matrix = 'answer'
ORDER BY update_ratio DESC LIMIT 20;
```

`gradients()` joins each matrix sample to the same optimizer update. The TT reduces each matrix after summing across chips, before clipping. The gradient includes all losses. `zero_ratio` counts exact zeros in the reduced gradient. `update_ratio` is the L2 norm of the actual FP32 AdamW change divided by the previous weight norm. A zero denominator gives null. The host reads scalar reductions and computes square roots and ratios.

| Metric | Meaning |
| --- | --- |
| `clipped_fraction` | Fraction of measured updates above the configured gradient limit |
| `hidden_nll` | Mean negative log probability of the enemy general before the first sighting, with a probability floor of `1e-9` |
| `logit_span` | Mean difference between the highest and lowest legal policy logits, including pass |
| `policy_grad_rms` | Root mean square of the per-board policy logit gradient norm before batch scaling. Skipped policies contribute zero. |

### Match a training update to a TT flight

With `SHUAI_RECORD` set, use `RUST_LOG=shuai_train=debug` for one log event per optimizer update. The run keeps its `run_id` across restarts. Each process gets a new `attempt_id` so repeating a round after a rollback does not reuse the same identifiers. Older rounds without these fields return null.

Use a fresh directory and the native optimizer. Replace `42` with the flight number. The same prefix works with `self-play`.

```sh
cargo build --release -p shuai-train
out=$(mktemp -d)
export SHUAI_RECORD="$out"
SHUAI_SHAPE=small SHUAI_PPO="burn_in=0" tt-pilot record -- target/release/shuai-train ppo 731 "$out/model.safetensors" 2
tt-pilot query 42 --json "SELECT name, text AS run_id, c AS attempt_id, a AS round_id, b AS optimizer_step, end_ns - start_ns AS host_ns FROM events WHERE name LIKE 'shuai.%'" > "$out/spans.json"
```

Load the views for this run. Pass the exported file to DuckDB.

```sql
SELECT run_id, attempt_id, round_id, optimizer_step, kl,
       learn_ms, worker_learn_ms, grade_ms, step_ms, worker_step_ms
FROM flight_updates(getvariable('runs') || '/spans.json')
ORDER BY step_ms DESC LIMIT 20;
```

The join uses all four IDs and leaves unmatched durations null. Rust times include IPC. Worker spans include host waits and can end before queued kernels finish. Use the flight timeline for device time. Rollout and bootstrap `shuai.answer` calls have step zero. Burn-in precedes the first tagged round.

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
- `planned:` adds the opening planner and tactical checks to `raw:`. Compare it with `hybrid:` to isolate the search.
- `search:` uses beam search guided by the policy and estimated enemy positions. It evaluates a shortlist with the value head.
- `latent:` searches in the latent space of a network with dynamics. `latent[sims=64,scale=0.5]:<weights>` sets its budget and how much its values count.
- `planned[views=24]:<weights>` averages the policy over turned and shifted views of the map.
- `hybrid:` adds tactical checks and the opening planner before search. Compare it with `search:` to isolate those additions.
- An unprefixed path uses the existing opening, tactical checks and strategy. Earlier work used Human.exe to develop that strategy. Treat those matches as regressions even with fresh weights.
- `standard[growth=1.6,watch=14]:<weights>` plays the strategy in another `Style`.
- `cargo run --release -p shuai-train -- rollout <weights> <seed> <pairs> [settings] [opponent settings]` compares rollout searches on the card. `serve <weights> <address> [settings]` answers live games, and `SHUAI_SERVER=<address>` sends the bot there. `budget=180` keeps playing batches of games until the next one would pass 180 ms. Give it weights without dynamics.
- `cargo run --release -p shuai-train -- trial <width | depth | games> <weights> <seed> <games> <positions>` judges fixed searches on the same positions, without matches. Use it to [reject a search idea](experiments/2026-12-27-search-budget.md#how-did-we-judge-a-move) before a match.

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

Use a trusted local checkout of [Human.exe](https://github.com/EklipZgit/generals-bot) with its dependencies built. Set `HUMAN_DIR` to its root and `HUMAN_PYTHON` to its Python executable. The adapter checks for a clean tracked tree at revision `8e41f136b5ee1b089c89bc3d1cf3f69458009b32` and points it at the duel's port. The example is a two-game smoke test.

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

Both executables receive a loopback endpoint, room and temporary identity through `GENERALS_IO_ENDPOINT`, `GENERALS_IO_ROOM` and `GENERALS_IO_USER_ID`. Each joins the room and votes to start. The default port is 8080. `DUEL_PORT=0` takes a free one, so duels can run side by side. `scripts/duels <folder> <first seed> <pairs> [jobs]` does that against Human.exe with the policy in `SHUAI_POLICY`. `HUMAN_START=scripts/human-past` plays an older revision instead. `scripts/human_past.py` lists the revisions it accepts and only changes how they connect. The server assigns seats before arrival, disables built-in players and hides lab routes. It waits 1,500 ms and ticks every 500 ms. Each game uses fresh processes. This tests real client latency on one machine. Processes share the host and filesystem.

Reserve seeds from 2^31 through 2^32 - 1 for external games. Choose the first seed, candidate, opponent revision and pair count before playing. Keep a fresh seed range per run. For a formal report use 100 complete ladder map pairs per opponent. The Human.exe target is at least 110 wins. Count wins over all 200 games, including draws in the denominator. Against a strong opponent, also report the non-loss rate (wins plus draws divided by valid games) to distinguish holding a draw from losing. Keep the win rate separate. The audit reports a percentile interval from 10,000 bootstrap samples of whole pairs. Report each opponent separately. Keep evaluation replays, moves and results out of training, reward design, search tuning and checkpoint selection. Changing seeds cannot undo tuning against an opponent.

Record the code revision, checkpoint hash, training seed and budget, policy, opponent revision, seed range and audit result. Label short runs as smoke tests. If the audit fails, preserve the failed run and investigate it before reporting a score. A failed game cannot be replaced by dropping its map or keeping only the other seat.

The runner records the schedule and file hashes in `run.json`, results from the first executable's perspective in `games.jsonl` and one replay per game. Record dependencies behind wrappers separately. A game without a winner at turn 2,000 is a draw. A crash, disconnect or wall timeout invalidates the run. For ladder runs the audit checks the hash of `pool.json`, recomputes `sample.json` and checks each replay against its assigned board. Without a pool it labels the run as development only and regenerates maps from seeds. In both modes it checks both seats, requires executed moves from both players and replays each result. A replay omits idle turns after the final order, so only the server log establishes the draw deadline.

[Average Joe](https://github.com/strakam/AverageJoe) and [Zerov3](https://github.com/strakam/Zerov3) remain unverified until each has an authenticated checkpoint and a tested client. A retrained or distilled model gets its own name and belongs in development.
