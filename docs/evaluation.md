# Evaluate Shuai

Run [the rules checks](game.md#evidence) before measuring strength. A game recorded on a public server can test the simulator. Keep those games out of training and checkpoint selection.

## Before training

Find the [research question](ideas/README.md) and check [past experiments](experiments/README.md). State the baseline, what you expect to change and which result would rule out the idea. Query existing runs first, with `uv run scripts/sql.py "FROM scores"` for games or the [views of a recording](#inspect-self-play) for training. Check the denominator, missing games and whether the runs used the same training schedule.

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

Run `pixi install -e tt` on a two-chip N300d host or set `SHUAI_PYTHON` to a compatible Python executable. Run the examples from the repository root in the same shell.

```sh
tt-pilot run cargo run --release -p shuai-train -- start self-play 731 12
```

The trainer prints a run ID. Set `out="$(cargo shuai directory)/training/$id"` for the examples below. Use `tt-pilot run cargo run --release -p shuai-train -- resume "$id"` after an interruption. See [model storage](models.md) for the files and checks.

Each round advances 512 games by 128 ticks. Search guides move selection. The curriculum moves from tactical positions to full maps. Only completed games with a winner enter the replay buffer. The trainer learns from these moves and discounted outcomes once it has at least 16 episodes. Report truncations and actual update counts. Frequent truncation reduces the supply of training labels. Equal round budgets can yield different amounts of learning.

Use generated maps for training, arena games and smoke tests. A new generator seed cannot test whether the generator matches the current ladder. Full training maps use seeds above the 32-bit range. Only the trainer may use hidden state for labels. Keep decisions limited to the player's view and memory.

### Train with PPO

`ppo` replaces search targets with proximal policy optimization on games between copies of one policy. Each decision needs one forward pass, so a round of 65,536 decisions takes about five seconds. The rewards read true land, army and cities from the simulator. The policy reads only its own observations. Full maps start where the planned opening ends, so judge the weights with `planned:`.

```sh
tt-pilot run cargo run --release -p shuai-train -- start ppo 731 300
```

A model name or path after the round count starts a new run from those weights. `SHUAI_PPO="rate=1e-4,entropy=0.001"` overrides the settings recorded in the first metrics event. Read these fields before trusting a run.

- `value_explained` compares the critic with the shaped, bootstrapped return target. Check match results separately.
- `entropy` close to `uniform_entropy` means random play.
- `kl` compares the rollout distribution with the policy just before each update over all legal moves. The round log averages those batches. `ratio_outside_clip` counts the fraction of chosen action ratios outside the PPO interval, even when the loss still has a gradient.

Judge a run by the average of its last snapshots. A single snapshot carries the noise of the last updates while the learning rate is high. In a [run of 20,000 rounds](experiments/2026-12-29-strategy.md) round 3,000 won 41% against the first weights, but the average of rounds 2,500 to 3,450 won 53%.

```sh
uv run scripts/average.py "$out/average.safetensors" "$out"/snaps/round-0{25,26,27,28,29,30,31,32,33,34}*.safetensors
```

Set `keep_percent` in `SHUAI_PPO` to 25, 50 or 100 (default). PPO normalizes advantages across the full rollout and keeps the largest absolute values before shuffling. Ties favor earlier decisions. With 64 ticks and one epoch this gives 16, 32 or 64 optimizer updates. Choose a tick count that keeps whole batches. Repeat the setting on resume.

`SHUAI_CHECKPOINT` stores the optimizer, the running games, the random streams and the league. A run that continues with `SHUAI_RESUME` repeats the uninterrupted run bit for bit. It needs the original seed, total rounds, settings, map pool and shape, and refuses others. A run that was killed loses at most the ten rounds since the last checkpoint.

These settings matter for a run from random weights.

- `SHUAI_TRAIN_MAPS` names a pool of replay maps for the starts. Without it the generator makes them.
- `SHUAI_ARCH=geovit` picks the spatial network and `SHUAI_SHAPE` its size.
- `skip_opening=true` starts at turn zero. The default plays the proved opening first. With a map pool the trainer plans every opening at startup, which takes about 25 seconds for 5,308 maps. Without a pool each game plans its own while the card waits, so use a pool for long runs.
- `late_start=0.3` lets one player of 30% of the full games start its opening 2 to 20 ticks late, so it begins behind in land and army. `cheap_cities=0.3` lowers the price of all neutral cities by one random factor in 30% of them.
- `distance_curriculum=true` moves both generals on a full-size map, first 2 to 6 steps apart and at last 17 to 28. Each distance gets a fifth of the run.
- `gated_curriculum=true` replaces that schedule. The distance grows when 75% of recent games have a winner, and shrinks at 35%. `stage` in the log is the current distance.
- `entropy` falls to `entropy_end` over the run.
- `truncate_as_terminal=true` scores a timeout as zero. The default leaves the last step out of the loss.

Watch the share of `full.decided` games. When it falls to zero while `entropy` falls too, both seats have learned to pass. See the [runs that collapsed](experiments/2026-12-29-from-scratch.md).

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

Load [dream_history.sql](../scripts/dream_history.sql) to query these runs. `dreams` compares each depth with expecting no change, `economy` does so for each horizon and `league` counts wins against earlier snapshots. `first_kl` must stay near zero. A larger value means that the policy learns from moves that another network made.

A probe plays new maps with a snapshot and writes CSV tables outside the repository.

```sh
cargo run --release --example foresee -- "$p" "$p" 24 7600000 "$out/foresee"
```

`foresee` measures how far the imagined positions drift and how well the economy fits games that nobody trained on. `habits` counts waiting, loops, captures and the largest army in replays.

Both trainers publish the Parquet tables below. PPO publishes `metrics.parquet` with each completed round. Each attempt starts with its settings. Use Parquet for rollback-aware analysis. Burn-in games that finish before round one are excluded. Games still in progress retain their opening and burn-in moves for replay. Sampled decisions begin at `warmup_ticks`.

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
db.execute(Path("scripts/recording.sql").read_text())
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

Open the exported JSON on the page under Replays > Open File. The server checks the executed moves and winner against the simulator. JSON preserves the final tick even if both players waited. To share a standard `.gior`, run `cargo run -p shuai-train -- export-replay <game.json> <output.gior>`. Keep the JSON for trailing waits and keep original server files for audits.

The trainer writes Parquet with Zstd level 1. DuckDB reads completed rounds directly, including older Snappy files. Schema 2 records all finished games, including timeouts. Start a new recording directory if resuming a checkpoint from schema 1. Keep the earlier directory for its sampled `.gior` files.

- `maps.setup` holds the original setup, including tile order, teams and speed. Join on `(run, game_id)`. Sort `moves` and `exits` by `sequence` within a game to preserve same-tick order. Both use zero-based ticks.
- `decisions` contains both players' choices for about one game in 32. A null source means pass. Compare with executed `moves` by player and tick. Search advantages are signed integers in units of 1/127. They are null when the trainer stored no search target.
- `rounds` counts per-round simulator ticks across all tables, excluding warmup and search. Each tick gives both players a decision. Two ticks advance the displayed turn by one. `round_id` on a game marks the round it ended.
- `updates` records optimizer steps, pre-clip gradient norms and batch means. `general_probability` is the mean probability assigned to the true location.
- `games` includes timeouts with a null winner. `player_games` records the first observed enemy tile, first observed enemy general and first executed attack on that general. Attack and final score data come from the simulator after play.

The trainer publishes each complete directory under `rounds/` by rename. The database records settings and restart points. On resume, rounds after the restored checkpoint move to `superseded/`. A recording failure prints a warning and stops recording. Training and checkpointing continue independently. Check for missing round numbers before comparing results.

### Diagnose a training update

Run [diagnostics.sql](../scripts/diagnostics.sql) after loading the views. The query groups PPO updates by round and epoch. Compare `max_kl` with `mean_kl` and inspect the actual learning rate in `updates`. Missing fields stay null. `policy_behavior` counts passes, half moves and immediate reversals in sampled decisions by ending round and map tier. Use the [fixed CPU benchmark](experiments/2026-12-26-belief.md) to isolate the general loss.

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
SHUAI_SHAPE=small SHUAI_PPO="burn_in=0" tt-pilot run --record ops -- target/release/shuai-train ppo 731 "$out/model.safetensors" 2
tt-pilot query 42 --json "SELECT name, text AS run_id, c AS attempt_id, a AS round_id, b AS optimizer_step, end_ns - start_ns AS host_ns FROM events WHERE name LIKE 'shuai.%'" > "$out/spans.json"
```

Load the views for this run. Pass the exported file to DuckDB.

```sql
SELECT run_id, attempt_id, round_id, optimizer_step, kl,
       learn_ms, worker_learn_ms, grade_ms, step_ms, worker_step_ms
FROM flight_updates(getvariable('runs') || '/spans.json')
ORDER BY step_ms DESC LIMIT 20;
```

The trainer attaches completed Parquet tables to the current flight. `tt-pilot query 42 "FROM updates"` reads the losses during training. With operation recording, `tt-pilot query 42 "FROM training"` joins updates to host and chip times. The [tt-pilot guide](https://github.com/Stanley5249/tt-pilot/blob/main/docs/usage.md#add-your-own-measurements) explains how to add more views. To see whether the card waits for the host, compare `ns` with `wait_for_host_ns` in `replays`. Leave `--record` off for long runs.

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

Use the same code, device configuration and dependencies. Map generation, action encoding and search must agree with the saved games. A resumed round must produce the same samples and parameter updates as the uninterrupted run. An export, an optimizer-only checkpoint or a completed schedule cannot resume a fixed-budget run. Timed `practice` restores only optimizer state and starts a new schedule. The CPU optimizer does not support checkpoints.

On an idle N300d, compare three continuous rounds with a new process that resumes after round one. The test compares every tensor and metadata field in the final training state and inference export.

```sh
cargo test --release -p shuai-train --test checkpoint resumed_self_play -- --ignored
```

## Select on development games

Choose the baseline and the change you want to test before running games. Compare the same map pairs. A search experiment keeps the weights fixed and changes only the move selector. A training experiment changes only the checkpoint.

```sh
p="$out/model.safetensors"
cargo shuai arena "planned:$p" "$p" --games 20 --all-replays
```

The arena starts at seed 0 and swaps seats after each game. Use an even count. `--pool <maps.json>` plays on replay maps and refuses a pool that is too small. The arena reports whole map pairs, a sign test and a paired bootstrap interval. Name several opponents to play against each of them. The results go to a new folder in `runs`, in the [data folder](architecture.md#data). `--device tt` shares the card between all games. It measures decisions without network deadlines. Repeat against frozen earlier checkpoints. Record wins, losses and draws separately. Use land and army counts to diagnose play. A lead on either measure does not count as a win.

For a change to the standard fighter, freeze the previous fighter and aim for 55% wins in 1,000 games with swapped seats. Stop after five ideas without improvement. This target measures development progress only.

If all games hit the turn limit, report the lack of decisive results. Check whether training ever sees a terminal reward before scaling up. If a change helps only against one opponent, keep the baseline and test the hypothesis on other development opponents. A policy can adapt to moves observed in the current game. Stop if the change depends on the opponent name, a known replay or a test seed.

- An unprefixed path, or `raw:`, picks the highest policy probability. It is the default because the other policies hold back a strong network. On 2026-12-27, V4800 alone beat itself with `standard:` by 187-13 and with `planned:` by 111-89, on 100 map pairs each.
- `raw[sharpness=4]:` draws moves from the policy, with its logits times four. Use the `sharpness` of the training run for a network that has trained for less than a few hours, because its favorite move can loop until the turn limit.
- `planned:` adds the opening planner and tactical checks to `raw:`. Before 2026-12-29 its home defense [overrode the network too often](experiments/2026-12-29-strategy.md#which-hand-written-rules-cost-games). Compare `planned:` scores only within one version of the check.
- `planned[views=24]:<weights>` averages the policy over turned and shifted views of the map.
- `standard:` uses the planned opening, tactical checks and strategy. Earlier work used Human.exe to develop that strategy. Treat those matches as regressions even with fresh weights.
- `standard[growth=1.6,watch=14]:<weights>` plays the strategy in another `Style`.
- `rollout[games=64,depth=16]:<weights>` searches with these settings on `--device`. On `tt` it starts `shuai-train serve` and asks it for each move, and no other bot can share the card. `served:<address>` asks one that already runs.
- `cargo run --release -p shuai-train -- rollout <weights> <seed> <pairs> [settings] [opponent settings]` compares rollout searches on the card. `serve <weights> <address> [settings]` answers live games. `budget=180` keeps playing batches of games until the next one would pass 180 ms.
- `cargo run --release -p shuai-train -- trial <width | depth | games> <weights> <seed> <games> <positions>` judges fixed searches on the same positions, without matches. Use it to [reject a search idea](experiments/2026-12-27-search-budget.md#how-did-we-judge-a-move) before a match.

### Promote a checkpoint

`scripts/promote.py` plays a challenger against the current reference and older anchors, once with `raw:` and once with `planned:`. It recommends promotion when the challenger beats the reference both ways with a 95% interval above half, loses to no anchor and stays under the latency limit. The exit code is 0 for promotion and 2 for rejection.

```sh
uv run scripts/promote.py "$challenger" "$reference" --anchors "$older" \
    --pool "$dev_maps" --games 128 --seed 900 --out "$out/gate.parquet"
```

## Freeze a ladder map pool

Use recent public 1v1 ladder starts for formal duels. Keep the cache outside the repository. The training folder contains the original `index.json` with replay IDs and start times in milliseconds, and the corresponding `gior/<id>.gior` files.

```sh
bun scripts/fetch-replays.ts "$cache" 10200 "$training"
cargo run --release --example maps -- pool "$cache" "$training" > "$out/pool.json"
sha256sum "$out/pool.json"
```

The count limits the recent index, not the number of eligible games. The downloader scans up to 30 days and fetches only games after the last training start. Reuse the cache to resume or use a new directory to refresh. The public feed can overrepresent active players. The sample describes available ladder games in that window.

Pass every previous ladder run directory after `"$training"`, including failed runs and smoke tests. The builder excludes their sampled IDs and boards. It also excludes training IDs and all decodable training boards. Old or unsupported training games are excluded by ID and time. The pool contains only IDs, start times and unique starting boards. Keep the original cache for verification. Never select maps by player, result or game length.

Record the pool hash and candidate before drawing one random seed. Keep the first draw. The sampler ranks boards by SHA-256 of the four big-endian seed bytes followed by the UTF-8 board text. It takes the first 100 without replacement and plays both seats on each. If the pool is too small, collect more games before drawing. Keep large synthetic maps in a separate development suite.

## Test a frozen candidate

Use a trusted local checkout of [Human.exe](https://github.com/EklipZgit/generals-bot) with its dependencies built. Set `HUMAN_DIR` to its root and `HUMAN_PYTHON` to its Python executable. `scripts/human.py` accepts a clean checkout of the revisions it lists, some of them older, and only changes how they connect. The example is a two-game smoke test.

```sh
cargo shuai duel "$out/model.safetensors" program:scripts/human.py --seed 3100000000
```

For a formal run, append the frozen pool. Use a seed from the reserved range.

```sh
seed=$(bun -e 'console.log(require("node:crypto").randomInt(2 ** 31, 2 ** 32 - 99))')
cargo shuai duel "$out/model.safetensors" program:scripts/human.py \
    --seed "$seed" --pairs 100 --pool "$out/pool.json"
```

The duel prints the folder of the run and audits its results at the end. It refuses `served:` bots on a pool, because it cannot record their weights. To verify a run again, use `cargo shuai audit <folder>`. The example seed is public. Exclude it from formal reports.

A bot name runs `shuai join` in its own process, and `program:<path>` runs any other client. Both receive a loopback endpoint, room and temporary identity through `GENERALS_IO_ENDPOINT`, `GENERALS_IO_ROOM` and `GENERALS_IO_USER_ID`. Each joins the room and votes to start. Every game has its own server on a free port, so `--jobs 8` plays eight games side by side. The server assigns seats before arrival and serves no page. It waits 1,500 ms and ticks every 500 ms. Each game uses fresh processes. This tests real client latency on one machine. Processes share the host and filesystem.

Reserve seeds from 2^31 through 2^32 - 1 for external games. Choose the first seed, candidate, opponent revision and pair count before playing. Keep a fresh seed range per run. For a formal report use 100 complete ladder map pairs per opponent. The Human.exe target is at least 110 wins. Count wins over all 200 games, including draws in the denominator. Against a strong opponent, also report the non-loss rate (wins plus draws divided by valid games) to distinguish holding a draw from losing. Keep the win rate separate. The audit reports a percentile interval from 10,000 bootstrap samples of whole pairs. Report each opponent separately. Keep evaluation replays, moves and results out of training, reward design, search tuning and checkpoint selection. Changing seeds cannot undo tuning against an opponent.

Record the code revision, checkpoint hash, training seed and budget, policy, opponent revision, seed range and audit result. Label short runs as smoke tests. If the audit fails, preserve the failed run and investigate it before reporting a score. A failed game cannot be replaced by dropping its map or keeping only the other seat.

The runner stores the schedule, file hashes and results from the first bot's perspective in the database. It saves one replay file per game. Record dependencies behind wrappers separately. A game without a winner at turn 2,000 is a draw. A crash, disconnect or wall timeout invalidates the run. For ladder runs the audit checks the hash of `pool.json`, recomputes `sample.json` and checks each replay against its assigned board. Without a pool it labels the run as development only and regenerates maps from seeds. In both modes it checks both seats, requires executed moves from both players and replays each result. A replay omits idle turns after the final order, so only the server log establishes the draw deadline.

[Average Joe](https://github.com/strakam/AverageJoe) and [Zerov3](https://github.com/strakam/Zerov3) remain unverified until each has an authenticated checkpoint and a tested client. A retrained or distilled model gets its own name and belongs in development.
