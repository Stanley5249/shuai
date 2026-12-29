# Identify a model

A model ID is the SHA-256 of one inference file. Two files with identical policy tensors can still differ in their headers or dynamics layers. Keep both IDs. A training run can produce many models, and one model can appear at many paths.

## Train and resume

```sh
tt-pilot run cargo run --release -p shuai-train -- start ppo 731 300
tt-pilot run cargo run --release -p shuai-train -- resume "$id"
```

Use the printed ID to resume an interrupted run. The trainer restores the seed, budget, settings and initial model, then checks the map, league and replay inputs. Each restart gets a new attempt number. Under tt-pilot each attempt records its flight path and shares its own Parquet files with that flight. Removing a flight leaves the training data intact.

In `training/<id>/`, `state.safetensors` holds the optimizer, random streams and games needed to resume. `model.safetensors` is the latest inference export. Snapshots and final weights share storage with the archive on the same filesystem. PPO replaces intermediate exports and keeps snapshots every 50 rounds. An arena or duel freezes its inputs before play. Starting from inference weights creates a new run.

## Look up weights

```sh
cargo shuai model list
cargo shuai model show strategy/v4800
cargo shuai model path strategy/v4800
cargo shuai model import "$file"
cargo shuai model pin "$name" "$sha"
uv run scripts/sql.py "FROM checkpoints LIMIT 10"
```

Use a pinned name or a unique digest prefix of at least 12 characters. A name stays with its first digest. Training names include the run or export session, round and digest prefix. The database keeps historical paths and evidence. An inferred source can identify a likely training run without proving the launch hash. Averages record their input digests in order.

Use [the data backup procedure](architecture.md#data) for both the archive and its metadata.

## Compare bots

Freeze a historical baseline and the previous winner before testing a challenger. Use the same software, device, map pool and seat pairs. Report raw and planned results separately. Keep a recovery test on the same losing positions separate from full games.

```sh
uv run scripts/promote.py strategy/long/avg4350-5300 strategy/avg-control-late \
    --anchors strategy/v4800 --pool "$dev_maps" --seed 900 --games 256 \
    --out "$out/gate.parquet"
uv run scripts/sql.py "SELECT run_id, wins, losses, draws, inputs FROM evaluations ORDER BY latest DESC LIMIT 4"
```

The gate accepts a file, digest or pinned name. It freezes files before the first game and checks the arena's recorded hashes. Each row identifies the run, weights, policy, binary, device, map pool and seed. The gate makes a recommendation. It never replaces a baseline.

Use the same names directly in `cargo shuai arena raw:strategy/v4800 "raw:$other" --pool "$dev_maps" --games 256`.

These are development results. Follow the [evaluation protocol](evaluation.md) for a formal duel. A new name or an average cannot make a model trained on human demonstrations eligible.
