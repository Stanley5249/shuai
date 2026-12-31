# Identify a model

A model ID is the SHA-256 of one inference file. Two files with identical policy tensors can still differ in their headers or dynamics layers. Keep both IDs. A training run can produce many models, and one model can appear at many paths.

## Train and resume

```sh
cargo build --release -p shuai-train
tt-pilot run target/release/shuai-train start 731 300
tt-pilot run target/release/shuai-train resume "$id"
```

Use the printed ID to resume an interrupted run. The trainer restores the seed, budget, settings and initial model, then checks the map, league and replay inputs. Each restart gets a new attempt number. Under tt-pilot each attempt records its flight path and shares its own Parquet files with that flight. Removing a flight leaves the training data intact.

In `training/<id>/`, `state.safetensors` holds the optimizer, random streams and games needed to resume. `model.safetensors` is the latest inference export. Snapshots and final weights share storage with the archive on the same filesystem. PPO replaces intermediate exports and keeps snapshots every 50 rounds. An arena or duel freezes its inputs before play. Starting from inference weights creates a new run.

## Look up weights

```sh
cargo shuai model list
cargo shuai model show L20000
cargo shuai model path L20000
cargo shuai model import "$file"
cargo shuai model pin "$name" "$sha"
uv run scripts/sql.py "FROM snapshots LIMIT 10"
```

Use a pinned name or a unique digest prefix of at least 12 characters. A name stays with its first digest. Training names include the run or export session, round and digest prefix. The database keeps historical paths and evidence. An inferred source can identify a likely training run without proving the launch hash. Averages record their input digests in order.

### Name a model

Name a model after its run and round. `V4800` is round 4,800 of run V, and `V2000` is round 2,000 of the same run. Give each new run the next free letter. Pin only a model that others will play against or continue from.

| Name | What it is |
| --- | --- |
| `N53000` | The mean of rounds 27,200 to 32,000 of a run that [continued from `N21000`](experiments/2026-12-30-recoverable-starts.md#is-one-long-run-better-than-another-cycle). The strongest network, in development games |
| `N21000` | The mean of rounds 7,650 to 9,000 of a run that [continued from `N12000`](experiments/2026-12-30-recoverable-starts.md#is-one-long-run-better-than-another-cycle) |
| `N12000` | The mean of rounds 10,200 to 12,000 of run N, which continued from `M6000` |
| `M6000` | The mean of rounds 2,550 to 3,000 of four runs from `M3000`, made [the same way](experiments/2026-12-30-recoverable-starts.md#does-the-same-cycle-work-a-second-time). The previous strongest network |
| `M3000` | The mean of rounds 2,550 to 3,000 of four runs from L20000, [two of them with restarts from midgames](experiments/2026-12-30-recoverable-starts.md#can-one-network-keep-both-gains). It is a mean across runs, so it has no run letter |
| `L20000` | The mean of rounds 19,050 to 20,000 of run L, which [continued from V4800](experiments/2026-12-29-strategy.md#did-a-longer-run-help) |
| `V4800` | The strongest network before L20000 |
| `V2000`, `r1400` | Older opponents |

Put the policy before the name, as in `rollout:L20000`.

Use [the data backup procedure](architecture.md#data) for both the archive and its metadata.

## Compare bots

Freeze a historical baseline and the previous winner before testing a challenger. Use the same software, device, map pool and seat pairs. Report raw and planned results separately. Keep a recovery test on the same losing positions separate from full games.

```sh
data=$(cargo shuai directory)
scratch=$(mktemp -d)
uv run scripts/promote.py L20000 V4800 \
    --anchors V2000 --pool "$data/pools/dev_maps.json" --seed 900 --games 256 \
    --out "$scratch/gate.parquet"
uv run scripts/sql.py "SELECT run_id, wins, losses, draws, inputs FROM evaluations ORDER BY latest DESC LIMIT 4"
```

The gate accepts a file, digest or pinned name. It freezes files before the first game and checks the arena's recorded hashes. Each row identifies the run, weights, policy, binary, device, map pool and seed. The gate makes a recommendation. It never replaces a baseline.

Use the same names directly in `cargo shuai arena raw:L20000 raw:V4800 --pool "$data/pools/dev_maps.json" --games 256`.

These are development results. Follow the [evaluation protocol](evaluation.md) for a formal duel. A new name or an average cannot make a model trained on human demonstrations eligible.
