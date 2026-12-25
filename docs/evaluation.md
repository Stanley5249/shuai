# Evaluate Shuai

Run [the rules checks](game.md#evidence) before measuring strength. A game recorded on a public server can test the simulator. Keep those games out of training and checkpoint selection.

## Train

For independent evaluation, use `self-play` from random weights. `imitate` learns from recordings and `practice` continues a checkpoint. Keep those experiments separate. `self-play` and `practice` use PPO and retain the quarter of positions with the largest absolute advantage. Imitation skips late passes because players who give up often stop moving.

```text
Rust simulator -> player views -> shared memory -> TT forward
Rust loss gradient -> shared memory -> TT backward
TT gradients -> host reduction -> Rust AdamW -> TT weights
```

Rust starts a Python worker and shares a memory-mapped file with it. The worker replays TTNN traces. Shared memory avoids copying batches between processes. Transfers between host and card still cross the device boundary. Compare gradients with PyTorch using [check.py](../crates/shuai-train/device/check.py).

Use a Python environment with TTNN on the two-chip device. Set `SHUAI_PYTHON` to its Python executable. Use a new directory outside the checkout. Run the examples in the same shell.

```sh
out=$(mktemp -d)
just train self-play 731 "$out/model.safetensors" 12
```

The seed initializes the network, maps, player orientations and sampling. One round advances 512 self-play games by 128 turns, replacing finished games. At turn 1,500 an unfinished game bootstraps from the value estimate. Twelve rounds exercise that boundary. They may supply no decisive results. The round budget fixes the rollout count. Device arithmetic and early stopping can still change gradient updates.

Training uses seeds above the 32-bit range. It calls the simulator directly so that both players can share a batch. The policy sees a player's view and memory. The trainer can use hidden state for auxiliary labels. Keep opponent replays out of training.

## Select on development games

Choose the baseline and the change you want to test before running games. Compare the same map pairs. A search experiment keeps the weights fixed and changes only the move selector. A training experiment changes only the checkpoint.

```sh
p="$out/model.safetensors"
REPLAYS="$out/dev" just arena "search:$p" "raw:$p" 20
```

The arena starts at seed 0 and swaps seats after each game. Use an even count. It measures decisions without network deadlines. Repeat against frozen earlier checkpoints. Record wins, losses and draws separately. Use land and army counts to diagnose play. A lead on either measure does not count as a win.

For a change to the standard fighter, freeze the previous fighter and aim for 55% wins in 1,000 games with swapped seats. Stop after five ideas without improvement. This target measures development progress only.

If all games hit the turn limit, report the lack of decisive results. Check whether training ever sees a terminal reward before scaling up. If a change helps only against one opponent, keep the baseline and test the hypothesis on other development opponents. A policy can adapt to moves observed in the current game. Stop if the change depends on the opponent name, a known replay or a test seed.

- `raw:` picks the highest policy probability.
- `search:` considers first moves in policy order. For each, search up to three steps with the same stack. Rank by probability times one plus tiles gained. Stop when even three gains cannot beat the best move. Assume a stationary opponent, no production and empty unknown ground. Replan each turn. This tests expansion only.
- An unprefixed path uses the existing opening, tactical checks and strategy. Earlier work used Human.exe to develop that strategy. Treat those matches as regressions even with fresh weights.

## Test a frozen candidate

Use a trusted local checkout of [Human.exe](https://github.com/EklipZgit/generals-bot) with its dependencies built. Set `HUMAN_DIR` to its root and `HUMAN_PYTHON` to its Python executable. The adapter checks for a clean tracked tree and uses the local endpoint built into revision `8e41f136b5ee1b089c89bc3d1cf3f69458009b32`. Stop the lab first. The example is a two-game smoke test.

```sh
cargo build --release --bin shuai
export SHUAI_NETWORK="$out/model.safetensors"
export SHUAI_POLICY=search
just duel target/release/shuai scripts/human "$out/smoke" 3100000000 1
```

`just duel` runs `just audit` automatically. To verify a saved run again, use `just audit "$out/smoke"`. The example seed is public. Exclude it from formal reports.

Both executables receive a loopback endpoint, room and temporary identity through `GENERALS_IO_ENDPOINT`, `GENERALS_IO_ROOM` and `GENERALS_IO_USER_ID`. Each joins the room and votes to start. The default port is 8080 for Human.exe. Other clients can use `DUEL_PORT=0` for a free port. The server assigns seats before arrival, disables built-in players and hides lab routes. It waits 1,500 ms and ticks every 500 ms. Each game uses fresh processes. This tests real client latency on one machine. Processes share the host and filesystem.

Reserve seeds from 2^31 through 2^32 - 1 for external games. Choose the first seed, candidate, opponent revision and pair count before playing. Keep a fresh seed range per run. For a formal report use 100 complete map pairs per opponent. Count wins over all 200 games, including draws in the denominator. Resample whole pairs for uncertainty. Report each opponent separately. Keep evaluation replays, moves and results out of training, reward design, search tuning and checkpoint selection. Changing seeds cannot undo tuning against an opponent.

Record the code revision, checkpoint hash, training seed and budget, policy, opponent revision, seed range and audit result. Label short runs as smoke tests. If the audit fails, preserve the failed run and investigate it before reporting a score. A failed game cannot be replaced by dropping its map or keeping only the other seat.

The runner records the schedule and file hashes in `run.json`, results from the first executable's perspective in `games.jsonl` and one replay per game. Record dependencies behind wrappers separately. A game without a winner at turn 2,000 is a draw. A crash, disconnect or wall timeout invalidates the run. The audit checks both seats, regenerates maps, requires executed moves from both players and replays each result. A replay omits idle turns after the final order, so only the server log establishes the draw deadline.

[Average Joe](https://github.com/strakam/AverageJoe) and [Zerov3](https://github.com/strakam/Zerov3) remain unverified until each has an authenticated checkpoint and a tested client. A retrained or distilled model gets its own name and belongs in development.
