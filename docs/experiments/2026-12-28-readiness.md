# Can the model tell who wins a tied attack?

No, for the two seat pairs tested at revision `a7e6b50`. Fix this before scaling training. The simulator and the network receive different information.

## Seat check

Use [JowFbdvuM](https://generals.io/replays/JowFbdvuM?p=Stanley+5249) as a diagnostic only. Take its board at tick 137. Put five troops of opposing owners on tiles 21 and 1. Send both full stacks into empty tile 0. Repeat with all owners, generals and the viewing seat exchanged. Keep the geometry and the viewer's side fixed. Use fresh observers, normal fog and the same frame.

| Tick before orders | Viewer in seat 0 owns tile 0 afterward | Viewer in seat 1 owns tile 0 afterward |
| --- | --- | --- |
| 136 | Yes | No |
| 137 | No | Yes |

Within each row, every encoded float and every legal action index matched. No deterministic policy using only that input can distinguish these outcomes. This does not establish the behavior of search, which may carry seat information separately. Check actual and sampled worlds before training.

## Which replay records agree?

The historical training index has 8,430 files. Full decoding succeeded for 5,913 speed-1 duels with distinct serialized starts. Of those, 5,814 reproduced the complete recorded move sequence. Stop at the first different tick. Keep the other 99 out of state sampling. For example, in `3mfaJdMwx` and `F6OL4Bcz_` the same general sends full orders to the same tile at ticks 3, 4 and 5. At tick 5 the simulator has one troop left at the source and skips the recorded move. Check live updates before deciding how to interpret it.

Count a contest before comparing that tick's moves, including the first differing tick. Require exactly two full moves from equally large sources on opposing teams into the same unowned zero-army tile. All 128 even contests recorded the lower seat first. All 133 odd contests recorded the higher seat first. The four decoded multiplayer fixtures yielded no such contest. Move order alone cannot verify the resulting owner or distinguish reversal from cyclic priority with two seats.

## Did the priority rules change?

The [official history](https://generals.io/versions) introduced chase and friendly reinforcement priority on April 1, 2025, reported further priority fixes on April 12 and introduced general swaps on February 27, 2026. All 99 first differences were in games dated April 4 through 11, 2025 UTC. Timing alone cannot explain their cause.

Of 5,718 files dated February 27, 2026 or later, 5,608 decoded as speed-1 duels. All 5,608 reproduced the recorded moves. The earliest decoded start was March 8. Both generals could reach each other without crossing a city on every start, and the minimum Manhattan separation was 15.

| Two recorded moves in one tick | Ticks | Unexpected order |
| --- | --: | --: |
| Enter the other mover's source before it leaves, excluding reciprocal moves | 8,080 | 0 |
| Reinforce own ordinary land before an enemy enters it | 10,694 | 0 |
| Reinforce own city before an enemy enters it | 1,005 | 0 |
| Reinforce own general before an enemy enters it | 1,202 | 0 |

These counts cover executed moves only. A successful chase can cancel the second move. Check submitted commands and player updates separately for that case. Reinforcing first does not guarantee survival.

The separate 18,803-row `human_70.parquet` matches [strakammm's file](https://huggingface.co/datasets/strakammm/generals_io_replays) by SHA-256 (`fcc448e3ae020d1019585465113d98b1f49b9ff3d58fd663ec4fbfa12f3540ca`). Its author identifies the old alternating priority system. None of its IDs occur in the 8,430-file index. Keep it separate from current tactical labels.

## Can both players avoid a swap?

On the unmodified board at tick 137, enumerate all 11 by 31 simultaneous orders, including pass. Score an immediate win as +1, continuation as 0 and loss as -1. Alpine Army's full and half captures each win against 30 replies and continue against one. Stanley's full capture wins against nine and continues against two. Every other order can lose immediately. The two capture pairs are pure saddle points for this one-tick payoff. The reply counts are not probabilities. The swap can follow rational play without either player preferring it to a win. The [defense puzzle](2026-12-28-general-swap.md) assumes a fixed enemy raid and answers a different question.

## Reproduce

The local archive `2026-12-28-readiness` under the Shuai experiments directory holds the Rust probes and the first differences. The training index SHA-256 is `7c80c9954156ab1c8e5a4789ec03b737f4509ccfdec4a6604115c17dd3b083bb`. Run from the repository root with the original replay outside Git.

```sh
data="$HOME/.local/share/shuai"
manifest="$data/experiments/2026-12-28-readiness/Cargo.toml"
cargo run --manifest-path "$manifest" --bin seat -- "$replay"
cargo run --release --manifest-path "$manifest" --bin ties -- "$data/training/gior" crates/shuai-sim/tests/fixtures
cargo run --manifest-path "$manifest" --bin first -- "$data/training/gior/3mfaJdMwx.gior"
cd "$data/experiments/2026-12-28-rules"
events=$(mktemp)
cargo run --release -- "$data/training/gior" > "$events"
uv run build.py "$events"
rm "$events"
```
