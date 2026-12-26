# Does the same position get the same move?

A one-tile shift changed the preferred move more often than a three-tile shift for all three checkpoints. A token covers 3 by 3 tiles. Test the effect of crossing token boundaries before changing the encoder. Absolute position and padding also change in this test.

## How often did the move change?

The [sample query](2026-12-26-spatial-symmetry/sample.sql) selects 24 v24-base full games that last beyond tick 300 and fit within 21 by 21 tiles. The [CPU probe](2026-12-26-spatial-symmetry/symmetry.rs) reconstructs both players' observations at ticks 50, 150 and 300. Each of the 144 views uses the same history for every transform.

The probe maps legal moves back to the original coordinates, checks the action sets, includes pass and compares the highest policy probability before search. Each cell counts changed moves out of 144.

| Transform            | v26-base R60 | v26-base R120 | v26-small R60 |
| -------------------- | -----------: | ------------: | ------------: |
| Left-right mirror    |           36 |            34 |            39 |
| Clockwise 90 degrees |           27 |            31 |            33 |
| Right one tile       |           37 |            26 |            34 |
| Right three tiles    |           13 |             9 |            10 |
| Same input again     |            0 |             0 |             0 |

For v26-base R120 the top two moves differed by at least 0.10 probability in 71 views. Of these, six changed after a one-tile shift and none after three. The mean total variation distance across all policies was 0.165 and 0.055 respectively.

## Does averaging help?

For the 139 views where the observer had never located the enemy general, average the probabilities from the original, mirror, rotation and one-tile shift. Score the true tile only after prediction. Lower negative log likelihood is better.

| Snapshot | Original loss | Four-view loss | Top-1 hits before / after | Games with lower loss |
| --- | --: | --: | --: | --: |
| v26-base R60 | 6.241 | 4.785 | 4 / 5 | 22 / 24 |
| v26-base R120 | 4.116 | 3.875 | 7 / 10 | 15 / 24 |
| v26-small R60 | 4.388 | 4.149 | 9 / 10 | 18 / 24 |

Views within one game are correlated. This sample excludes short games and large boards. Before adopting four views, test fresh paired development maps and compare against spending the same time on extra search. Keep single-game latency under the [evaluation budget](../evaluation.md).

## Repeat the probe

After [setup](README.md#reproduce-the-december-26-measurements), run this in the same shell. It builds the probe against the measured v2 source and writes the sampled positions and predictions outside Git. The [summary query](2026-12-26-spatial-symmetry/summary.sql) reports each model before the next one reuses the output files.

```sh
(
set -e
export probe="$docs/2026-12-26-spatial-symmetry"
cd "$out"
cp "$probe/symmetry.rs" crates/shuai-train/examples/
cargo build --locked --release -p shuai-train --example symmetry
uv run --no-project --with duckdb python - <<'PY'
import json, os
from pathlib import Path
import duckdb

db = duckdb.connect()
db.execute("SET VARIABLE runs = ?", [os.environ["runs"] + "/v24-base/rec"])
db.execute(Path("crates/shuai-train/recording.sql").read_text())
rows = db.execute((Path(os.environ["probe"]) / "sample.sql").read_text()).fetchall()
assert len(rows) == 24
with open("games", "w", newline="\n") as output:
    for key, setup, moves in rows:
        print(json.dumps([key, json.loads(setup), moves]), file=output)
PY
for snapshot in v26-base/snaps/round-{060,120} v26-small/snaps/round-060; do
    echo "$snapshot"
    target/release/examples/symmetry "$runs/$snapshot.safetensors" games >predictions.csv 2>hidden.csv
    uv run --no-project --with duckdb python - <<'PY'
import os
from pathlib import Path
import duckdb

for statement in duckdb.extract_statements((Path(os.environ["probe"]) / "summary.sql").read_text()):
    print(*duckdb.execute(statement).fetchall(), sep="\n")
PY
done
)
```
