# /// script
# requires-python = ">=3.12"
# dependencies = ["duckdb"]
# ///
"""Queries every run with the views of catalog.sql, as in `just sql "FROM runs"`."""

import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb

shuai = ["cargo", "run", "--quiet", "--release", "--bin", "shuai", "--", "directory"]
data = Path(
    subprocess.run(shuai, check=True, capture_output=True, text=True).stdout.strip()
)
db = duckdb.connect()
with TemporaryDirectory() as folder:
    # DuckDB fails when no file matches, as on a computer without runs. An empty file has no rows.
    for name, pattern in {
        "runs": "**/run.json",
        "games": "**/games.jsonl",
        "metrics": "runs/*/metrics.jsonl",
    }.items():
        empty = Path(folder) / name
        empty.touch()
        files = [empty, *data.glob(pattern)]
        db.execute(f"SET VARIABLE {name} = ?", [[file.as_posix() for file in files]])
    db.execute(Path(__file__).with_name("catalog.sql").read_text())
    db.sql(sys.argv[1]).show(max_width=200, max_rows=100)
