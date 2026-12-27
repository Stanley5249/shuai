# /// script
# requires-python = ">=3.12"
# dependencies = ["duckdb"]
# ///
"""Queries every run with the views of catalog.sql, as in `uv run scripts/sql.py "FROM runs"`."""

import argparse
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import duckdb

FILES = {
    "runs": "**/run.json",
    "finishes": "runs/*/finish.json",
    "games": "**/games.jsonl",
    "metrics": "runs/*/metrics.jsonl",
}

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("query", nargs="?", default="FROM scores")
parser.add_argument("--data", type=Path, help="the folder of `cargo shuai directory`")
arguments = parser.parse_args()
data = arguments.data
if data is None:
    command = ["cargo", "shuai", "directory"]
    data = Path(subprocess.check_output(command, text=True).strip())

db = duckdb.connect()
with TemporaryDirectory() as folder:
    # DuckDB fails when no file matches, as on a computer without runs. An empty file has no rows.
    for name, pattern in FILES.items():
        empty = Path(folder) / name
        empty.touch()
        files = [file.as_posix() for file in [empty, *data.glob(pattern)]]
        db.execute(f"SET VARIABLE {name} = ?", [files])
    db.execute(Path(__file__).with_name("catalog.sql").read_text())
    db.sql(arguments.query).show(max_width=200, max_rows=100)
