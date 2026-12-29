# /// script
# requires-python = ">=3.12"
# dependencies = ["duckdb"]
# ///
"""Queries every run with the views of catalog.sql, as in `uv run scripts/sql.py "FROM runs"`."""

import argparse
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import duckdb

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("query", nargs="?", default="FROM scores")
parser.add_argument("--data", type=Path, help="the folder of `cargo shuai directory`")
arguments = parser.parse_args()
env = os.environ.copy()
if arguments.data:
    env["SHUAI_DATA"] = str(arguments.data.absolute())
cli = ["cargo", "shuai"]
data = Path(subprocess.check_output([*cli, "directory"], env=env, text=True).strip())
db = duckdb.connect()
with TemporaryDirectory() as folder:
    records = Path(folder) / "research.jsonl"
    with records.open("wb") as f:
        subprocess.run([*cli, "storage", "export"], env=env, stdout=f, check=True)
    db.execute("SET VARIABLE records = ?", [str(records)])
    empty = Path(folder) / "metrics.parquet"
    db.execute(
        "COPY (SELECT NULL::VARCHAR AS payload WHERE false) TO ? (FORMAT parquet)",
        [str(empty)],
    )
    db.execute(
        "SET VARIABLE metrics = ?",
        [[str(empty), *[str(p) for p in data.glob("runs/*/metrics/*.parquet")]]],
    )
    db.execute(Path(__file__).with_name("catalog.sql").read_text())
    db.sql(arguments.query).show(max_width=200, max_rows=100)
