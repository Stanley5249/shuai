# /// script
# requires-python = ">=3.12"
# dependencies = ["duckdb"]
# ///
"""Queries every run with the views of catalog.sql, as in `just sql "FROM runs"`."""

import subprocess
import sys
from pathlib import Path

import duckdb

shuai = ["cargo", "run", "--quiet", "--release", "--bin", "shuai", "--", "directory"]
data = subprocess.run(shuai, check=True, capture_output=True, text=True).stdout.strip()
db = duckdb.connect()
db.execute("SET VARIABLE data = ?", [Path(data).as_posix()])
db.execute(Path(__file__).with_name("catalog.sql").read_text())
db.sql(sys.argv[1]).show(max_width=200, max_rows=100)
