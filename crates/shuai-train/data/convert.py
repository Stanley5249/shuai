# /// script
# requires-python = ">=3.12"
# dependencies = ["pyarrow"]
# ///
"""Writes the games of the `strakammm/generals_io_replays` dataset as one replay per line.

Usage: uv run convert.py <input.parquet> <output.jsonl>

The dataset lists the moves that the server executed. The current rules, version 15, repeat
almost all of these games, and `shuai-train` leaves out the others.
"""

import json
import sys

import pyarrow.parquet

EMPTY = []


def main():
    source, target = sys.argv[1:]
    with open(target, "w", newline="\n") as file:
        for game in pyarrow.parquet.read_table(source).to_pylist():
            players = len(game["generals"])
            fields = [
                15,
                game["id"],
                game["mapWidth"],
                game["mapHeight"],
                game["usernames"],
                game["stars"],
                game["cities"],
                game["cityArmies"],
                game["generals"],
                game["mountains"],
                game["moves"],
                EMPTY,
                None,
                None,
                EMPTY,
                EMPTY,
                EMPTY,
                EMPTY,
                list(range(players)),
                EMPTY,
                [1],
                *([EMPTY] * 15),
            ]
            file.write(json.dumps(fields, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
