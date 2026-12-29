# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy"]
# ///
"""Averages the weights of networks, such as the last snapshots of one training run.

    uv run scripts/average.py "$out/average.safetensors" "$out"/snaps/round-02[5-9]*.safetensors

Only average networks that share their first weights. Others solve the game in different ways, and
their mean solves it in none.
"""

import argparse
import json
from pathlib import Path
import struct
from typing import Any

import numpy as np


def read(path: Path) -> tuple[dict[str, Any], bytes]:
    file = path.read_bytes()
    (length,) = struct.unpack("<Q", file[:8])
    head = json.loads(file[8 : 8 + length])
    # Files from before these fields hold the old input format and no spatial layers.
    head["__metadata__"] = {"obs": "v2", "spatial": "0"} | head.get("__metadata__", {})
    return head, file[8 + length :]


def average(paths: list[Path]) -> bytes:
    head, first = read(paths[0])
    names = [name for name in head if name != "__metadata__"]
    sums = dict.fromkeys(names, 0.0)
    for path in paths:
        other, data = read(path)
        if (
            other.get("__metadata__") != head.get("__metadata__")
            or other.keys() != head.keys()
        ):
            raise SystemExit(
                f"{path} has another shape or input format than {paths[0]}"
            )
        for name in names:
            tensor = other[name]
            if tensor["dtype"] != "F32" or tensor["shape"] != head[name]["shape"]:
                raise SystemExit(f"{path} has another shape in {name}")
            start, end = tensor["data_offsets"]
            sums[name] += np.frombuffer(data[start:end], "<f4").astype(np.float64)
    mean = bytearray(first)
    for name in names:
        start, end = head[name]["data_offsets"]
        mean[start:end] = (sums[name] / len(paths)).astype("<f4").tobytes()
    text = json.dumps(head).encode()
    text += b" " * (-len(text) % 8)
    return struct.pack("<Q", len(text)) + text + mean


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("output", type=Path)
    parser.add_argument("weights", type=Path, nargs="+")
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit(f"{args.output} exists")
    args.output.write_bytes(average(args.weights))
    print(f"averaged {len(args.weights)} networks into {args.output}")


if __name__ == "__main__":
    main()
