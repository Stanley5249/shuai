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
import hashlib
import json
from pathlib import Path
import struct
import subprocess
from typing import Any

import numpy as np


def read(path: Path) -> tuple[dict[str, Any], bytes, str]:
    file = path.read_bytes()
    (length,) = struct.unpack("<Q", file[:8])
    head = json.loads(file[8 : 8 + length])
    # Files from before these fields hold the old input format and no spatial layers.
    head["__metadata__"] = {"obs": "v2", "spatial": "0"} | head.get("__metadata__", {})
    return head, file[8 + length :], hashlib.sha256(file).hexdigest()


def average(paths: list[Path]) -> tuple[bytes, list[str]]:
    head, first, initial = read(paths[0])
    parents = []
    names = [name for name in head if name != "__metadata__"]
    sums = dict.fromkeys(names, 0.0)
    for index, path in enumerate(paths):
        other, data, sha = read(path) if index else (head, first, initial)
        parents.append(sha)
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
    return struct.pack("<Q", len(text)) + text + mean, parents


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("output", type=Path)
    parser.add_argument("weights", type=Path, nargs="+")
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit(f"{args.output} exists")
    paths = [
        Path(
            subprocess.check_output(
                [
                    "cargo",
                    "shuai",
                    "model",
                    "import" if path.is_file() else "path",
                    path,
                ],
                text=True,
            ).strip()
        )
        for path in args.weights
    ]
    data, parents = average(paths)
    sha = hashlib.sha256(data).hexdigest()
    info = {
        "kind": "average",
        "sha256": sha,
        "parents": parents,
        "inputs": [str(p.absolute()) if p.is_file() else str(p) for p in args.weights],
    }
    with args.output.open("xb") as file:
        file.write(data)
    subprocess.run(
        ["cargo", "shuai", "model", "import", args.output, "--origin"],
        input=json.dumps(info),
        text=True,
        check=True,
    )
    print(sha)
    print(f"averaged {len(args.weights)} networks into {args.output}")


if __name__ == "__main__":
    main()
