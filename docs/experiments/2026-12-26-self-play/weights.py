# /// script
# dependencies = ["numpy", "safetensors"]
# ///
"""Compares the same group of parameters across two v2 snapshots."""

import sys
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file


def groups(path):
    parts = {}
    for name, tensor in sorted(load_file(path).items()):
        parts.setdefault(name.split(".")[0], []).append(tensor.ravel())
    return {key: np.concatenate(values).astype(float) for key, values in parts.items()}


snapshots = Path(sys.argv[1])
for end in (40, 80, 120):
    before = groups(snapshots / f"round-{end - 10:03}.safetensors")
    after = groups(snapshots / f"round-{end:03}.safetensors")
    assert before.keys() == after.keys()
    for name, weights in before.items():
        change = np.linalg.norm(after[name] - weights) / np.linalg.norm(weights)
        print(f"{end - 10}-{end} {name} {change:.2%}")
