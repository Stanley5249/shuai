"""Measures general prediction and its weight gradients on fixed CPU inputs."""

import argparse
import hashlib
import json
from pathlib import Path
from typing import TypedDict

import torch

from tt_shuai.reference import forward_reference
from tt_shuai.shape import INPUTS, TOKENS, load_safetensors, unflatten_weights


class Position(TypedDict):
    inputs: list[float]
    indices: list[int]
    target: int
    known: bool
    game: str
    tick: int
    seat: int


def measure(weights_path: Path, positions: list[Position]) -> dict[str, object]:
    shape, weights, _ = load_safetensors(weights_path)
    weights.requires_grad_()
    inputs = torch.tensor([p["inputs"] for p in positions]).view(-1, TOKENS, INPUTS)
    outputs = forward_reference(shape, weights, inputs).flatten(1)
    losses = []
    hits = 0
    spans = []
    for row, position in zip(outputs, positions, strict=True):
        logits = row[position["indices"]]
        target = position["target"]
        losses.append(-logits.log_softmax(0)[target])
        hits += int(logits.argmax().item() == target)
        spans.append((logits.max() - logits.min()).detach())
    loss = torch.stack(losses).mean()
    (gradient,) = torch.autograd.grad(loss, weights)
    if not torch.isfinite(gradient).all() or not torch.isfinite(loss):
        raise ValueError("Non-finite belief loss or gradient")
    matrices = unflatten_weights(shape, gradient)
    return {
        "views": len(positions),
        "top1_hits": hits,
        "nll": loss.item(),
        "mean_logit_span": torch.stack(spans).mean().item(),
        "gradient_l2": {
            name: matrix.norm().item() for name, matrix in matrices.items()
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("positions", type=Path)
    parser.add_argument("weights", type=Path, nargs="+")
    args = parser.parse_args()
    data = args.positions.read_bytes()
    rows: list[Position] = [json.loads(line) for line in data.splitlines()]
    keys = {(p["game"], p["seat"], p["tick"]) for p in rows}
    if len(keys) != len(rows) or not rows:
        parser.error("Empty or duplicate views")
    for weights in args.weights:
        report: dict[str, object] = {
            "positions": hashlib.sha256(data).hexdigest(),
            "weights": hashlib.sha256(weights.read_bytes()).hexdigest(),
        }
        for known in (False, True):
            subset = [p for p in rows if p["known"] == known]
            if subset:
                report["known" if known else "hidden"] = measure(weights, subset)
        print(json.dumps(report, allow_nan=False))


if __name__ == "__main__":
    main()
