"""Network dimensions, matrix ordering, and safetensors serialization matching `shuai-net`."""

from collections.abc import Mapping
import dataclasses
import math
from pathlib import Path

from safetensors import safe_open
from safetensors.torch import save_file
import torch

TOKENS = 64
INPUTS = 512
OUTPUTS = 96
# What only learning and imagination read from a token: the opponent's moves, the board and the economy.
FORESIGHT = 128
EPSILON = 1e-6
TILE = 32
SEARCH_WEIGHTS = 24


@dataclasses.dataclass(frozen=True)
class Shape:
    """Dimensions of the Shuai transformer, matching `shuai_net::Shape`."""

    width: int
    layers: int
    heads: int
    hidden: int
    # Layers that turn a latent position and both moves into the next latent position.
    dynamics: int = 0

    def matrices(self) -> list[tuple[str, int, int]]:
        """Names, rows, and columns in the exact order of `shuai_net::Shape::matrices`."""
        width, hidden = self.width, self.hidden
        layers = [
            (f"{layer}.{name}", rows, columns)
            for layer in range(self.layers + self.dynamics)
            for name, rows, columns in (
                ("attend", width, 3 * width),
                ("join", width, width),
                ("widen", width, hidden),
                ("narrow", hidden, width),
            )
        ]
        base = [
            ("embed", INPUTS, width),
            ("place", TOKENS, width),
            *layers[: 4 * self.layers],
            ("answer", width, OUTPUTS),
        ]
        if not self.dynamics:
            return base
        return [
            *base,
            ("act", INPUTS, width),
            *layers[4 * self.layers :],
            ("foresee", width, FORESIGHT),
        ]

    def size(self) -> int:
        """Total scalar parameter count."""
        return sum(rows * columns for _, rows, columns in self.matrices())

    def spans(self) -> dict[str, tuple[int, int]]:
        """Flat `[start, end)` offset of each named matrix."""
        spans: dict[str, tuple[int, int]] = {}
        end = 0
        for name, rows, columns in self.matrices():
            spans[name] = (end, end + rows * columns)
            end += rows * columns
        return spans

    def tiles(self) -> int:
        """Total 32x32 tiles across all parameter matrices."""
        total = 0
        for _, rows, columns in self.matrices():
            assert rows % TILE == 0
            assert columns % TILE == 0
            total += (rows // TILE) * (columns // TILE)
        return total


DEFAULT_SHAPE = Shape(width=256, layers=6, heads=8, hidden=768)


def random_weights(shape: Shape, seed: int = 0) -> torch.Tensor:
    """Deterministic uniform initialization matching `shuai_net::Network::random` scale."""
    gen = torch.Generator().manual_seed(seed)
    parts: list[torch.Tensor] = []
    for name, rows, columns in shape.matrices():
        last = name.rsplit(".", maxsplit=1)[-1]
        if last in ("place", "answer", "foresee"):
            gain = 0.1
        elif last in ("join", "narrow"):
            gain = 1.0 / math.sqrt(2.0 * shape.layers)
        else:
            gain = 1.0
        scale = gain * math.sqrt(3.0 / rows)
        parts.append((torch.rand(rows * columns, generator=gen) * 2.0 - 1.0) * scale)
    return torch.cat(parts)


def unflatten_weights(shape: Shape, flat: torch.Tensor) -> dict[str, torch.Tensor]:
    """Splits a flat FP32 parameter vector into `{name: [rows, cols]}` views."""
    assert flat.numel() == shape.size()
    out: dict[str, torch.Tensor] = {}
    start = 0
    for name, rows, columns in shape.matrices():
        count = rows * columns
        out[name] = flat[start : start + count].view(rows, columns)
        start += count
    return out


def flatten_weights(shape: Shape, matrices: Mapping[str, torch.Tensor]) -> torch.Tensor:
    """Packs `{name: [rows, cols]}` into a contiguous flat FP32 vector."""
    return torch.cat(
        [
            matrices[name].reshape(-1).float().contiguous()
            for name, _, _ in shape.matrices()
        ]
    )


def load_safetensors(
    path: str | Path,
) -> tuple[Shape, torch.Tensor, torch.Tensor | None]:
    """Loads a `shuai-net` safetensors file, returning `(shape, flat_weights, search_weights)`."""
    with safe_open(str(path), framework="pt", device="cpu") as handle:
        meta = handle.metadata() or {}
        shape = Shape(
            width=int(meta["width"]),
            layers=int(meta["layers"]),
            heads=int(meta["heads"]),
            hidden=int(meta["hidden"]),
            dynamics=int(meta.get("dynamics", 0)),
        )
        parts: list[torch.Tensor] = []
        for name, rows, columns in shape.matrices():
            tensor = handle.get_tensor(name)
            if tensor.dtype != torch.float32 or tuple(tensor.shape) != (rows, columns):
                raise ValueError(
                    f"tensor {name} has unexpected shape/dtype: {tensor.shape} {tensor.dtype}"
                )
            parts.append(tensor.reshape(-1).contiguous())
        search_weights: torch.Tensor | None = None
        if "search.weights" in set(handle.keys()):
            sw = handle.get_tensor("search.weights")
            if sw.dtype != torch.float32 or tuple(sw.shape) != (SEARCH_WEIGHTS,):
                raise ValueError(
                    f"search.weights has unexpected shape/dtype: {sw.shape} {sw.dtype}"
                )
            search_weights = sw.clone()
    return shape, torch.cat(parts), search_weights


def save_safetensors(
    path: str | Path,
    shape: Shape,
    flat_weights: torch.Tensor,
    search_weights: torch.Tensor | None = None,
) -> None:
    """Atomically writes a `shuai-net`-compatible safetensors file."""
    target = Path(path)
    partial = target.with_suffix(target.suffix + ".partial")
    matrices = {
        name: tensor.float().contiguous()
        for name, tensor in unflatten_weights(shape, flat_weights).items()
    }
    if search_weights is not None:
        matrices["search.weights"] = search_weights.float().contiguous()
    metadata = {
        "format": "v2",
        "inputs": str(INPUTS),
        "width": str(shape.width),
        "layers": str(shape.layers),
        "heads": str(shape.heads),
        "hidden": str(shape.hidden),
        "dynamics": str(shape.dynamics),
    }
    save_file(matrices, str(partial), metadata=metadata)
    partial.replace(target)
