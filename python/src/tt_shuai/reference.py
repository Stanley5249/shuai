"""Pure PyTorch FP32 CPU reference matching `shuai-net` forward and `shuai-train` AdamW+EMA."""

from collections.abc import Sequence
import dataclasses
import math
import os
from pathlib import Path

from safetensors import safe_open
from safetensors.torch import save_file
import torch

from tt_shuai.shape import EPSILON, Shape, unflatten_weights

MOMENTUM = 0.9
VARIANCE_MOMENTUM = 0.999
OPTIMIZER_EPSILON = 1e-6
WEIGHT_DECAY = 0.01


def rms_norm_ref(x: torch.Tensor, epsilon: float = EPSILON) -> torch.Tensor:
    """FP32 RMS normalization without affine weights, matching `shuai-net`."""
    return x * (x.square().mean(dim=-1, keepdim=True) + epsilon).rsqrt()


def interpolate_place(
    place: torch.Tensor,
    token_rows: int,
    token_cols: int,
) -> torch.Tensor:
    """Bilinearly interpolates `[64, width]` (`8x8`) positional embeddings to `[R*C, width]`."""
    if token_rows == 8 and token_cols == 8:
        return place
    width = place.shape[-1]
    grid = place.view(1, 8, 8, width).permute(0, 3, 1, 2)
    interp = torch.nn.functional.interpolate(
        grid, size=(token_rows, token_cols), mode="bilinear", align_corners=True
    )
    return interp.permute(0, 2, 3, 1).reshape(token_rows * token_cols, width)


def shift5_2d_ref(
    active: torch.Tensor,
    token_rows: int = 8,
    token_cols: int = 8,
) -> torch.Tensor:
    """2D 5-point orthogonal spatial-shift mixing `[self, self, N, S, W, E]` over 6 equal channel groups."""
    boards, tokens, hidden = active.shape
    assert tokens == token_rows * token_cols
    assert hidden % 6 == 0
    g = hidden // 6
    grid = active.view(boards, token_rows, token_cols, hidden)
    out = torch.zeros_like(grid)
    out[..., : 2 * g] = grid[..., : 2 * g]
    if token_rows > 1:
        out[:, 1:, :, 2 * g : 3 * g] = grid[:, :-1, :, 2 * g : 3 * g]
        out[:, :-1, :, 3 * g : 4 * g] = grid[:, 1:, :, 3 * g : 4 * g]
    if token_cols > 1:
        out[:, :, 1:, 4 * g : 5 * g] = grid[:, :, :-1, 4 * g : 5 * g]
        out[:, :, :-1, 5 * g : 6 * g] = grid[:, :, 1:, 5 * g : 6 * g]
    return out.view(boards, tokens, hidden)


def forward_reference(
    shape: Shape,
    weights: torch.Tensor,
    inputs: torch.Tensor,
    *,
    token_grid: tuple[int, int] = (8, 8),
) -> torch.Tensor:
    """FP32 forward pass for `[boards, tokens, INPUTS]` matching `shuai_net::Network::forward_grid`."""
    matrices = unflatten_weights(shape, weights.float())
    x = inputs.float() @ matrices["embed"]
    if not shape.spatial:
        place = interpolate_place(matrices["place"], token_grid[0], token_grid[1])
        x = x + place
    head_dim = shape.width // shape.heads
    scale = 1.0 / math.sqrt(head_dim)
    for layer in range(shape.layers):
        norm1 = rms_norm_ref(x)
        qkv = norm1 @ matrices[f"{layer}.attend"]
        q, k, v = (
            part.view(*part.shape[:2], shape.heads, head_dim).transpose(1, 2)
            for part in qkv.chunk(3, dim=-1)
        )
        shares = (q @ k.mT * scale).softmax(dim=-1)
        attended = (shares @ v).transpose(1, 2).flatten(2)
        x = x + attended @ matrices[f"{layer}.join"]
        norm2 = rms_norm_ref(x)
        active = torch.relu(norm2 @ matrices[f"{layer}.widen"])
        if shape.spatial:
            active = shift5_2d_ref(active, token_grid[0], token_grid[1])
        x = x + active @ matrices[f"{layer}.narrow"]
    return rms_norm_ref(x) @ matrices["answer"]


def forward_backward_reference(
    shape: Shape,
    weights: torch.Tensor,
    inputs: torch.Tensor,
    slopes: torch.Tensor,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """FP32 forward and backward pass, returning `(outputs, grads_by_name)`."""
    matrices = {
        name: tensor.float().clone().detach().requires_grad_(True)
        for name, tensor in unflatten_weights(shape, weights).items()
    }
    x = inputs.float() @ matrices["embed"]
    if not shape.spatial:
        x = x + matrices["place"]
    head_dim = shape.width // shape.heads
    scale = 1.0 / math.sqrt(head_dim)
    for layer in range(shape.layers):
        norm1 = rms_norm_ref(x)
        qkv = norm1 @ matrices[f"{layer}.attend"]
        q, k, v = (
            part.view(*part.shape[:2], shape.heads, head_dim).transpose(1, 2)
            for part in qkv.chunk(3, dim=-1)
        )
        shares = (q @ k.mT * scale).softmax(dim=-1)
        attended = (shares @ v).transpose(1, 2).flatten(2)
        x = x + attended @ matrices[f"{layer}.join"]
        norm2 = rms_norm_ref(x)
        active = torch.relu(norm2 @ matrices[f"{layer}.widen"])
        if shape.spatial:
            active = shift5_2d_ref(active)
        x = x + active @ matrices[f"{layer}.narrow"]
    outputs = rms_norm_ref(x) @ matrices["answer"]
    outputs.backward(slopes.float())
    grads: dict[str, torch.Tensor] = {}
    for name, param in matrices.items():
        assert param.grad is not None
        grads[name] = param.grad.detach().clone()
    return outputs.detach(), grads


def _stack(
    shape: Shape, matrices: dict[str, torch.Tensor], x: torch.Tensor, layers: range
) -> torch.Tensor:
    """Runs some layers on `x` and returns it normalized."""
    head_dim = shape.width // shape.heads
    for layer in layers:
        qkv = rms_norm_ref(x) @ matrices[f"{layer}.attend"].float()
        q, k, v = (
            part.view(*part.shape[:2], shape.heads, head_dim).transpose(1, 2)
            for part in qkv.chunk(3, dim=-1)
        )
        shares = (q @ k.mT / math.sqrt(head_dim)).softmax(dim=-1)
        read = (shares @ v).transpose(1, 2).flatten(2)
        x = x + read @ matrices[f"{layer}.join"].float()
        active = torch.relu(rms_norm_ref(x) @ matrices[f"{layer}.widen"].float())
        if shape.spatial:
            active = shift5_2d_ref(active)
        x = x + active @ matrices[f"{layer}.narrow"].float()
    return rms_norm_ref(x)


def imagine_reference(
    shape: Shape,
    weights: torch.Tensor,
    inputs: torch.Tensor,
    moves: list[torch.Tensor],
    slopes: list[torch.Tensor],
    *,
    goals: Sequence[torch.Tensor] = (),
    pull: float = 0.0,
) -> tuple[list[torch.Tensor], dict[str, torch.Tensor]]:
    """FP32 version of `ShuaiModel.imagine` and its backward pass by autograd."""
    matrices = {
        name: tensor.float().clone().detach().requires_grad_(True)
        for name, tensor in unflatten_weights(shape, weights).items()
    }
    x = inputs.float() @ matrices["embed"]
    if not shape.spatial:
        x = x + matrices["place"]
    latent = _stack(shape, matrices, x, range(shape.layers))
    outs = [latent @ matrices["foresee"]]
    ends = []
    for move in moves:
        # Halves the gradient that goes back to the last position.
        latent = 0.5 * latent + 0.5 * latent.detach()
        x = move.float() @ matrices["act"] + latent
        latent = _stack(
            shape, matrices, x, range(shape.layers, shape.layers + shape.dynamics)
        )
        outs += [latent @ matrices["answer"], latent @ matrices["foresee"]]
        ends.append(latent)
    grads_in = [slope.float() for slope in slopes]
    if goals:
        distances = [
            0.5 * (end - goal).square().mean((1, 2)).sum()
            for end, goal in zip(ends, goals, strict=True)
        ]
        outs.append(pull * torch.stack(distances).sum())
        grads_in.append(torch.tensor(1.0))
    torch.autograd.backward(outs, grads_in)
    grads = {
        n: p.grad.detach().clone() for n, p in matrices.items() if p.grad is not None
    }
    return [out.detach() for out in outs[: len(slopes)]], grads


def represent_reference(
    shape: Shape, weights: torch.Tensor, inputs: torch.Tensor
) -> torch.Tensor:
    """FP32 version of `ShuaiModel.represent`."""
    matrices = unflatten_weights(shape, weights)
    x = inputs.float() @ matrices["embed"].float()
    if not shape.spatial:
        x = x + matrices["place"].float()
    return _stack(shape, matrices, x, range(shape.layers))


@dataclasses.dataclass
class OptimizerConfig:
    """Hyperparameters matching `crates/shuai-train/src/optimizer.rs`."""

    beta1: float = MOMENTUM
    beta2: float = VARIANCE_MOMENTUM
    epsilon: float = OPTIMIZER_EPSILON
    weight_decay: float = WEIGHT_DECAY


class ReferenceOptimizer:
    """CPU FP32 AdamW + EMA reference matching `crates/shuai-train/src/optimizer.rs`."""

    def __init__(
        self,
        shape: Shape,
        weights: torch.Tensor,
        keep: float = 0.995,
        config: OptimizerConfig | None = None,
    ) -> None:
        assert weights.numel() == shape.size()
        self.shape = shape
        self.config = config or OptimizerConfig()
        self.keep = keep
        self.weights = weights.float().clone().contiguous()
        self.average = weights.float().clone().contiguous()
        self.first = torch.zeros_like(self.weights)
        self.second = torch.zeros_like(self.weights)
        self.steps = 0

    def step(self, gradient: torch.Tensor, rate: float, max_norm: float) -> float:
        """Applies one clipped AdamW + EMA update; returns pre-clip gradient L2 norm."""
        grad = gradient.float().reshape(-1)
        assert grad.numel() == self.weights.numel()
        norm_sq = float(grad.double().square().sum().item())
        norm = math.sqrt(norm_sq) if norm_sq >= 0.0 else float("nan")
        if not math.isfinite(norm):
            return norm
        cut = min(1.0, max_norm / max(norm, 1e-12))
        self.steps += 1
        b1, b2 = self.config.beta1, self.config.beta2
        first_scale = 1.0 / (1.0 - b1**self.steps)
        second_scale = 1.0 / (1.0 - b2**self.steps)
        keep = min(self.keep, self.steps / (self.steps + 10.0))

        g = grad * cut
        self.first.add_(g - self.first, alpha=1.0 - b1)
        self.second.add_(g.square() - self.second, alpha=1.0 - b2)
        denom = (self.second * second_scale).sqrt().add_(self.config.epsilon)
        update = (
            self.first * first_scale
        ) / denom + self.config.weight_decay * self.weights
        self.weights.add_(update, alpha=-rate)
        self.average.add_(self.weights - self.average, alpha=1.0 - keep)
        return norm

    def save_checkpoint(self, path: str | Path) -> None:
        """Saves full optimizer state (weights, average, moments, step) atomically."""
        target = Path(path)
        partial = target.with_name(f"{target.name}.partial.{os.getpid()}")
        tensors = {
            "weights": self.weights.contiguous(),
            "average": self.average.contiguous(),
            "first": self.first.contiguous(),
            "second": self.second.contiguous(),
        }
        metadata = {
            "width": str(self.shape.width),
            "layers": str(self.shape.layers),
            "heads": str(self.shape.heads),
            "hidden": str(self.shape.hidden),
            "dynamics": str(self.shape.dynamics),
            "spatial": "1" if self.shape.spatial else "0",
            "steps": str(self.steps),
            "keep": repr(self.keep),
        }
        save_file(tensors, str(partial), metadata=metadata)
        partial.replace(target)

    @classmethod
    def load_checkpoint(
        cls,
        path: str | Path,
        config: OptimizerConfig | None = None,
    ) -> "ReferenceOptimizer":
        """Restores a checkpoint saved by `save_checkpoint`."""
        with safe_open(str(path), framework="pt", device="cpu") as handle:
            meta = handle.metadata() or {}
            shape = Shape(
                width=int(meta["width"]),
                layers=int(meta["layers"]),
                heads=int(meta["heads"]),
                hidden=int(meta["hidden"]),
                dynamics=int(meta.get("dynamics", 0)),
                spatial=int(meta.get("spatial", 0)) != 0,
            )
            opt = cls(
                shape,
                handle.get_tensor("weights"),
                keep=float(meta["keep"]),
                config=config,
            )
            opt.average = handle.get_tensor("average").float().clone().contiguous()
            opt.first = handle.get_tensor("first").float().clone().contiguous()
            opt.second = handle.get_tensor("second").float().clone().contiguous()
            opt.steps = int(meta["steps"])
        return opt
