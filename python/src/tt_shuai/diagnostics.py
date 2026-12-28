"""Reduces gradients and actual master-weight changes before reading any scalars."""

import math
from typing import TypedDict

import ttnn

from tt_shuai.mesh import FP32, first, free
from tt_shuai.ops.optimizer import StateLayout
from tt_shuai.shape import TILE


class Sample(TypedDict):
    matrix: str
    gradient_l2: float
    max_abs: float
    zero_ratio: float
    update_ratio: float | None


def matrix_statistics(
    layout: StateLayout,
    gradients: list[ttnn.Tensor],
    before: ttnn.Tensor,
    after: ttnn.Tensor,
    config: ttnn.WormholeComputeKernelConfig,
) -> list[Sample]:
    def squares(x: ttnn.Tensor) -> ttnn.Tensor:
        return ttnn.sum(ttnn.multiply(x, x, dtype=FP32), compute_kernel_config=config)

    queued = []
    for entry in layout.entries:
        group = layout.groups[entry.group_index]
        row = (entry.tile_start - group.tile_start) // entry.col_tiles * TILE
        grad = gradients[entry.group_index][:, :, row : row + entry.rows, :]
        # Packed state uses a different element order. Both norms are permutation invariant.
        start, end = entry.tile_start * TILE, entry.tile_end * TILE
        old = before[:, :, :, start:end]
        new = after[:, :, :, start:end]
        queued.append(
            (
                squares(grad),
                ttnn.max(ttnn.abs(grad)),
                ttnn.sum(
                    ttnn.typecast(ttnn.eq(grad, 0.0), FP32),
                    compute_kernel_config=config,
                ),
                squares(old),
                squares(ttnn.subtract(new, old)),
            )
        )

    samples: list[Sample] = []
    for entry, values in zip(layout.entries, queued, strict=True):
        energy, peak, zeros, weight, change = (
            float(first(value).float().item()) for value in values
        )
        free(*values)
        samples.append(
            {
                "matrix": entry.name,
                "gradient_l2": math.sqrt(max(energy, 0.0)),
                "max_abs": peak,
                "zero_ratio": zeros / (entry.rows * entry.columns),
                "update_ratio": (
                    math.sqrt(max(change, 0.0) / weight) if weight > 0.0 else None
                ),
            }
        )
    return samples
