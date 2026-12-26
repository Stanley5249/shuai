"""Custom Metalium C++ fused RMSNorm forward and backward ops (with optional residual add)."""

from typing import Any

import ttnn

from tt_shuai.mesh import BF16, BFP8, FP32, allocate, beside
from tt_shuai.ops.program import (
    READER,
    WRITER,
    accessors,
    addresses,
    all_cores,
    bits,
    buffers,
    compute,
    kernel,
    per_core,
)
from tt_shuai.shape import EPSILON, TILE


def rms_norm_fwd(
    x: ttnn.Tensor,
    *,
    residual: ttnn.Tensor | None = None,
    epsilon: float = EPSILON,
    out_dtype: Any = BFP8,
    emit_scale: bool = True,
) -> tuple[ttnn.Tensor, ttnn.Tensor | None, ttnn.Tensor | None]:
    """Fused `[x_sum = x + residual]`, `inv_rms = rsqrt(mean(x_sum^2) + eps)`, `normal = x_sum * inv_rms`.

    Returns `(normal, x_sum_or_none, inv_rms_or_none)`. `inv_rms` has shape `[1, 1, rows, 32]` with every
    column equal to the row's inverse RMS, ready for `rms_norm_bwd`.
    """
    mesh = x.device()
    rows = int(x.padded_shape[-2])
    cols = int(x.padded_shape[-1])
    row_tiles = rows // TILE
    width = cols // TILE
    block = 4 if width % 4 == 0 else 1
    has_residual = residual is not None
    # A shorter residual, such as one row per token, repeats down the rows.
    residual_rows = (
        row_tiles if residual is None else int(residual.padded_shape[-2]) // TILE
    )
    assert row_tiles % residual_rows == 0

    dx = x if residual is None else residual
    where_out = beside(x, cols)
    norm_out = allocate(tuple(x.shape), out_dtype, mesh, memory_config=where_out)
    x_out = (
        allocate(tuple(x.shape), BF16, mesh, memory_config=where_out)
        if has_residual
        else norm_out
    )
    scale_out = (
        allocate(
            (1, 1, int(x.shape[-2]), TILE),
            BF16,
            mesh,
            memory_config=beside(x, TILE),
        )
        if emit_scale
        else norm_out
    )

    where = all_cores(mesh)
    runtime = per_core(mesh, row_tiles)

    cb_sizes: dict[int, tuple[Any, int]] = {
        0: (x.dtype, 2 * width),
        1: (dx.dtype, 2 * width if has_residual else 1),
        2: (BF16, 1),
        3: (BF16, width if has_residual else 1),
        4: (FP32, 1),
        5: (BF16, 1),
        16: (out_dtype, 2 * width),
        17: (BF16, 2 * width if has_residual else 1),
        18: (BF16, 2 if emit_scale else 1),
    }

    program = ttnn.ProgramDescriptor(
        kernels=[
            kernel(
                "rms_norm_fwd_reader.cpp",
                where,
                READER,
                [width, int(has_residual), residual_rows, *accessors(x, dx)],
                common=addresses(x, dx),
                runtime=runtime,
            ),
            kernel(
                "rms_norm_fwd_writer.cpp",
                where,
                WRITER,
                [
                    width,
                    block,
                    int(has_residual),
                    int(emit_scale),
                    *accessors(norm_out, x_out, scale_out),
                ],
                common=addresses(norm_out, x_out, scale_out),
                runtime=runtime,
            ),
            kernel(
                "rms_norm_fwd_compute.cpp",
                where,
                compute(ttnn.MathFidelity.HiFi4, fp32=True, approx=False),
                [
                    width,
                    block,
                    bits(epsilon),
                    bits(1.0 / cols),
                    int(has_residual),
                    int(emit_scale),
                ],
                runtime=runtime,
            ),
        ],
        semaphores=[],
        cbs=buffers(where, cb_sizes),
    )

    tensors = [x]
    if has_residual:
        tensors.append(dx)
    tensors.append(norm_out)
    if has_residual:
        tensors.append(x_out)
    if emit_scale:
        tensors.append(scale_out)
    ttnn.generic_op(tensors, program)

    return (
        norm_out,
        x_out if has_residual else None,
        scale_out if emit_scale else None,
    )


def rms_norm_bwd(
    normal: ttnn.Tensor,
    inv_rms: ttnn.Tensor,
    grad: ttnn.Tensor,
    *,
    residual: ttnn.Tensor | None = None,
    out_dtype: Any = BF16,
) -> ttnn.Tensor:
    """Fused RMSNorm backward: `(grad - normal * mean_row(normal * grad)) * inv_rms [+ residual]`."""
    mesh = normal.device()
    rows = int(normal.padded_shape[-2])
    cols = int(normal.padded_shape[-1])
    row_tiles = rows // TILE
    width = cols // TILE
    block = 4 if width % 4 == 0 else 1
    has_residual = residual is not None

    res = grad if residual is None else residual
    out = allocate(
        tuple(normal.shape), out_dtype, mesh, memory_config=beside(normal, cols)
    )

    where = all_cores(mesh)
    runtime = per_core(mesh, row_tiles)

    cb_sizes: dict[int, tuple[Any, int]] = {
        0: (normal.dtype, 2 * width),
        1: (grad.dtype, 2 * width),
        2: (inv_rms.dtype, 2),
        3: (res.dtype, 2 * block if has_residual else 1),
        4: (BF16, 1),
        5: (FP32, 1),
        6: (BF16, 1),
        16: (out_dtype, 2 * block),
    }

    program = ttnn.ProgramDescriptor(
        kernels=[
            kernel(
                "rms_norm_bwd_reader.cpp",
                where,
                READER,
                [
                    width,
                    block,
                    int(has_residual),
                    *accessors(normal, grad, inv_rms, res),
                ],
                common=addresses(normal, grad, inv_rms, res),
                runtime=runtime,
            ),
            kernel(
                "rms_norm_bwd_writer.cpp",
                where,
                WRITER,
                [width, block, *accessors(out)],
                common=addresses(out),
                runtime=runtime,
            ),
            kernel(
                "rms_norm_bwd_compute.cpp",
                where,
                compute(ttnn.MathFidelity.HiFi4, fp32=True, approx=False),
                [width, block, bits(-1.0 / cols), int(has_residual)],
                runtime=runtime,
            ),
        ],
        semaphores=[],
        cbs=buffers(where, cb_sizes),
    )

    tensors = [normal, grad, inv_rms]
    if has_residual:
        tensors.append(res)
    tensors.append(out)
    ttnn.generic_op(tensors, program)
    return out
