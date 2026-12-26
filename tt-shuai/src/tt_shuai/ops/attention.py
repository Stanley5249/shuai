"""Custom Metalium C++ fused 64-token, 32-dim Multi-Head Attention forward and backward ops."""

import math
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
from tt_shuai.shape import TILE, TOKENS

# Heads that the compute kernels take through one step before the next.
BATCH = 8
# TT-Metal's rounded 1 / ln 2, which its polynomial for the rest expects.
EXP_FACTOR = 1.4426950216293335


def heads_at_once(qkv: ttnn.Tensor) -> int:
    """Returns how many heads each step of the kernels takes.

    Twice the rows of a PPO half in L1 leave room for only half as many.
    """
    grid = qkv.device().compute_with_storage_grid_size()
    rows = int(qkv.shape[-2]) // TILE // (grid.x * grid.y)
    return BATCH // 2 if qkv.is_sharded() and rows > 8 else BATCH


def attn_fwd(
    qkv: ttnn.Tensor,
    *,
    heads: int,
    out_dtype: Any = BFP8,
) -> ttnn.Tensor:
    """Fused 64-token, 32-dim MHA forward reading packed `qkv [1, 1, B*64, 3*W]` -> `out [1, 1, B*64, W]`."""
    mesh = qkv.device()
    rows = int(qkv.shape[-2])
    cols = int(qkv.shape[-1])
    assert rows % TOKENS == 0
    assert cols == 3 * heads * TILE
    boards = rows // TOKENS
    width = heads * TILE
    scale = 1.0 / math.sqrt(TILE)

    out = allocate(
        (1, 1, rows, width), out_dtype, mesh, memory_config=beside(qkv, width)
    )
    where = all_cores(mesh)
    runtime = per_core(mesh, boards * heads)
    batch = heads_at_once(qkv)

    cb_sizes: dict[int, tuple[Any, int]] = {
        0: (qkv.dtype, 4 * batch),  # Q (double buffered)
        1: (qkv.dtype, 4 * batch),  # K
        2: (qkv.dtype, 4 * batch),  # V
        3: (BF16, 1),  # ones
        4: (BF16, 4 * batch),  # E
        5: (BF16, 2 * batch),  # 1 / Z
        6: (BF16, 2 * batch),  # E @ V
        16: (out_dtype, 4 * batch),  # O
    }

    program = ttnn.ProgramDescriptor(
        kernels=[
            kernel(
                "attn_fwd_reader.cpp",
                where,
                READER,
                [heads, *accessors(qkv)],
                common=addresses(qkv),
                runtime=runtime,
            ),
            kernel(
                "attn_fwd_writer.cpp",
                where,
                WRITER,
                [heads, *accessors(out)],
                common=addresses(out),
                runtime=runtime,
            ),
            kernel(
                "attn_fwd_compute.cpp",
                where,
                compute(ttnn.MathFidelity.HiFi2, fp32=True, approx=False),
                [bits(scale * EXP_FACTOR), batch],
                runtime=runtime,
            ),
        ],
        semaphores=[],
        cbs=buffers(where, cb_sizes),
    )
    ttnn.generic_op([qkv, out], program)
    return out


def attn_bwd(
    qkv: ttnn.Tensor,
    d_out: ttnn.Tensor,
    *,
    heads: int,
    out_dtype: Any = BFP8,
) -> ttnn.Tensor:
    """Fused 64-token, 32-dim MHA backward reading `qkv [1, 1, B*64, 3*W]` and `d_out [1, 1, B*64, W]` -> `d_qkv`."""
    mesh = qkv.device()
    rows = int(qkv.shape[-2])
    cols = int(qkv.shape[-1])
    assert rows % TOKENS == 0
    assert cols == 3 * heads * TILE
    assert int(d_out.shape[-2]) == rows
    assert int(d_out.shape[-1]) == heads * TILE
    boards = rows // TOKENS
    scale = 1.0 / math.sqrt(TILE)

    d_qkv = allocate(
        (1, 1, rows, cols), out_dtype, mesh, memory_config=beside(qkv, cols)
    )
    where = all_cores(mesh)
    runtime = per_core(mesh, boards * heads)
    batch = heads_at_once(qkv)

    cb_sizes: dict[int, tuple[Any, int]] = {
        0: (qkv.dtype, 4 * batch),  # Q
        1: (qkv.dtype, 4 * batch),  # K
        2: (qkv.dtype, 4 * batch),  # V
        3: (d_out.dtype, 4 * batch),  # dO
        4: (BF16, 3),  # one, minus one and the scale
        5: (BF16, 4 * batch),  # E
        6: (BF16, 2 * batch),  # 1 / Z
        7: (BF16, 4 * batch),  # P
        8: (BF16, 4 * batch),  # P^T or dS^T
        9: (BF16, 2 * batch),  # dO * scale
        10: (BF16, 4 * batch),  # dP
        11: (FP32, 2 * batch),  # dP * P
        12: (BF16, 2 * batch),  # its negative row sums
        13: (BF16, 4 * batch),  # dS
        16: (out_dtype, 4 * batch),  # dV
        17: (out_dtype, 4 * batch),  # dQ
        18: (out_dtype, 4 * batch),  # dK
    }

    program = ttnn.ProgramDescriptor(
        kernels=[
            kernel(
                "attn_bwd_reader.cpp",
                where,
                READER,
                [heads, bits(scale), *accessors(qkv, d_out)],
                common=addresses(qkv, d_out),
                runtime=runtime,
            ),
            kernel(
                "attn_bwd_writer.cpp",
                where,
                WRITER,
                [heads, *accessors(d_qkv)],
                common=addresses(d_qkv),
                runtime=runtime,
            ),
            kernel(
                "attn_bwd_compute.cpp",
                where,
                compute(ttnn.MathFidelity.HiFi2, fp32=True, approx=False),
                [bits(scale * EXP_FACTOR), batch],
                runtime=runtime,
            ),
        ],
        semaphores=[],
        cbs=buffers(where, cb_sizes),
    )
    ttnn.generic_op([qkv, d_out, d_qkv], program)
    return d_qkv
