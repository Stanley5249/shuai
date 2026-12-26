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
BATCH = 4
# TT-Metal's rounded 1 / ln 2, which its polynomial for the rest expects.
EXP_FACTOR = 1.4426950216293335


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

    cb_sizes: dict[int, tuple[Any, int]] = {
        0: (qkv.dtype, 4 * BATCH),  # Q (double buffered)
        1: (qkv.dtype, 4 * BATCH),  # K
        2: (qkv.dtype, 4 * BATCH),  # V
        3: (BF16, 1),  # ones
        4: (BF16, 4 * BATCH),  # S
        5: (BF16, 2 * BATCH),  # row max
        6: (BF16, 4 * BATCH),  # E
        8: (BF16, 2 * BATCH),  # 1 / Z
        9: (BF16, 4 * BATCH),  # P
        16: (out_dtype, 4 * BATCH),  # O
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
                [bits(scale * EXP_FACTOR), BATCH],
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

    cb_sizes: dict[int, tuple[Any, int]] = {
        0: (qkv.dtype, 4 * BATCH),  # Q
        1: (qkv.dtype, 4 * BATCH),  # K
        2: (qkv.dtype, 4 * BATCH),  # V
        3: (d_out.dtype, 4 * BATCH),  # dO
        4: (BF16, 1),  # ones
        5: (BF16, 4 * BATCH),  # S
        6: (BF16, 2 * BATCH),  # row max
        7: (BF16, 4 * BATCH),  # E
        8: (BF16, 4 * BATCH),  # P * scale
        9: (BF16, 4 * BATCH),  # 1 / Z and scale / Z
        10: (BF16, 4 * BATCH),  # P
        11: (BF16, 4 * BATCH),  # P^T or dS^T
        12: (BF16, 4 * BATCH),  # dP
        13: (FP32, 2 * BATCH),  # dP * P
        14: (BF16, 2 * BATCH),  # its row sums
        15: (BF16, 4 * BATCH),  # dS
        16: (out_dtype, 4 * BATCH),  # dV
        17: (out_dtype, 4 * BATCH),  # dQ
        18: (out_dtype, 4 * BATCH),  # dK
        19: (BF16, 4 * BATCH),  # dP - row sums
    }

    program = ttnn.ProgramDescriptor(
        kernels=[
            kernel(
                "attn_bwd_reader.cpp",
                where,
                READER,
                [heads, *accessors(qkv, d_out)],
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
                [bits(scale * EXP_FACTOR), BATCH, bits(scale)],
                runtime=runtime,
            ),
        ],
        semaphores=[],
        cbs=buffers(where, cb_sizes),
    )
    ttnn.generic_op([qkv, d_out, d_qkv], program)
    return d_qkv
