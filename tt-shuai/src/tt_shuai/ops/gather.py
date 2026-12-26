"""Picks boards from observations that stay on the card."""

import ttnn

from tt_shuai.mesh import BF16, allocate, row_shards
from tt_shuai.ops.program import (
    READER,
    accessors,
    addresses,
    all_cores,
    borrowed,
    buffers,
    compute,
    kernel,
    per_core,
)
from tt_shuai.shape import TILE, TOKENS


def gather_boards(slot: ttnn.Tensor, index: ttnn.Tensor) -> ttnn.Tensor:
    """Tilizes the boards that `index` names into L1.

    `index` is one page of `(slot address, board)` pairs. Every slot has the layout of `slot`.
    A trace can replay this op with new pairs, because the kernels read them from the page.
    """
    mesh = slot.device()
    columns = int(slot.shape[-1])
    boards = int(index.shape[-1]) // 2
    width = columns // TILE
    where = all_cores(mesh)
    share = per_core(mesh, boards)
    out = allocate(
        (1, 1, boards * TOKENS, columns),
        BF16,
        mesh,
        memory_config=row_shards(mesh, boards * TOKENS, columns),
    )
    index_bytes = 8 * boards
    program = ttnn.ProgramDescriptor(
        kernels=[
            kernel(
                "gather_reader.cpp",
                where,
                READER,
                [TOKENS, 2 * columns, width, index_bytes, *accessors(slot, index)],
                common=addresses(index),
                runtime=share,
            ),
            kernel(
                "gather_compute.cpp",
                where,
                compute(ttnn.MathFidelity.HiFi4, fp32=False),
                [width],
                runtime={
                    core: [count * TOKENS // TILE] for core, (_, count) in share.items()
                },
            ),
        ],
        semaphores=[],
        cbs=[
            *buffers(where, {0: (BF16, 4 * width), 1: (BF16, 2)}),
            borrowed(16, out),
        ],
    )
    ttnn.generic_op([slot, index, out], program)
    return out
