"""Picks boards from the sparse observations that stay on the card."""

import ttnn

from tt_shuai.mesh import BF16, allocate, row_shards
from tt_shuai.ops.program import (
    READER,
    WRITER,
    accessors,
    addresses,
    all_cores,
    borrowed,
    buffers,
    compute,
    kernel,
    per_core,
)
from tt_shuai.shape import INPUTS, TILE, TOKENS
from tt_shuai.sparse import ALIGN, FIELDS, HEADER, SHARED


def gather_boards(chunk: ttnn.Tensor, index: ttnn.Tensor) -> ttnn.Tensor:
    """Fills in and tilizes the boards that `index` names, in L1.

    `index` is one page with the fields of each board, but with the address of the chunk. Every
    chunk has the layout of `chunk`. A trace can replay this op with other boards, because the
    kernels read them from the page.
    """
    mesh = chunk.device()
    boards = int(index.shape[-1]) // FIELDS
    width = INPUTS // TILE
    where = all_cores(mesh)
    share = per_core(mesh, boards)
    if boards % len(share):
        raise ValueError(
            f"{boards} boards do not spread evenly over {len(share)} cores"
        )
    out = allocate(
        (1, 1, boards * TOKENS, INPUTS),
        BF16,
        mesh,
        memory_config=row_shards(mesh, boards * TOKENS, INPUTS),
    )
    index_bytes = 4 * FIELDS * boards
    board_tiles = TOKENS // TILE * width
    # Two boards of rows, and room for lists that name every number.
    list_bytes = 4 * (HEADER + TOKENS * INPUTS + ALIGN)
    assert board_tiles * 2048 == 1 << 16

    program = ttnn.ProgramDescriptor(
        kernels=[
            kernel(
                "gather_reader.cpp",
                where,
                READER,
                [
                    TOKENS,
                    2 * INPUTS,
                    board_tiles,
                    index_bytes,
                    HEADER,
                    SHARED // 2,
                    list_bytes,
                    *accessors(chunk, index),
                ],
                common=addresses(index),
                runtime=share,
            ),
            kernel(
                "gather_filler.cpp",
                where,
                WRITER,
                [HEADER, list_bytes],
                runtime=share,
            ),
            kernel(
                "gather_compute.cpp",
                where,
                compute(ttnn.MathFidelity.HiFi4, fp32=False),
                [width, HEADER, list_bytes],
                runtime=share,
            ),
        ],
        semaphores=[],
        cbs=[
            *buffers(
                where,
                {
                    0: (BF16, 2 * board_tiles),
                    1: (BF16, -(-2 * list_bytes // 2048)),
                    2: (BF16, -(-index_bytes // 2048)),
                    3: (BF16, 1),
                    4: (BF16, 4),
                },
            ),
            borrowed(16, out),
        ],
    )
    ttnn.generic_op([chunk, index, out], program)
    return out
