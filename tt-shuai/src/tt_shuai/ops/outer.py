"""Custom Metalium C++ L1-resident K-split outer product (`x^T @ grad`)."""

from typing import Any

import ttnn

from tt_shuai.mesh import BF16, BFP8, allocate
from tt_shuai.ops.program import (
    READER,
    TILE_BYTES,
    WRITER,
    accessors,
    addresses,
    all_cores,
    borrowed,
    buffers,
    compute,
    kernel,
)
from tt_shuai.shape import TILE

# Conservative L1 budget for CBs (leaving margin for kernel binaries and runtime state).
MAX_CB_BYTES = 1_200_000


def outer_product(
    x: ttnn.Tensor,
    grad: ttnn.Tensor,
    *,
    out_dtype: Any = BF16,
) -> ttnn.Tensor:
    """Computes `x^T @ grad` (`[1, 1, M, N]`) from a slice of rows on each core.

    The cores send their partial tiles straight to the core that adds them up."""
    mesh = x.device()
    rows = int(x.shape[2])
    m_dim = int(x.shape[3])
    n_dim = int(grad.shape[3])
    assert rows % TILE == 0
    assert m_dim % TILE == 0
    assert n_dim % TILE == 0

    k_tiles = rows // TILE
    m_tiles = m_dim // TILE
    n_tiles = n_dim // TILE
    grid = mesh.compute_with_storage_grid_size()
    # Neighbors in this order share no row or column, which spreads the traffic to a few owners.
    cores_list = [
        (x, (x + turn) % grid.y) for turn in range(grid.y) for x in range(grid.x)
    ]
    num_cores = len(cores_list)
    parts = min(num_cores, k_tiles)
    # Assign each active core a contiguous chunk of K tile-rows.
    base, extra = divmod(k_tiles, parts)
    max_k = base + (1 if extra else 0)

    in_l1 = x.is_sharded() and grad.is_sharded()
    tiles = m_tiles * n_tiles
    # Every core adds up the partial tiles of its share of the sum, two at a time.
    owned = -(-tiles // num_cores)
    slots = parts + parts % 2
    wide = next(n for n in (4, 3, 2, 1) if n_tiles % n == 0)

    def sizes(turned: Any) -> dict[int, tuple[Any, int]]:
        copies = {
            0: (x.dtype, 2 * m_tiles),
            1: (grad.dtype, max_k * n_tiles),
        }
        return (copies if not in_l1 else {}) | {
            2: (turned, max_k * m_tiles),
            3: (out_dtype, owned * slots),
            16: (out_dtype, min(tiles, 8 * wide)),
            17: (out_dtype, owned),
        }

    def footprint(turned: Any) -> int:
        return sum(count * TILE_BYTES[kind] for kind, count in sizes(turned).values())

    turned = BF16 if footprint(BF16) <= MAX_CB_BYTES else BFP8
    assert footprint(turned) <= MAX_CB_BYTES, (
        f"outer_product L1 CBs ({footprint(turned)} B) exceed budget for ({rows}, {m_dim}, {n_dim})"
    )

    out = allocate((1, 1, m_dim, n_dim), out_dtype, mesh)
    where = all_cores(mesh)

    runtime: dict[tuple[int, int], list[int]] = {}
    k_cursor = 0
    for idx, core in enumerate(cores_list):
        count = base + int(idx < extra) if idx < parts else 0
        runtime[core] = [k_cursor, count, idx, len(range(idx, tiles, num_cores))]
        k_cursor += count

    cbs = buffers(where, sizes(turned))
    if in_l1:
        cbs += [borrowed(0, x), borrowed(1, grad)]
    places = [
        mesh.worker_core_from_logical_core(ttnn.CoreCoord(*core)) for core in cores_list
    ]

    program = ttnn.ProgramDescriptor(
        kernels=[
            kernel(
                "outer_reader.cpp",
                where,
                READER,
                [m_tiles, n_tiles, int(in_l1), parts, slots, *accessors(x, grad)],
                common=addresses(x, grad),
                runtime=runtime,
            ),
            kernel(
                "outer_writer.cpp",
                where,
                WRITER,
                [tiles, wide, slots, num_cores, *accessors(out)],
                common=[*addresses(out), *(at.x << 16 | at.y for at in places)],
                runtime=runtime,
            ),
            kernel(
                "outer_compute.cpp",
                where,
                compute(ttnn.MathFidelity.HiFi2, fp32=True, approx=False),
                [m_tiles, n_tiles, wide, slots],
                runtime=runtime,
            ),
        ],
        semaphores=[ttnn.SemaphoreDescriptor(0, ttnn.CoreType.WORKER, where, 0)],
        cbs=cbs,
    )
    ttnn.generic_op([x, grad, out], program)
    return out
