"""Custom Metalium C++ L1-resident K-split outer product (`x^T @ grad`)."""

from typing import Any

import ttnn

from tt_shuai.mesh import BF16, allocate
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
    grid_cores,
    kernel,
)
from tt_shuai.shape import TILE

SUM_CONFIG = ttnn.WormholeComputeKernelConfig(
    math_fidelity=ttnn.MathFidelity.HiFi3,
    math_approx_mode=False,
    fp32_dest_acc_en=True,
    packer_l1_acc=True,
)
# Conservative L1 budget for CBs (leaving margin for kernel binaries and runtime state).
MAX_CB_BYTES = 1_200_000


def outer_product(
    x: ttnn.Tensor,
    grad: ttnn.Tensor,
    *,
    out_dtype: Any = BF16,
) -> ttnn.Tensor:
    """Computes `x^T @ grad` (`[1, 1, M, N]`) via L1-resident K-split Metalium kernel + reduction."""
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
    cores_list = grid_cores(mesh)
    num_cores = len(cores_list)
    parts = min(num_cores, k_tiles)
    # Assign each active core a contiguous chunk of K tile-rows.
    base, extra = divmod(k_tiles, parts)
    max_k = base + (1 if extra else 0)

    in_l1 = x.is_sharded() and grad.is_sharded()

    # Check L1 CB footprint: cb_x (2*M_t) + cb_xt (max_k*M_t) + cb_g (max_k*N_t) + cb_out (8).
    xt_dtype = BF16
    copies = (
        0
        if in_l1
        else 2 * m_tiles * TILE_BYTES[x.dtype]
        + max_k * n_tiles * TILE_BYTES[grad.dtype]
    )
    cb_bytes = (
        copies + max_k * m_tiles * TILE_BYTES[xt_dtype] + 8 * TILE_BYTES[out_dtype]
    )
    assert cb_bytes <= MAX_CB_BYTES, (
        f"outer_product L1 CBs ({cb_bytes} B) exceed budget for ({rows}, {m_dim}, {n_dim})"
    )

    sub_m, sub_n = next(
        (hm, hn)
        for hm, hn in ((2, 2), (4, 1), (1, 4), (2, 1), (1, 2), (1, 1))
        if m_tiles % hm == 0 and n_tiles % hn == 0
    )

    partials = allocate((parts, 1, m_dim, n_dim), out_dtype, mesh)
    where = all_cores(mesh)

    runtime: dict[tuple[int, int], list[int]] = {}
    k_cursor = 0
    for idx, core in enumerate(cores_list):
        if idx < parts:
            cnt = base + (1 if idx < extra else 0)
            runtime[core] = [k_cursor, cnt, idx]
            k_cursor += cnt
        else:
            runtime[core] = [0, 0, idx]

    cb_sizes: dict[int, tuple[Any, int]] = {
        2: (xt_dtype, max_k * m_tiles),
        16: (out_dtype, 2 * sub_m * sub_n),
    }

    if not in_l1:
        cb_sizes[0] = (x.dtype, 2 * m_tiles)
        cb_sizes[1] = (grad.dtype, max_k * n_tiles)
    cbs = buffers(where, cb_sizes)
    if in_l1:
        cbs += [borrowed(0, x), borrowed(1, grad)]

    program = ttnn.ProgramDescriptor(
        kernels=[
            kernel(
                "outer_reader.cpp",
                where,
                READER,
                [m_tiles, n_tiles, int(in_l1), *accessors(x, grad)],
                common=addresses(x, grad),
                runtime=runtime,
            ),
            kernel(
                "outer_writer.cpp",
                where,
                WRITER,
                [m_tiles, n_tiles, sub_m, sub_n, *accessors(partials)],
                common=addresses(partials),
                runtime=runtime,
            ),
            kernel(
                "outer_compute.cpp",
                where,
                compute(ttnn.MathFidelity.HiFi2, fp32=True, approx=False),
                [m_tiles, n_tiles, sub_m, sub_n],
                runtime=runtime,
            ),
        ],
        semaphores=[],
        cbs=cbs,
    )
    ttnn.generic_op([x, grad, partials], program)
    if parts == 1:
        return partials
    return ttnn.sum(partials, dim=0, keepdim=True, compute_kernel_config=SUM_CONFIG)
