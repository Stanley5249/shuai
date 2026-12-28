"""Shared `ttnn.generic_op` program builders for custom Metalium C++ kernels."""

from collections.abc import Mapping, Sequence
from importlib.resources import files
import struct
from typing import Any

import ttnn

from tt_shuai.mesh import cores

KERNELS = files("tt_shuai") / "kernels"
TILE_BYTES = {
    ttnn.bfloat16: 2048,
    ttnn.bfloat8_b: 1088,
    ttnn.bfloat4_b: 576,
    ttnn.float32: 4096,
}
READER = ttnn.DataMovementConfigDescriptor(
    processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.NOC_0
)
WRITER = ttnn.DataMovementConfigDescriptor(
    processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_1
)


def bits(value: float) -> int:
    """IEEE-754 float32 bit pattern as unsigned 32-bit int."""
    return int(struct.unpack("<I", struct.pack("<f", value))[0])


def compute(
    fidelity: Any = ttnn.MathFidelity.HiFi4,
    *,
    fp32: bool = True,
    full_sync: bool = False,
    approx: bool = False,
    exact: Sequence[int] = (),
) -> Any:
    """Creates a `ComputeConfigDescriptor` with optional FP32-direct unpack CBs."""
    config = ttnn.ComputeConfigDescriptor(
        math_fidelity=fidelity,
        math_approx_mode=approx,
        fp32_dest_acc_en=fp32,
        dst_full_sync_en=full_sync,
    )
    if exact:
        modes = ttnn._ttnn.program_descriptor.VectorUnpackToDestMode(  # noqa: SLF001
            [
                ttnn.UnpackToDestMode.UnpackToDestFp32
                if index in exact
                else ttnn.UnpackToDestMode.Default
                for index in range(32)
            ]
        )
        config.unpack_to_dest_mode = modes
    return config


def grid_cores(mesh: ttnn.MeshDevice) -> list[tuple[int, int]]:
    """Every logical core `(x, y)` of the compute grid in row-major order."""
    grid = mesh.compute_with_storage_grid_size()
    return [(x, y) for y in range(grid.y) for x in range(grid.x)]


def split(units: int, count: int, block: int = 1) -> list[tuple[int, int]]:
    """Splits `units` evenly across `count` cores in multiples of `block`."""
    whole, extra = divmod(-(-units // block), count)
    out: list[tuple[int, int]] = []
    start = 0
    for index in range(count):
        size = min((whole + int(index < extra)) * block, units - start)
        out.append((start, size))
        start += size
    return out


def per_core(
    mesh: ttnn.MeshDevice, units: int, block: int = 1
) -> dict[tuple[int, int], list[int]]:
    """Maps each core `(x, y)` to `[start, count]` covering `units`."""
    all_cores = grid_cores(mesh)
    spans = split(units, len(all_cores), block=block)
    return {
        core: [start, size]
        for core, (start, size) in zip(all_cores, spans, strict=True)
    }


def accessors(*tensors: ttnn.Tensor) -> list[int]:
    """Compile-time `TensorAccessorArgs` for one or more tensors."""
    return [
        arg
        for tensor in tensors
        for arg in ttnn.TensorAccessorArgs(tensor).get_compile_time_args()
    ]


def addresses(*tensors: ttnn.Tensor) -> list[int]:
    """DRAM/L1 base addresses of `tensors`."""
    return [int(tensor.buffer_address()) for tensor in tensors]


def kernel(
    source: str,
    where: ttnn.CoreRangeSet,
    config: object,
    compile_args: Sequence[int] = (),
    *,
    common: Sequence[int] = (),
    runtime: Mapping[tuple[int, int], Sequence[int]] | None = None,
    defines: Sequence[tuple[str, str]] = (),
) -> Any:
    """Builds a `KernelDescriptor` from a C++ source under `tt_shuai/kernels`."""
    per = ttnn.RuntimeArgs()
    for (x, y), values in (runtime or {}).items():
        per[x][y] = list(values)
    path = source if "/" in source else str(KERNELS / source)
    return ttnn.KernelDescriptor(
        kernel_source=path,
        core_ranges=where,
        compile_time_args=list(compile_args),
        common_runtime_args=list(common),
        runtime_args=per,
        defines=list(defines),
        config=config,
    )


def buffers(
    where: ttnn.CoreRangeSet,
    sizes: Mapping[int, tuple[Any, int]],
) -> list[Any]:
    """Builds circular buffer descriptors `{cb_idx: (dtype, num_tiles)}`."""
    return [
        ttnn.CBDescriptor(
            total_size=tiles * TILE_BYTES[dtype],
            core_ranges=where,
            format_descriptors=[
                ttnn.CBFormatDescriptor(
                    buffer_index=index,
                    data_format=dtype,
                    page_size=TILE_BYTES[dtype],
                )
            ],
        )
        for index, (dtype, tiles) in sizes.items()
    ]


def borrowed(index: int, tensor: ttnn.Tensor) -> Any:
    """A circular buffer over the shards of `tensor`, so kernels use them without a copy."""
    return ttnn.cb_descriptor_from_sharded_tensor(index, tensor)


def all_cores(mesh: ttnn.MeshDevice) -> ttnn.CoreRangeSet:
    return cores(mesh)
