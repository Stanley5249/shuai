"""Wormhole mesh management, collectives, transfers, and Flight Recorder scopes."""

from collections.abc import Generator, Sequence
from contextlib import contextmanager
from typing import Any

import torch
import ttnn

DRAM = ttnn.DRAM_MEMORY_CONFIG
BF16 = ttnn.bfloat16
BFP8 = ttnn.bfloat8_b
FP32 = ttnn.float32


def free(*tensors: ttnn.Tensor | None) -> None:
    """Deallocates every allocated device tensor in `tensors`."""
    for tensor in tensors:
        if tensor is not None and tensor.is_allocated():
            ttnn.deallocate(tensor)


class MeshContext:
    """Owns an open 1-chip or 2-chip mesh device and optional 1D fabric state."""

    def __init__(
        self,
        chips: int = 2,
        *,
        trace_region_size: int = 256_000_000,
        l1_small_size: int = 0,
        queues: int = 1,
        device_ids: Sequence[int] | None = None,
    ) -> None:
        self.chips = chips
        self.fabric = chips > 1
        if self.fabric:
            ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D)
        try:
            kwargs: dict[str, Any] = {
                "trace_region_size": trace_region_size,
                "l1_small_size": l1_small_size,
                "num_command_queues": queues,
            }
            if device_ids is not None:
                kwargs["physical_device_ids"] = list(device_ids)
            self.device = ttnn.open_mesh_device(ttnn.MeshShape(1, chips), **kwargs)
        except BaseException:
            self.close()
            raise

    def close(self) -> None:
        if hasattr(self, "device"):
            ttnn.close_mesh_device(self.device)
            del self.device
        if self.fabric:
            ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)
            self.fabric = False

    def __enter__(self) -> ttnn.MeshDevice:
        return self.device

    def __exit__(self, *_: object) -> None:
        self.close()


def num_links(mesh: ttnn.MeshDevice, cluster_axis: int = 1) -> int:
    """Returns safe Ethernet link count along `cluster_axis` (always 1 on Wormhole N300d)."""
    getter = getattr(ttnn, "get_num_links", None)
    if getter is not None:
        return int(getter(mesh, cluster_axis))
    return 1


class MeshGather:
    """Reusable 1D all-gather over a 1x2 mesh with alternating pre-allocated semaphores."""

    def __init__(self, mesh: ttnn.MeshDevice) -> None:
        self.mesh = mesh
        self.links = num_links(mesh, 1) if mesh.get_num_devices() > 1 else 1
        self.sets: list[tuple[list[Any], Any]] = []

    def _ensure_sets(self) -> None:
        if self.sets:
            return
        grid = cores(self.mesh)

        def sem() -> Any:
            return ttnn.create_global_semaphore(self.mesh, grid, 0)

        self.sets = [([sem(), sem()], sem()) for _ in range(2)]

    def release(self) -> None:
        self.sets.clear()

    def __call__(self, tensor: ttnn.Tensor, dim: int = 0) -> ttnn.Tensor:
        if self.mesh.get_num_devices() <= 1:
            return tensor
        self._ensure_sets()
        self.sets.reverse()
        semaphores, barrier = self.sets[0]
        return ttnn.experimental.all_gather_async(
            tensor,
            persistent_output_buffer=None,
            dim=dim,
            multi_device_global_semaphore=semaphores,
            barrier_semaphore=barrier,
            num_links=self.links,
            cluster_axis=1,
            topology=ttnn.Topology.Linear,
            memory_config=DRAM,
            chunks_per_sync=160,
            num_workers_per_link=4,
            num_buffers_per_channel=2,
        )


def mapper(mesh: ttnn.MeshDevice, shard: int | None = None) -> Any:
    """Returns mesh mapper for replication or sharding along `shard`, or None on 1 chip."""
    if mesh.get_num_devices() <= 1:
        return None
    if shard is None:
        return ttnn.ReplicateTensorToMesh(mesh)
    return ttnn.ShardTensorToMesh(mesh, dim=shard)


def allocate(
    shape: Sequence[int],
    dtype: Any,
    mesh: ttnn.MeshDevice,
    *,
    layout: Any = ttnn.TILE_LAYOUT,
    memory_config: Any = DRAM,
) -> ttnn.Tensor:
    return ttnn.allocate_tensor_on_device(
        ttnn.Shape(list(shape)), dtype, layout, mesh, memory_config
    )


def upload(
    mesh: ttnn.MeshDevice,
    value: torch.Tensor,
    *,
    dtype: Any = BF16,
    layout: Any = ttnn.TILE_LAYOUT,
    shard: int | None = None,
    memory_config: Any = DRAM,
) -> ttnn.Tensor:
    return ttnn.from_torch(
        value.contiguous(),
        device=mesh,
        dtype=dtype,
        layout=layout,
        memory_config=memory_config,
        mesh_mapper=mapper(mesh, shard),
    )


def first(tensor: ttnn.Tensor) -> torch.Tensor:
    """Reads chip 0's shard back to host as a torch tensor."""
    if tensor.device().get_num_devices() <= 1:
        return ttnn.to_torch(tensor)
    return ttnn.to_torch(ttnn.get_device_tensors(tensor)[0])


def gather_host(tensor: ttnn.Tensor) -> list[torch.Tensor]:
    """Reads every chip's shard back to host."""
    if tensor.device().get_num_devices() <= 1:
        return [ttnn.to_torch(tensor)]
    return [ttnn.to_torch(part) for part in ttnn.get_device_tensors(tensor.cpu())]


def cores(mesh: ttnn.MeshDevice) -> ttnn.CoreRangeSet:
    """CoreRangeSet covering the full compute grid."""
    grid = mesh.compute_with_storage_grid_size()
    return ttnn.CoreRangeSet(
        [ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid.x - 1, grid.y - 1))]
    )


def beside(tensor: ttnn.Tensor, columns: int) -> Any:
    """Keeps an output of `columns` on the cores that hold the rows of a sharded `tensor`."""
    if not tensor.is_sharded():
        return DRAM
    return row_shards(tensor.device(), int(tensor.padded_shape[-2]), columns)


def row_shards(mesh: ttnn.MeshDevice, rows: int, columns: int) -> Any:
    """L1 layout that gives every core an equal run of rows."""
    grid = mesh.compute_with_storage_grid_size()
    spec = ttnn.ShardSpec(
        cores(mesh),
        [rows // (grid.x * grid.y), columns],
        ttnn.ShardOrientation.ROW_MAJOR,
    )
    return ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, spec
    )


def free_dram(mesh: ttnn.MeshDevice) -> int:
    """Free DRAM bytes per chip."""
    view = ttnn.get_memory_view(mesh, ttnn.BufferType.DRAM)
    return int(
        view.num_banks
        * (view.total_bytes_per_bank - view.total_bytes_allocated_per_bank)
    )


def _find_recorder() -> Any:
    from ttnn import _ttnn

    recorder = getattr(_ttnn, "flight_recorder", None)
    return recorder if recorder is not None and recorder.enabled() else None


@contextmanager
def flight_scope(name: str) -> Generator[None]:
    """Marks a named scope on TT-Metal Flight Recorder timelines when enabled."""
    with flight_span("scope", text=name):
        yield


@contextmanager
def flight_span(name: str, *args: int, text: str = "") -> Generator[None]:
    """Emits a custom Flight Recorder span if available and enabled."""
    recorder = _find_recorder()
    if recorder is None:
        yield
        return
    start = recorder.now_ns()
    try:
        yield
    finally:
        recorder.span(name, start, recorder.now_ns(), [*args, 0, 0, 0, 0][:4], text)
