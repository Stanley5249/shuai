"""On-device fused AdamW + EMA + BF16 refresh and flat-state tile layout."""

from collections.abc import Mapping, Sequence
import dataclasses

import torch
import ttnn

from tt_shuai.mesh import BF16, FP32
from tt_shuai.ops.program import (
    READER,
    WRITER,
    accessors,
    all_cores,
    buffers,
    compute,
    kernel,
    per_core,
)
from tt_shuai.reference import OptimizerConfig
from tt_shuai.shape import TILE, Shape, flatten_weights, unflatten_weights


@dataclasses.dataclass(frozen=True)
class MatrixEntry:
    """Position of one weight matrix inside the flat FP32 state and width-grouped grads."""

    name: str
    rows: int
    columns: int
    group_index: int
    tile_start: int
    tile_end: int

    @property
    def row_tiles(self) -> int:
        return self.rows // TILE

    @property
    def col_tiles(self) -> int:
        return self.columns // TILE


@dataclasses.dataclass(frozen=True)
class WidthGroup:
    """Matrices sharing a column width so their gradients stack cleanly for `all_gather`."""

    columns: int
    names: tuple[str, ...]
    tile_start: int
    tile_end: int


class StateLayout:
    """Orders all matrices by width group so flat state, stacked grads, and 27 BF16 weights align 1:1 by tile."""

    def __init__(self, shape: Shape) -> None:
        self.shape = shape
        by_width: dict[int, list[tuple[str, int, int]]] = {}
        for name, rows, columns in shape.matrices():
            assert rows % TILE == 0
            assert columns % TILE == 0
            by_width.setdefault(columns, []).append((name, rows, columns))

        entries: list[MatrixEntry] = []
        groups: list[WidthGroup] = []
        cursor = 0
        for group_index, (columns, items) in enumerate(by_width.items()):
            group_start = cursor
            names: list[str] = []
            for name, rows, cols in items:
                tiles = (rows // TILE) * (cols // TILE)
                entries.append(
                    MatrixEntry(
                        name=name,
                        rows=rows,
                        columns=cols,
                        group_index=group_index,
                        tile_start=cursor,
                        tile_end=cursor + tiles,
                    )
                )
                names.append(name)
                cursor += tiles
            groups.append(
                WidthGroup(
                    columns=columns,
                    names=tuple(names),
                    tile_start=group_start,
                    tile_end=cursor,
                )
            )
        self.entries = tuple(entries)
        self.by_name = {entry.name: entry for entry in entries}
        self.groups = tuple(groups)
        self.total_tiles = cursor

    def pack_host(self, flat_weights: torch.Tensor) -> torch.Tensor:
        """Converts flat `shuai-net` weights to `[1, 1, 32, total_tiles * 32]` tile-aligned FP32."""
        matrices = unflatten_weights(self.shape, flat_weights.float())
        tiles: list[torch.Tensor] = []
        for entry in self.entries:
            mat = matrices[entry.name]
            rt, ct = entry.row_tiles, entry.col_tiles
            # Row-major tile order matching TTNN TILE_LAYOUT page numbering.
            tiled = (
                mat.view(rt, TILE, ct, TILE)
                .permute(0, 2, 1, 3)
                .reshape(rt * ct, TILE, TILE)
            )
            tiles.append(tiled)
        all_tiles = torch.cat(tiles, dim=0)  # [total_tiles, 32, 32]
        return (
            all_tiles.permute(1, 0, 2)
            .reshape(1, 1, TILE, self.total_tiles * TILE)
            .contiguous()
        )

    def unpack_host(self, state: torch.Tensor) -> torch.Tensor:
        """Converts `[1, 1, 32, total_tiles * 32]` FP32 back to flat `shuai-net` weight order."""
        all_tiles = state.float().view(TILE, self.total_tiles, TILE).permute(1, 0, 2)
        matrices: dict[str, torch.Tensor] = {}
        for entry in self.entries:
            rt, ct = entry.row_tiles, entry.col_tiles
            chunk = all_tiles[entry.tile_start : entry.tile_end]
            matrices[entry.name] = (
                chunk.view(rt, ct, TILE, TILE)
                .permute(0, 2, 1, 3)
                .reshape(entry.rows, entry.columns)
            )
        return flatten_weights(self.shape, matrices)


# Words of the page that `step_settings` fills.
SETTINGS = 16


def step_settings(
    config: OptimizerConfig, *, step: int, rate: float, max_norm: float, keep: float
) -> torch.Tensor:
    """Returns the numbers of one step as the bits of FP32, `[1, 1, 1, SETTINGS]`."""
    b1, b2 = config.beta1, config.beta2
    keep = min(keep, step / (step + 10.0))
    numbers = [
        max_norm,
        b1,
        1.0 - b1,
        b2,
        1.0 - b2,
        1.0 / (1.0 - b1**step),
        1.0 / (1.0 - b2**step),
        config.epsilon,
        1.0 - rate * config.weight_decay,
        rate,
        keep,
        1.0 - keep,
    ]
    page = torch.zeros(1, 1, 1, SETTINGS, dtype=torch.float32)
    page[..., : len(numbers)] = torch.tensor(numbers, dtype=torch.float32)
    return page.view(torch.int32)


def adamw_ema_step(
    layout: StateLayout,
    *,
    p: ttnn.Tensor,
    m: ttnn.Tensor,
    v: ttnn.Tensor,
    avg: ttnn.Tensor,
    stacked_grads: Sequence[ttnn.Tensor],
    weights_bf16: Mapping[str, ttnn.Tensor],
    norm_sq: ttnn.Tensor,
    settings: ttnn.Tensor,
) -> None:
    """Runs one fused FP32 AdamW + EMA + BF16 working-weight refresh over all parameters in one op.

    The kernels read the numbers of the step from `settings`, as `step_settings` lists them, and
    clip by the squared norm in the first element of `norm_sq`. A trace can therefore replay the
    op. A norm that is not finite changes nothing.
    """
    assert len(stacked_grads) == len(layout.groups)
    mesh = p.device()
    where = all_cores(mesh)
    runtime = per_core(mesh, layout.total_tiles)

    reader_common = [
        int(p.buffer_address()),
        int(m.buffer_address()),
        int(v.buffer_address()),
        int(avg.buffer_address()),
        int(settings.buffer_address()),
        int(norm_sq.buffer_address()),
    ]
    for group, grad in zip(layout.groups, stacked_grads, strict=True):
        reader_common.extend([group.tile_end, int(grad.buffer_address())])

    ordered_bf16 = [weights_bf16[entry.name] for entry in layout.entries]
    writer_common = [
        int(p.buffer_address()),
        int(m.buffer_address()),
        int(v.buffer_address()),
        int(avg.buffer_address()),
    ]
    for entry, tensor in zip(layout.entries, ordered_bf16, strict=True):
        writer_common.extend([entry.tile_end, int(tensor.buffer_address())])

    grad_dtype = stacked_grads[0].dtype
    exact_cbs = (0, 1, 2, 3, 4) if grad_dtype == FP32 else (0, 2, 3, 4)

    program = ttnn.ProgramDescriptor(
        kernels=[
            kernel(
                "adamw_ema_reader.cpp",
                where,
                READER,
                accessors(p, stacked_grads[0], settings, norm_sq),
                common=reader_common,
                runtime=runtime,
            ),
            kernel(
                "adamw_ema_writer.cpp",
                where,
                WRITER,
                accessors(p, ordered_bf16[0]),
                common=writer_common,
                runtime=runtime,
            ),
            kernel(
                "adamw_ema_compute.cpp",
                where,
                compute(full_sync=True, exact=exact_cbs),
                (),
                runtime=runtime,
            ),
        ],
        semaphores=[],
        cbs=buffers(
            where,
            {
                0: (FP32, 2),
                1: (grad_dtype, 2),
                2: (FP32, 2),
                3: (FP32, 2),
                4: (FP32, 2),
                5: (BF16, 1),
                6: (FP32, 1),
                16: (FP32, 2),
                17: (FP32, 2),
                18: (FP32, 2),
                19: (FP32, 2),
                20: (BF16, 2),
            },
        ),
    )
    tensors = [p, m, v, avg, *stacked_grads, *ordered_bf16, norm_sq, settings]
    ttnn.generic_op(tensors, program)


def state_to_bf16(
    layout: StateLayout,
    source_fp32: ttnn.Tensor,
    weights_bf16: Mapping[str, ttnn.Tensor],
) -> None:
    """Copies flat FP32 state (`p` or `avg`) into all 27 BF16 working-weight tensors on device."""
    mesh = source_fp32.device()
    where = all_cores(mesh)
    runtime = per_core(mesh, layout.total_tiles)
    ordered_bf16 = [weights_bf16[entry.name] for entry in layout.entries]

    writer_common: list[int] = []
    for entry, tensor in zip(layout.entries, ordered_bf16, strict=True):
        writer_common.extend([entry.tile_end, int(tensor.buffer_address())])

    program = ttnn.ProgramDescriptor(
        kernels=[
            kernel(
                "state_to_bf16_reader.cpp",
                where,
                READER,
                accessors(source_fp32),
                common=[int(source_fp32.buffer_address())],
                runtime=runtime,
            ),
            kernel(
                "state_to_bf16_writer.cpp",
                where,
                WRITER,
                accessors(ordered_bf16[0]),
                common=writer_common,
                runtime=runtime,
            ),
            kernel(
                "state_to_bf16_compute.cpp",
                where,
                compute(full_sync=True, exact=(0,)),
                (),
                runtime=runtime,
            ),
        ],
        semaphores=[],
        cbs=buffers(where, {0: (FP32, 2), 16: (BF16, 2)}),
    )
    ttnn.generic_op([source_fp32, *ordered_bf16], program)
