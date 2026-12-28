"""TT-native Shuai transformer with on-device multi-chip reduction, clipping, AdamW, and EMA."""

from collections.abc import Callable, Sequence
import math
import os
from pathlib import Path
from typing import Any

from safetensors import safe_open
from safetensors.torch import save_file
import torch
import ttnn

from tt_shuai.diagnostics import Sample, matrix_statistics
from tt_shuai.mesh import (
    BF16,
    BFP8,
    DRAM,
    FP32,
    MeshGather,
    allocate,
    beside,
    first,
    flight_scope,
    free,
    mapper,
    row_shards,
    upload,
)
from tt_shuai.ops.attention import attn_bwd, attn_fwd
from tt_shuai.ops.norm import rms_norm_bwd, rms_norm_fwd
from tt_shuai.ops.optimizer import (
    SETTINGS,
    StateLayout,
    adamw_ema_step,
    state_to_bf16,
    step_settings,
)
from tt_shuai.ops.outer import outer_product
from tt_shuai.reference import OptimizerConfig
from tt_shuai.shape import INPUTS, OUTPUTS, TILE, TOKENS, Shape

KERNEL = ttnn.WormholeComputeKernelConfig(
    math_fidelity=ttnn.MathFidelity.HiFi2,
    math_approx_mode=True,
    fp32_dest_acc_en=False,
    packer_l1_acc=True,
)
BACK = ttnn.WormholeComputeKernelConfig(
    math_fidelity=ttnn.MathFidelity.HiFi2,
    math_approx_mode=False,
    fp32_dest_acc_en=True,
    packer_l1_acc=True,
)
SUM = ttnn.WormholeComputeKernelConfig(
    math_fidelity=ttnn.MathFidelity.HiFi3,
    math_approx_mode=False,
    fp32_dest_acc_en=True,
    packer_l1_acc=True,
)
RELU = ttnn.UnaryWithParam(ttnn.UnaryOpType.RELU)
IS_POSITIVE = ttnn.UnaryWithParam(ttnn.UnaryOpType.GTZ)


MINIMAL_CFG_CLS = getattr(ttnn, "MinimalMatmulConfig", None) or getattr(
    ttnn._ttnn.operations.experimental,  # noqa: SLF001
    "MinimalMatmulConfig",
    None,
)


def _build_shift6_matrices() -> tuple[torch.Tensor, torch.Tensor]:
    """Builds exact 0/1 64x64 lattice shift matrices `[1, 6, 64, 64]` for `[I, I, N, S, W, E]` and transposes."""
    side = 8
    fwd = torch.zeros(1, 6, TOKENS, TOKENS, dtype=torch.bfloat16)
    eye = torch.eye(TOKENS, dtype=torch.bfloat16)
    fwd[0, 0] = eye
    fwd[0, 1] = eye
    for r in range(side):
        for c in range(side):
            dst = r * side + c
            if r > 0:
                fwd[0, 2, dst, (r - 1) * side + c] = 1.0  # North
            if r + 1 < side:
                fwd[0, 3, dst, (r + 1) * side + c] = 1.0  # South
            if c > 0:
                fwd[0, 4, dst, r * side + (c - 1)] = 1.0  # West
            if c + 1 < side:
                fwd[0, 5, dst, r * side + (c + 1)] = 1.0  # East
    bwd = fwd.transpose(-2, -1).contiguous()
    return fwd, bwd


class ShuaiModel:
    """One Shuai network replicated across chips, with FP32 AdamW+EMA state resident on device."""

    def __init__(
        self,
        mesh: ttnn.MeshDevice,
        shape: Shape,
        *,
        keep: float = 0.995,
        optimizer_config: OptimizerConfig | None = None,
        with_optimizer: bool = True,
    ) -> None:
        self.mesh = mesh
        self.shape = shape
        self.chips = int(mesh.get_num_devices())
        self.grid = mesh.compute_with_storage_grid_size()
        self.scale = (shape.width // shape.heads) ** -0.5
        self.scaled = ttnn.UnaryWithParam(ttnn.UnaryOpType.MUL_UNARY_SFPU, self.scale)
        self.layout = StateLayout(shape)
        self.gather = MeshGather(mesh)
        self.keep = keep
        self.optimizer_config = optimizer_config or OptimizerConfig()
        self.steps = 0
        self.with_optimizer = with_optimizer
        self._using_average = False

        # Working BF16 matrices used by forward and backward matmuls.
        self.weights: dict[str, ttnn.Tensor] = {
            name: allocate((1, 1, rows, columns), BF16, mesh)
            for name, rows, columns in shape.matrices()
        }
        self._shift6_fwd: ttnn.Tensor | None = None
        self._shift6_bwd: ttnn.Tensor | None = None
        if shape.spatial:
            assert shape.hidden % (6 * TILE) == 0, (
                "GeoViT on TT requires hidden divisible by 6 * TILE (192)"
            )
            fwd_host, bwd_host = _build_shift6_matrices()
            self._shift6_fwd = upload(mesh, fwd_host, dtype=BF16)
            self._shift6_bwd = upload(mesh, bwd_host, dtype=BF16)
        self._wide_fwd_cfg = (
            MINIMAL_CFG_CLS(
                M_block_size=16,
                K_block_size=8,
                N_block_size=4,
                subblock_h=2,
                subblock_w=4,
                compute_with_storage_grid_size=self.grid,
            )
            if MINIMAL_CFG_CLS is not None
            else None
        )

        # Persistent FP32 master weights, EMA average, and AdamW moments (flat tile-aligned).
        state_shape = (1, 1, 32, self.layout.total_tiles * 32)
        self.p: ttnn.Tensor | None = None
        self.avg: ttnn.Tensor | None = None
        self.m: ttnn.Tensor | None = None
        self.v: ttnn.Tensor | None = None
        self.settings: ttnn.Tensor | None = None
        if with_optimizer:
            self.settings = allocate(
                (1, 1, 1, SETTINGS), ttnn.uint32, mesh, layout=ttnn.ROW_MAJOR_LAYOUT
            )
            zeros = torch.zeros(state_shape, dtype=torch.float32)
            self.p = upload(mesh, zeros, dtype=FP32)
            self.avg = upload(mesh, zeros, dtype=FP32)
            self.m = upload(mesh, zeros, dtype=FP32)
            self.v = upload(mesh, zeros, dtype=FP32)

    def release(self) -> None:
        """Releases all device buffers and collective semaphores."""
        self.gather.release()
        free(
            *self.weights.values(),
            self._shift6_fwd,
            self._shift6_bwd,
            self.p,
            self.avg,
            self.m,
            self.v,
            self.settings,
        )
        self.weights.clear()
        self._shift6_fwd = self._shift6_bwd = None
        self.p = self.avg = self.m = self.v = self.settings = None

    def _copy_flat_state(self, host_state: torch.Tensor, target: ttnn.Tensor) -> None:
        host = ttnn.from_torch(
            host_state.float().contiguous(),
            dtype=FP32,
            layout=ttnn.TILE_LAYOUT,
            mesh_mapper=mapper(self.mesh),
        )
        ttnn.copy_host_to_device_tensor(host, target)

    def load_weights(
        self,
        flat_weights: torch.Tensor,
        *,
        reset_optimizer: bool = False,
    ) -> None:
        """Uploads flat FP32 weights; optionally initializes optimizer state on device."""
        if self.with_optimizer:
            assert self.p is not None
            assert self.avg is not None
            assert self.m is not None
            assert self.v is not None
            packed = self.layout.pack_host(flat_weights)
            self._copy_flat_state(packed, self.p)
            if reset_optimizer:
                self._copy_flat_state(packed, self.avg)
                zeros = torch.zeros_like(packed)
                self._copy_flat_state(zeros, self.m)
                self._copy_flat_state(zeros, self.v)
                self.steps = 0
            state_to_bf16(self.layout, self.p, self.weights)
            self._using_average = False
            return

        # Inference-only path: upload directly to BF16 working matrices.
        start = 0
        for name, rows, columns in self.shape.matrices():
            matrix = flat_weights[start : start + rows * columns]
            start += rows * columns
            host = ttnn.from_torch(
                matrix.view(1, 1, rows, columns).to(torch.bfloat16).contiguous(),
                layout=ttnn.TILE_LAYOUT,
                mesh_mapper=mapper(self.mesh),
            )
            ttnn.copy_host_to_device_tensor(host, self.weights[name])

    def use_weights(self) -> None:
        """Switches active BF16 weights to FP32 training weights `p` on device (0 PCIe bytes)."""
        assert self.p is not None
        if self._using_average:
            state_to_bf16(self.layout, self.p, self.weights)
            self._using_average = False

    def use_average(self) -> None:
        """Switches active BF16 weights to FP32 EMA weights `avg` on device (0 PCIe bytes)."""
        assert self.avg is not None
        if not self._using_average:
            state_to_bf16(self.layout, self.avg, self.weights)
            self._using_average = True

    def read_weights(self) -> torch.Tensor:
        """Reads FP32 training weights `p` back to host in flat `shuai-net` order."""
        assert self.p is not None
        return self.layout.unpack_host(first(self.p))

    def read_average(self) -> torch.Tensor:
        """Reads FP32 EMA weights `avg` back to host in flat `shuai-net` order."""
        assert self.avg is not None
        return self.layout.unpack_host(first(self.avg))

    def read_moments(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Reads FP32 `(first, second)` optimizer moments back to host in flat order."""
        assert self.m is not None
        assert self.v is not None
        return (
            self.layout.unpack_host(first(self.m)),
            self.layout.unpack_host(first(self.v)),
        )

    def save_checkpoint(self, path: str | Path) -> None:
        """Atomically saves full FP32 weights, EMA, moments, and step counter."""
        assert self.p is not None
        assert self.avg is not None
        assert self.m is not None
        assert self.v is not None
        target = Path(path)
        partial = target.with_name(f"{target.name}.partial.{os.getpid()}")
        tensors = {
            "weights": self.read_weights().contiguous(),
            "average": self.read_average().contiguous(),
            "first": self.layout.unpack_host(first(self.m)).contiguous(),
            "second": self.layout.unpack_host(first(self.v)).contiguous(),
        }
        metadata = {
            "width": str(self.shape.width),
            "layers": str(self.shape.layers),
            "heads": str(self.shape.heads),
            "hidden": str(self.shape.hidden),
            "dynamics": str(self.shape.dynamics),
            "spatial": "1" if self.shape.spatial else "0",
            "steps": str(self.steps),
            "keep": repr(self.keep),
        }
        save_file(tensors, str(partial), metadata=metadata)
        partial.replace(target)

    def load_checkpoint(self, path: str | Path, *, use_average: bool = False) -> None:
        """Restores full FP32 weights, EMA, moments, and step counter onto the device."""
        assert self.p is not None
        assert self.avg is not None
        assert self.m is not None
        assert self.v is not None
        with safe_open(str(path), framework="pt", device="cpu") as handle:
            meta = handle.metadata() or {}
            loaded_shape = Shape(
                width=int(meta["width"]),
                layers=int(meta["layers"]),
                heads=int(meta["heads"]),
                hidden=int(meta["hidden"]),
                dynamics=int(meta.get("dynamics", 0)),
                spatial=int(meta.get("spatial", 0)) != 0,
            )
            if loaded_shape != self.shape:
                raise ValueError(
                    f"checkpoint shape {loaded_shape} does not match model shape {self.shape}"
                )
            self._copy_flat_state(
                self.layout.pack_host(handle.get_tensor("weights")), self.p
            )
            self._copy_flat_state(
                self.layout.pack_host(handle.get_tensor("average")), self.avg
            )
            self._copy_flat_state(
                self.layout.pack_host(handle.get_tensor("first")), self.m
            )
            self._copy_flat_state(
                self.layout.pack_host(handle.get_tensor("second")), self.v
            )
            self.steps = int(meta["steps"])
            self.keep = float(meta["keep"])
        source = self.avg if use_average else self.p
        state_to_bf16(self.layout, source, self.weights)
        self._using_average = use_average

    # ---- Forward & Backward ----

    def linear(
        self,
        x: ttnn.Tensor,
        name: str,
        dtype: Any = BFP8,
        activation: Any = None,
        *,
        config: Any = KERNEL,
    ) -> ttnn.Tensor:
        w = self.weights[name]
        if x.is_sharded():
            return self.sharded_matmul(x, w, dtype, config, activation)
        mm_cfg = (
            self._wide_fwd_cfg
            if (
                config is KERNEL
                and int(x.shape[2]) >= 4096
                and int(w.shape[2]) == 256
                and int(w.shape[3]) == 768
            )
            else None
        )
        return ttnn.experimental.minimal_matmul(
            x,
            w,
            dtype=dtype,
            compute_kernel_config=config,
            fused_activation=activation,
            config=mm_cfg,
        )

    def sharded_matmul(
        self,
        x: ttnn.Tensor,
        w: ttnn.Tensor,
        dtype: Any,
        config: Any,
        activation: Any = None,
    ) -> ttnn.Tensor:
        """Multiplies each core's rows by weights that one core sends to all others."""
        rows = int(x.padded_shape[2]) // TILE // (self.grid.x * self.grid.y)
        inner, columns = int(w.shape[2]) // TILE, int(w.shape[3]) // TILE
        most = 4 if config.fp32_dest_acc_en else 8
        wide = max(n for n in range(1, most + 1) if columns % n == 0)
        high = 2 if wide == columns and 2 * wide <= most and rows % 2 == 0 else 1
        # The FP32 sums of a wide output need a quarter of the rows at a time to fit in L1.
        block = rows // 4 if config.fp32_dest_acc_en and columns * rows > 128 else rows
        return ttnn.matmul(
            x,
            w,
            dtype=dtype,
            compute_kernel_config=config,
            memory_config=beside(x, columns * TILE),
            program_config=ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
                compute_with_storage_grid_size=self.grid,
                in0_block_w=inner,
                out_subblock_h=high,
                out_subblock_w=wide,
                out_block_h=block,
                out_block_w=columns,
                per_core_M=rows,
                per_core_N=columns,
                fuse_batch=True,
                fused_activation=activation,
                mcast_in0=False,
            ),
        )

    def back(self, grad: ttnn.Tensor, name: str) -> ttnn.Tensor:
        if grad.is_sharded():
            turned = ttnn.transpose(self.weights[name], -2, -1)
            return self.sharded_matmul(grad, turned, BF16, BACK)
        return ttnn.experimental.minimal_matmul(
            grad,
            ttnn.transpose(self.weights[name], -2, -1),
            dtype=BF16,
            compute_kernel_config=BACK,
        )

    def tiles(self, rows: ttnn.Tensor) -> ttnn.Tensor:
        """Tilizes row-major boards, into L1 when every core can hold its share."""
        count, columns = int(rows.shape[2]), int(rows.shape[3])
        share = 2 * TILE * self.grid.x * self.grid.y
        fits = self.shape.width <= 128 and count <= 8 * share
        where = (
            row_shards(self.mesh, count, columns)
            if fits and count % share == 0
            else DRAM
        )
        return ttnn.tilize(rows, use_multicore=True, memory_config=where)

    def enter(
        self, inputs: ttnn.Tensor, *, emit_scale: bool
    ) -> tuple[ttnn.Tensor, ttnn.Tensor, ttnn.Tensor | None]:
        """Embeds the inputs, adds the token places (for ViT) and normalizes the sum.

        Frees sharded inputs, because they take a third of L1.
        """
        if self.shape.spatial:
            x = self.linear(inputs, "embed", BF16)
            if inputs.is_sharded():
                free(inputs)
            normal, _, scale = rms_norm_fwd(x, out_dtype=BFP8, emit_scale=emit_scale)
            return normal, x, scale
        if inputs.is_sharded():
            embedded = self.linear(inputs, "embed", BF16)
            free(inputs)
            normal, x, scale = rms_norm_fwd(
                embedded,
                residual=self.weights["place"],
                out_dtype=BFP8,
                emit_scale=emit_scale,
            )
            assert x is not None
            free(embedded)
            return normal, x, scale
        x = self.place(inputs)
        normal, _, scale = rms_norm_fwd(x, out_dtype=BFP8, emit_scale=emit_scale)
        return normal, x, scale

    def _shift5(
        self,
        x: ttnn.Tensor,
        *,
        transpose: bool,
        out_dtype: Any,
    ) -> ttnn.Tensor:
        """Applies 2D 5-point orthogonal shift `[I, I, N, S, W, E]` (or transpose) in one batched matmul."""
        in_l1 = x.is_sharded()
        rows = int(x.shape[2])
        hidden = int(x.shape[3])
        boards = rows // TOKENS
        g = hidden // 6
        x_dram = ttnn.to_memory_config(x, DRAM) if in_l1 else x
        x_4d = ttnn.reshape(x_dram, (boards, 1, TOKENS, hidden))
        x_t = ttnn.transpose(x_4d, -2, -1)
        if in_l1:
            free(x_dram)
        x_6 = ttnn.reshape(x_t, (boards, 6, g, TOKENS))
        # `(S @ X)^T = X^T @ S^T` -> right-multiply by transposed shift table across all 6 groups at once.
        mat_t = self._shift6_fwd if transpose else self._shift6_bwd
        assert mat_t is not None
        y_6 = ttnn.matmul(
            x_6,
            mat_t,
            dtype=out_dtype,
            compute_kernel_config=BACK if transpose else KERNEL,
            memory_config=DRAM,
        )
        free(x_6, x_t)
        y_t = ttnn.reshape(y_6, (boards, 1, hidden, TOKENS))
        y_4d = ttnn.transpose(y_t, -2, -1)
        free(y_t, y_6)
        out = ttnn.reshape(y_4d, (1, 1, rows, hidden))
        if in_l1:
            out_l1 = ttnn.to_memory_config(out, row_shards(self.mesh, rows, hidden))
            free(out, y_4d)
            return out_l1
        return out

    def place(self, inputs: ttnn.Tensor) -> ttnn.Tensor:
        width, rows = self.shape.width, int(inputs.shape[2])
        x = ttnn.reshape(
            self.linear(inputs, "embed", BF16), (rows // TOKENS, 1, TOKENS, width)
        )
        return ttnn.reshape(ttnn.add(x, self.weights["place"]), (1, 1, rows, width))

    def answer(self, inputs: ttnn.Tensor) -> ttnn.Tensor:
        """Inference forward pass for `[1, 1, boards * TOKENS, INPUTS]` without tape."""
        with flight_scope("answer"):
            return self._layers(inputs, None)

    def forward(self, inputs: ttnn.Tensor, tape: list[Any]) -> ttnn.Tensor:
        """Training forward pass saving activations onto `tape`."""
        with flight_scope("forward"):
            return self._layers(inputs, tape)

    def _layers(self, inputs: ttnn.Tensor, tape: list[Any] | None) -> ttnn.Tensor:
        """Runs the network and frees each activation after its last reader.

        L1 cannot hold the tape of a whole batch. A sharded pass keeps it in DRAM without `qkv`
        and `active`, which cost less to compute again than to move twice.
        """
        keeps = tape is not None
        in_l1 = inputs.is_sharded()

        def keep(*tensors: ttnn.Tensor | None) -> tuple[ttnn.Tensor | None, ...]:
            if not in_l1:
                return tensors
            return tuple(t and ttnn.to_memory_config(t, DRAM) for t in tensors)

        def drop(*tensors: ttnn.Tensor | None) -> None:
            if in_l1 or not keeps:
                free(*tensors)

        normal, x, scale = self.enter(inputs, emit_scale=keeps)
        normal, scale = self._stack(normal, x, scale, range(self.shape.layers), tape)
        out = self.linear(normal, "answer", BF16, config=SUM)
        if tape is not None:
            tape.append((None if in_l1 else inputs, *keep(normal, scale)))
        drop(normal, scale)
        return out

    def _stack(
        self,
        normal: ttnn.Tensor,
        x: ttnn.Tensor,
        scale: ttnn.Tensor | None,
        layers: range,
        tape: list[Any] | None,
    ) -> tuple[ttnn.Tensor, ttnn.Tensor | None]:
        """Runs some layers on `x` and returns it normalized, with its scale. Frees its arguments."""
        keeps = tape is not None
        in_l1 = x.is_sharded()

        def keep(*tensors: ttnn.Tensor | None) -> tuple[ttnn.Tensor | None, ...]:
            if not in_l1:
                return tensors
            return tuple(t and ttnn.to_memory_config(t, DRAM) for t in tensors)

        def drop(*tensors: ttnn.Tensor | None) -> None:
            if in_l1 or not keeps:
                free(*tensors)

        for layer in layers:
            with flight_scope(f"layer.{layer}"):
                qkv = self.linear(normal, f"{layer}.attend")
                read = attn_fwd(qkv, heads=self.shape.heads, out_dtype=BFP8)
                row = [*keep(normal, scale), None if in_l1 else qkv] if keeps else []
                drop(normal, scale, qkv)
                join_out = self.linear(read, f"{layer}.join")
                row += keep(read) if keeps else ()
                drop(read)
                normal, x_next, scale = rms_norm_fwd(
                    x, residual=join_out, out_dtype=BFP8, emit_scale=keeps
                )
                assert x_next is not None
                free(x, join_out)
                x = x_next
                active = self.linear(normal, f"{layer}.widen", activation=RELU)
                row += (
                    [*keep(normal, scale), None if in_l1 else active] if keeps else ()
                )
                drop(normal, scale)
                if self.shape.spatial:
                    shifted = self._shift5(active, transpose=False, out_dtype=BFP8)
                    drop(active)
                    narrow_out = self.linear(shifted, f"{layer}.narrow")
                    free(shifted)
                else:
                    narrow_out = self.linear(active, f"{layer}.narrow")
                    drop(active)
                if tape is not None:
                    tape.append(tuple(row))
                normal, x_next, scale = rms_norm_fwd(
                    x, residual=narrow_out, out_dtype=BFP8, emit_scale=keeps
                )
                assert x_next is not None
                free(x, narrow_out)
                x = x_next
        free(x)
        return normal, scale

    def represent(self, inputs: ttnn.Tensor) -> ttnn.Tensor:
        """Returns the latent position of `inputs`, in DRAM and without a tape."""
        with flight_scope("represent"):
            normal, x, _ = self.enter(inputs, emit_scale=False)
            normal, _ = self._stack(normal, x, None, range(self.shape.layers), None)
            goal = ttnn.to_memory_config(normal, DRAM)
            free(normal)
            return goal

    def imagine(
        self,
        inputs: ttnn.Tensor,
        actions: Callable[[int], ttnn.Tensor],
        steps: int,
        tape: list[Any],
    ) -> list[ttnn.Tensor]:
        """Follows recorded moves from the latent position of `inputs` without new observations.

        Returns the foresight of the first position, then the answers and foresight of each
        position after it. Every step normalizes the last latent plus the embedded moves.
        """
        assert inputs.is_sharded()
        outs = []
        normal, x, scale = self.enter(inputs, emit_scale=True)
        first_layer = self.shape.layers
        normal, scale = self._stack(normal, x, scale, range(first_layer), tape)

        def look(*names: str) -> None:
            for name in names:
                out = self.linear(normal, name, BF16, config=SUM)
                outs.append(ttnn.untilize(out, use_multicore=True, memory_config=DRAM))
                free(out)

        look("foresee")
        for step in range(steps):
            with flight_scope(f"imagine.{step}"):
                tape.append(
                    tuple(ttnn.to_memory_config(t, DRAM) for t in (normal, scale))
                )
                free(scale)
                moves = actions(step)
                embedded = self.linear(moves, "act", BF16)
                free(moves)
                last = normal
                normal, x, scale = rms_norm_fwd(
                    embedded, residual=last, out_dtype=BFP8, emit_scale=True
                )
                free(embedded, last)
                layers = range(first_layer, first_layer + self.shape.dynamics)
                normal, scale = self._stack(normal, x, scale, layers, tape)
                look("answer", "foresee")
        tape.append(tuple(ttnn.to_memory_config(t, DRAM) for t in (normal, scale)))
        free(normal, scale)
        return outs

    def imagine_backward(
        self,
        tape: list[Any],
        slopes: list[ttnn.Tensor],
        load_inputs: Callable[[], ttnn.Tensor],
        actions: Callable[[int], ttnn.Tensor],
        *,
        goals: Sequence[ttnn.Tensor] = (),
        pull: float = 0.0,
    ) -> dict[str, ttnn.Tensor]:
        """Returns the gradients of `imagine` for row-major slopes in the order of its outputs.

        `goals` are the latent positions that the steps should reach. Each board loses `pull`
        times half its mean squared distance from them.
        """
        rows = int(slopes[0].shape[2])
        grads: dict[str, ttnn.Tensor] = {}
        steps = len(slopes) // 2
        first_layer = self.shape.layers
        later: ttnn.Tensor | None = None

        def load(tensor: ttnn.Tensor) -> ttnn.Tensor:
            columns = int(tensor.padded_shape[-1])
            return ttnn.to_memory_config(tensor, row_shards(self.mesh, rows, columns))

        with flight_scope("imagine_backward"):
            for step in reversed(range(steps + 1)):
                normal, scale = map(load, tape.pop())
                names = ("answer", "foresee") if step else ("foresee",)
                total = later
                for name in names:
                    place = 0 if step == 0 else 2 * step - (name == "answer")
                    slope = self.tiles(slopes[place])
                    self._learn(grads, name, normal, slope)
                    back = self.back(slope, name)
                    free(slope)
                    if total is None:
                        total = back
                    else:
                        both = ttnn.add(total, back, memory_config=back.memory_config())
                        free(total, back)
                        total = both
                assert total is not None
                if goals and step:
                    goal = load(goals[step - 1])
                    away = ttnn.subtract(
                        normal, goal, memory_config=normal.memory_config()
                    )
                    free(goal)
                    share = pull / (TOKENS * self.shape.width)
                    pulled = ttnn.multiply(
                        away, share, memory_config=normal.memory_config()
                    )
                    free(away)
                    both = ttnn.add(total, pulled, memory_config=normal.memory_config())
                    free(total, pulled)
                    total = both
                g = rms_norm_bwd(normal, scale, total)
                free(normal, scale, total)
                g = ttnn.move(g)
                if step == 0:
                    g = self._unstack(tape, g, range(first_layer), grads)
                    self._leave(grads, g, load_inputs)
                else:
                    layers = range(first_layer, first_layer + self.shape.dynamics)
                    g = self._unstack(tape, g, layers, grads)
                    moves = actions(step - 1)
                    self._learn(grads, "act", moves, g)
                    free(moves)
                    # The gradient of early steps would otherwise grow with every later one.
                    later = ttnn.multiply(g, 0.5, memory_config=g.memory_config())
                    free(g)
        return grads

    def _learn(
        self,
        grads: dict[str, ttnn.Tensor],
        name: str,
        x: ttnn.Tensor,
        slope: ttnn.Tensor,
    ) -> None:
        """Adds the gradient of a matrix, which several steps may share."""
        grad = self.outer(x, slope)
        if name in grads:
            total = ttnn.add(grads[name], grad)
            free(grads[name], grad)
            grad = total
        grads[name] = grad

    def outer(self, x: ttnn.Tensor, grad: ttnn.Tensor) -> ttnn.Tensor:
        """Computes `x^T @ grad` with the rows split over the cores."""
        return outer_product(x, grad, out_dtype=BF16)

    def backward(
        self,
        tape: list[Any],
        grad: ttnn.Tensor,
        load_inputs: Callable[[], ttnn.Tensor] | None = None,
    ) -> dict[str, ttnn.Tensor]:
        """Returns local per-chip gradients `{name: [1, 1, rows, cols]}`.

        A sharded `grad` is freed and needs `load_inputs`, because L1 cannot keep the inputs.
        """
        if grad.is_sharded():
            assert load_inputs is not None
            return self._backward_l1(tape, grad, load_inputs)
        width, heads = self.shape.width, self.shape.heads
        rows = int(grad.shape[2])
        boards = rows // TOKENS
        grads: dict[str, ttnn.Tensor] = {}
        with flight_scope("backward"):
            tiles, normal, scale = tape.pop()
            grads["answer"] = self.outer(normal, grad)
            g = rms_norm_bwd(normal, scale, self.back(grad, "answer"))
            for layer in reversed(range(self.shape.layers)):
                with flight_scope(f"bwd.layer.{layer}"):
                    normal, scale, qkv, read, normal2, scale2, active = tape.pop()
                    if self.shape.spatial:
                        shifted = self._shift5(active, transpose=False, out_dtype=BFP8)
                        grads[f"{layer}.narrow"] = self.outer(shifted, g)
                        free(shifted)
                        g_shifted = self.back(g, f"{layer}.narrow")
                        g_active = self._shift5(
                            g_shifted, transpose=True, out_dtype=BF16
                        )
                        free(g_shifted)
                    else:
                        grads[f"{layer}.narrow"] = self.outer(active, g)
                        g_active = self.back(g, f"{layer}.narrow")
                    g_wide = ttnn.multiply(
                        g_active,
                        active,
                        dtype=BFP8,
                        input_tensor_b_activations=[IS_POSITIVE],
                    )
                    grads[f"{layer}.widen"] = self.outer(normal2, g_wide)
                    g = rms_norm_bwd(
                        normal2, scale2, self.back(g_wide, f"{layer}.widen"), residual=g
                    )

                    grads[f"{layer}.join"] = self.outer(read, g)
                    g_read = self.back(g, f"{layer}.join")
                    g_mixed = attn_bwd(qkv, g_read, heads=heads, out_dtype=BFP8)
                    grads[f"{layer}.attend"] = self.outer(normal, g_mixed)
                    g = rms_norm_bwd(
                        normal, scale, self.back(g_mixed, f"{layer}.attend"), residual=g
                    )
            grads["embed"] = self.outer(tiles, g)
            if not self.shape.spatial:
                g = ttnn.reshape(g, (boards, 1, TOKENS, width))
                grads["place"] = ttnn.sum(
                    g, dim=0, keepdim=True, compute_kernel_config=SUM
                )
        return grads

    def _backward_l1(
        self,
        tape: list[Any],
        grad: ttnn.Tensor,
        load_inputs: Callable[[], ttnn.Tensor],
    ) -> dict[str, ttnn.Tensor]:
        grads: dict[str, ttnn.Tensor] = {}
        with flight_scope("backward"):
            _, normal, scale = tape.pop()
            rows = int(grad.shape[2])
            normal, scale = (
                ttnn.to_memory_config(
                    t, row_shards(self.mesh, rows, int(t.padded_shape[-1]))
                )
                for t in (normal, scale)
            )
            self._learn(grads, "answer", normal, grad)
            back = self.back(grad, "answer")
            free(grad)
            g = rms_norm_bwd(normal, scale, back)
            free(normal, scale, back)
            g = self._unstack(tape, ttnn.move(g), range(self.shape.layers), grads)
            self._leave(grads, g, load_inputs)
        return grads

    def _leave(
        self,
        grads: dict[str, ttnn.Tensor],
        g: ttnn.Tensor,
        load_inputs: Callable[[], ttnn.Tensor],
    ) -> None:
        """Learns the matrices before the first layer and frees `g`."""
        tiles = load_inputs()
        grads["embed"] = self.outer(tiles, g)
        free(tiles)
        if self.shape.spatial:
            free(g)
            return
        rows, width = int(g.shape[2]), self.shape.width
        by_board = ttnn.reshape(
            ttnn.to_memory_config(g, DRAM), (rows // TOKENS, 1, TOKENS, width)
        )
        free(g)
        grads["place"] = ttnn.sum(
            by_board, dim=0, keepdim=True, compute_kernel_config=SUM
        )

    def _unstack(
        self,
        tape: list[Any],
        g: ttnn.Tensor,
        layers: range,
        grads: dict[str, ttnn.Tensor],
    ) -> ttnn.Tensor:
        """Takes a sharded gradient back through some layers. Frees `g`."""
        heads = self.shape.heads
        rows = int(g.shape[2])

        def load(tensor: ttnn.Tensor) -> ttnn.Tensor:
            columns = int(tensor.padded_shape[-1])
            return ttnn.to_memory_config(tensor, row_shards(self.mesh, rows, columns))

        def learn(name: str, x: ttnn.Tensor, slope: ttnn.Tensor) -> ttnn.Tensor:
            self._learn(grads, name, x, slope)
            return self.back(slope, name)

        def normalize(
            normal: ttnn.Tensor,
            scale: ttnn.Tensor,
            slope: ttnn.Tensor,
            residual: ttnn.Tensor | None = None,
        ) -> ttnn.Tensor:
            out = rms_norm_bwd(normal, scale, slope, residual=residual)
            free(normal, scale, slope, residual)
            # The gradient outlives the next buffers, so it must not split the free space.
            return ttnn.move(out)

        for layer in reversed(layers):
            with flight_scope(f"bwd.layer.{layer}"):
                normal, scale, _, read, normal2, scale2, _ = tape.pop()
                normal2 = load(normal2)
                active = self.linear(normal2, f"{layer}.widen", activation=RELU)
                if self.shape.spatial:
                    shifted = self._shift5(active, transpose=False, out_dtype=BFP8)
                    back_shifted = learn(f"{layer}.narrow", shifted, g)
                    free(shifted)
                    back = self._shift5(back_shifted, transpose=True, out_dtype=BF16)
                    free(back_shifted)
                else:
                    back = learn(f"{layer}.narrow", active, g)
                wide = ttnn.multiply(
                    back,
                    active,
                    dtype=BFP8,
                    input_tensor_b_activations=[IS_POSITIVE],
                )
                free(back, active)
                back = learn(f"{layer}.widen", normal2, wide)
                free(wide)
                g = normalize(normal2, load(scale2), back, g)

                read = load(read)
                back = learn(f"{layer}.join", read, g)
                free(read)
                normal = load(normal)
                qkv = self.linear(normal, f"{layer}.attend")
                mixed = attn_bwd(qkv, back, heads=heads, out_dtype=BFP8)
                free(qkv, back)
                back = learn(f"{layer}.attend", normal, mixed)
                free(mixed)
                g = normalize(normal, load(scale), back, g)
        return g

    def reduce_and_norm(
        self, *halves: dict[str, ttnn.Tensor]
    ) -> tuple[list[ttnn.Tensor], ttnn.Tensor]:
        """Stacks grads by width, adds the parts of a batch, sums across chips via `all_gather_async`, and computes L2 norm^2."""
        stacked_reduced: list[ttnn.Tensor] = []
        norm_sq: ttnn.Tensor | None = None
        with flight_scope("reduce_and_norm"):
            for group in self.layout.groups:
                parts = []
                for name in group.names:
                    # The imagined part of a batch alone reaches the dynamics.
                    shares = [grads[name] for grads in halves if name in grads]
                    total = shares[0]
                    for other in shares[1:]:
                        total = ttnn.add(total, other)
                    parts.append(total)
                stacked = (
                    parts[0]
                    if len(parts) == 1
                    else ttnn.concat(parts, dim=2, memory_config=DRAM)
                )
                if self.chips > 1:
                    both = self.gather(stacked, dim=0)
                    reduced = ttnn.sum(
                        both, dim=0, keepdim=True, compute_kernel_config=SUM
                    )
                else:
                    reduced = stacked
                stacked_reduced.append(reduced)
                sq = ttnn.sum(
                    ttnn.multiply(reduced, reduced, dtype=FP32),
                    compute_kernel_config=SUM,
                )
                norm_sq = sq if norm_sq is None else ttnn.add(norm_sq, sq)
        assert norm_sq is not None
        return stacked_reduced, norm_sq

    def send_settings(
        self,
        *,
        rate: float,
        max_norm: float,
        keep: float | None = None,
        queue: int = 0,
    ) -> None:
        """Counts a step and sends its numbers to the card for `apply`."""
        assert self.settings is not None
        self.steps += 1
        page = step_settings(
            self.optimizer_config,
            step=self.steps,
            rate=rate,
            max_norm=max_norm,
            keep=self.keep if keep is None else keep,
        )
        host = ttnn.from_torch(
            page,
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            mesh_mapper=mapper(self.mesh),
        )
        ttnn.copy_host_to_device_tensor(host, self.settings, cq_id=queue)
        self._using_average = False

    def apply(self, stacked_grads: list[ttnn.Tensor], norm_sq: ttnn.Tensor) -> None:
        """Clips, and runs AdamW, EMA and the BF16 refresh with the numbers on the card."""
        assert self.p is not None
        assert self.m is not None
        assert self.v is not None
        assert self.avg is not None
        assert self.settings is not None
        with flight_scope("adamw_ema"):
            adamw_ema_step(
                self.layout,
                p=self.p,
                m=self.m,
                v=self.v,
                avg=self.avg,
                stacked_grads=stacked_grads,
                weights_bf16=self.weights,
                norm_sq=norm_sq,
                settings=self.settings,
            )

    def optimizer_step(
        self,
        stacked_grads: list[ttnn.Tensor],
        norm_sq_tensor: ttnn.Tensor,
        *,
        rate: float,
        max_norm: float,
        keep: float | None = None,
        samples: list[Sample] | None = None,
    ) -> float:
        """Reads the norm, and updates the weights unless it is not finite."""
        assert self.p is not None
        norm_sq = float(first(norm_sq_tensor).float().reshape(-1)[0].item())
        norm = math.sqrt(norm_sq) if norm_sq >= 0.0 else float("nan")
        if not math.isfinite(norm):
            return norm

        before = ttnn.clone(self.p) if samples is not None else None
        self.send_settings(rate=rate, max_norm=max_norm, keep=keep)
        self.apply(stacked_grads, norm_sq_tensor)
        if samples is not None and before is not None:
            with flight_scope("matrix_statistics"):
                samples.extend(
                    matrix_statistics(self.layout, stacked_grads, before, self.p, SUM)
                )
        return norm


__all__ = ["INPUTS", "OUTPUTS", "TOKENS", "ShuaiModel"]
