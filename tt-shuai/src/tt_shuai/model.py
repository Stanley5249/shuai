"""TT-native Shuai transformer with on-device multi-chip reduction, clipping, AdamW, and EMA."""

import math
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
    first,
    flight_scope,
    free,
    mapper,
    upload,
)
from tt_shuai.ops.attention import attn_bwd, attn_fwd
from tt_shuai.ops.norm import rms_norm_bwd, rms_norm_fwd
from tt_shuai.ops.optimizer import StateLayout, adamw_ema_step, state_to_bf16
from tt_shuai.ops.outer import outer_product
from tt_shuai.reference import OptimizerConfig
from tt_shuai.shape import INPUTS, OUTPUTS, TOKENS, Shape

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
        if with_optimizer:
            zeros = torch.zeros(state_shape, dtype=torch.float32)
            self.p = upload(mesh, zeros, dtype=FP32)
            self.avg = upload(mesh, zeros, dtype=FP32)
            self.m = upload(mesh, zeros, dtype=FP32)
            self.v = upload(mesh, zeros, dtype=FP32)

    def release(self) -> None:
        """Releases all device buffers and collective semaphores."""
        self.gather.release()
        free(*self.weights.values(), self.p, self.avg, self.m, self.v)
        self.weights.clear()
        self.p = self.avg = self.m = self.v = None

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
        partial = target.with_suffix(target.suffix + ".partial")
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

    def back(self, grad: ttnn.Tensor, name: str) -> ttnn.Tensor:
        return ttnn.experimental.minimal_matmul(
            grad,
            ttnn.transpose(self.weights[name], -2, -1),
            dtype=BF16,
            compute_kernel_config=BACK,
        )

    def place(self, inputs: ttnn.Tensor) -> ttnn.Tensor:
        width, rows = self.shape.width, int(inputs.shape[2])
        x = ttnn.reshape(
            self.linear(inputs, "embed", BF16), (rows // TOKENS, 1, TOKENS, width)
        )
        return ttnn.reshape(ttnn.add(x, self.weights["place"]), (1, 1, rows, width))

    def answer(self, inputs: ttnn.Tensor) -> ttnn.Tensor:
        """Inference forward pass for `[1, 1, boards * TOKENS, INPUTS]` without tape."""
        with flight_scope("answer"):
            x = self.place(inputs)
            normal, _, _ = rms_norm_fwd(x, out_dtype=BFP8, emit_scale=False)
            for layer in range(self.shape.layers):
                with flight_scope(f"layer.{layer}"):
                    qkv = self.linear(normal, f"{layer}.attend")
                    read = attn_fwd(qkv, heads=self.shape.heads, out_dtype=BFP8)
                    join_out = self.linear(read, f"{layer}.join")
                    normal, x_next, _ = rms_norm_fwd(
                        x, residual=join_out, out_dtype=BFP8, emit_scale=False
                    )
                    assert x_next is not None
                    x = x_next
                    active = self.linear(normal, f"{layer}.widen", activation=RELU)
                    narrow_out = self.linear(active, f"{layer}.narrow")
                    normal, x_next, _ = rms_norm_fwd(
                        x, residual=narrow_out, out_dtype=BFP8, emit_scale=False
                    )
                    assert x_next is not None
                    x = x_next
            return self.linear(normal, "answer", BF16, config=SUM)

    def forward(self, inputs: ttnn.Tensor, tape: list[Any]) -> ttnn.Tensor:
        """Training forward pass saving activations onto `tape`."""
        with flight_scope("forward"):
            x = self.place(inputs)
            normal, _, scale = rms_norm_fwd(x, out_dtype=BFP8, emit_scale=True)
            assert scale is not None
            for layer in range(self.shape.layers):
                with flight_scope(f"fwd.layer.{layer}"):
                    qkv = self.linear(normal, f"{layer}.attend")
                    read = attn_fwd(qkv, heads=self.shape.heads, out_dtype=BFP8)
                    join_out = self.linear(read, f"{layer}.join")
                    normal2, x_next, scale2 = rms_norm_fwd(
                        x, residual=join_out, out_dtype=BFP8, emit_scale=True
                    )
                    assert x_next is not None
                    assert scale2 is not None
                    x = x_next
                    active = self.linear(normal2, f"{layer}.widen", activation=RELU)
                    narrow_out = self.linear(active, f"{layer}.narrow")
                    tape.append((normal, scale, qkv, read, normal2, scale2, active))
                    normal, x_next, scale = rms_norm_fwd(
                        x, residual=narrow_out, out_dtype=BFP8, emit_scale=True
                    )
                    assert x_next is not None
                    assert scale is not None
                    x = x_next
            tape.append((inputs, normal, scale))
            return self.linear(normal, "answer", BF16, config=SUM)

    def outer(self, x: ttnn.Tensor, grad: ttnn.Tensor) -> ttnn.Tensor:
        """Computes `x^T @ grad` via L1-resident K-split Metalium kernel + reduction."""
        return outer_product(x, grad, out_dtype=BF16)

    def backward(self, tape: list[Any], grad: ttnn.Tensor) -> dict[str, ttnn.Tensor]:
        """Returns local per-chip gradients `{name: [1, 1, rows, cols]}`."""
        width, heads = self.shape.width, self.shape.heads
        rows = int(grad.shape[2])
        boards = rows // TOKENS
        grads: dict[str, ttnn.Tensor] = {}
        with flight_scope("backward"):
            inputs, normal, scale = tape.pop()
            grads["answer"] = self.outer(normal, grad)
            g = rms_norm_bwd(normal, scale, self.back(grad, "answer"))
            for layer in reversed(range(self.shape.layers)):
                with flight_scope(f"bwd.layer.{layer}"):
                    normal, scale, qkv, read, normal2, scale2, active = tape.pop()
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
            grads["embed"] = self.outer(inputs, g)
            g = ttnn.reshape(g, (boards, 1, TOKENS, width))
            grads["place"] = ttnn.sum(g, dim=0, keepdim=True, compute_kernel_config=SUM)
        return grads

    def reduce_and_norm(
        self, grads: dict[str, ttnn.Tensor]
    ) -> tuple[list[ttnn.Tensor], ttnn.Tensor]:
        """Stacks grads by width, sums across chips via `all_gather_async`, and computes L2 norm^2."""
        stacked_reduced: list[ttnn.Tensor] = []
        norm_sq: ttnn.Tensor | None = None
        with flight_scope("reduce_and_norm"):
            for group in self.layout.groups:
                parts = [grads[name] for name in group.names]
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
        """Reads 1-scalar `norm_sq`, clips, and runs fused on-device AdamW + EMA + BF16 refresh."""
        assert self.p is not None
        assert self.m is not None
        assert self.v is not None
        assert self.avg is not None

        norm_sq = float(first(norm_sq_tensor).float().reshape(-1)[0].item())
        norm = math.sqrt(norm_sq) if norm_sq >= 0.0 else float("nan")
        if not math.isfinite(norm):
            return norm

        before = ttnn.clone(self.p) if samples is not None else None
        cut = min(1.0, max_norm / max(norm, 1e-12))
        self.steps += 1
        eff_keep = self.keep if keep is None else keep
        with flight_scope("adamw_ema"):
            adamw_ema_step(
                self.layout,
                p=self.p,
                m=self.m,
                v=self.v,
                avg=self.avg,
                stacked_grads=stacked_grads,
                weights_bf16=self.weights,
                config=self.optimizer_config,
                step=self.steps,
                rate=rate,
                cut=cut,
                keep=eff_keep,
                export_avg=False,
            )
        if samples is not None and before is not None:
            with flight_scope("matrix_statistics"):
                samples.extend(
                    matrix_statistics(self.layout, stacked_grads, before, self.p, SUM)
                )
        self._using_average = False
        return norm


__all__ = ["INPUTS", "OUTPUTS", "TOKENS", "ShuaiModel"]
