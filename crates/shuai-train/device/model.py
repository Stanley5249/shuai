"""The Shuai network on a Tenstorrent mesh: a forward and a backward pass from plain TTNN ops.

`crates/shuai-net` defines the network. This file only computes with it. The loss and the
optimizer stay on the host, so the device never needs more than BF16.
"""

import dataclasses
import math

import torch
import ttnn

TOKENS = 64
INPUTS = 320
OUTPUTS = 96
EPSILON = 1e-6

KERNEL = ttnn.WormholeComputeKernelConfig(
    math_fidelity=ttnn.MathFidelity.HiFi2,
    math_approx_mode=True,
    fp32_dest_acc_en=False,
    packer_l1_acc=True,
)
# The 16-bit registers of `KERNEL` round all tokens the same way. Summed over a batch, that
# error reached 30% of a gradient whose tokens mostly cancel out.
BACK = ttnn.WormholeComputeKernelConfig(
    math_fidelity=ttnn.MathFidelity.HiFi2,
    math_approx_mode=True,
    fp32_dest_acc_en=True,
    packer_l1_acc=True,
)
SUM = ttnn.WormholeComputeKernelConfig(
    math_fidelity=ttnn.MathFidelity.HiFi3,
    math_approx_mode=False,
    fp32_dest_acc_en=True,
    packer_l1_acc=True,
)
BF16, BFP8 = ttnn.bfloat16, ttnn.bfloat8_b


@dataclasses.dataclass(frozen=True)
class Shape:
    width: int
    layers: int
    heads: int
    hidden: int

    def matrices(self) -> list[tuple[str, int, int]]:
        """Names, rows and columns, in the order that `Shape::matrices` of `shuai-net` has."""
        width, hidden = self.width, self.hidden
        layers = [
            (f"{layer}.{name}", rows, columns)
            for layer in range(self.layers)
            for name, rows, columns in (
                ("attend", width, 3 * width),
                ("join", width, width),
                ("widen", width, hidden),
                ("narrow", hidden, width),
            )
        ]
        return [
            ("embed", INPUTS, width),
            ("place", TOKENS, width),
            *layers,
            ("answer", width, OUTPUTS),
        ]


class Model:
    """One network on every chip of a mesh, for boards that the chips split evenly."""

    def __init__(self, mesh: ttnn.MeshDevice, shape: Shape):
        self.mesh, self.shape = mesh, shape
        self.grid = mesh.compute_with_storage_grid_size()
        self.cores = ttnn.CoreGrid(y=self.grid.y, x=self.grid.x)
        self.weights = {
            name: ttnn.allocate_tensor_on_device(
                ttnn.Shape((1, 1, rows, columns)), BF16, ttnn.TILE_LAYOUT, mesh
            )
            for name, rows, columns in shape.matrices()
        }

    def load(self, weights: torch.Tensor):
        """Copies the flat weights of the host to every chip."""
        start = 0
        for name, rows, columns in self.shape.matrices():
            matrix = weights[start : start + rows * columns]
            start += rows * columns
            host = ttnn.from_torch(
                matrix.view(1, 1, rows, columns).to(torch.bfloat16),
                layout=ttnn.TILE_LAYOUT,
                mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh),
            )
            ttnn.copy_host_to_device_tensor(host, self.weights[name])

    def multiply(self, x, weight, dtype=BFP8):
        return ttnn.matmul(
            x, weight, dtype=dtype, compute_kernel_config=KERNEL, core_grid=self.cores
        )

    def linear(self, x, name: str, dtype=BFP8):
        return self.multiply(x, self.weights[name], dtype)

    def normalize(self, x):
        """Returns x over its root mean square, and that scale."""
        square = ttnn.mean(ttnn.square(x), dim=-1, keepdim=True, compute_kernel_config=SUM)
        scale = ttnn.rsqrt(ttnn.add(square, EPSILON))
        return ttnn.multiply(x, scale, dtype=BF16), scale

    def forward(self, inputs, tape: list | None = None):
        """Answers [1, 1, boards * TOKENS, INPUTS]. A tape keeps what the backward pass needs."""
        width, heads = self.shape.width, self.shape.heads
        rows = inputs.shape[2]
        boards = rows // TOKENS
        depth = width // heads
        x = self.linear(inputs, "embed", BF16)
        x = ttnn.reshape(x, (boards, 1, TOKENS, width))
        x = ttnn.add(x, self.weights["place"])
        x = ttnn.reshape(x, (1, 1, rows, width))
        for layer in range(self.shape.layers):
            normal, scale = self.normalize(x)
            mixed = self.linear(normal, f"{layer}.attend")
            q, k, v = ttnn.experimental.nlp_create_qkv_heads(
                ttnn.reshape(mixed, (boards, 1, TOKENS, 3 * width)),
                num_heads=heads,
                transpose_k_heads=False,
            )
            scores = ttnn.matmul(q, k, transpose_b=True, dtype=BF16, compute_kernel_config=KERNEL)
            shares = ttnn.softmax(
                ttnn.multiply(scores, 1 / math.sqrt(depth)), dim=-1, compute_kernel_config=SUM
            )
            read = ttnn.matmul(shares, v, dtype=BFP8, compute_kernel_config=KERNEL)
            read = ttnn.experimental.nlp_concat_heads(read)
            read = ttnn.reshape(read, (1, 1, rows, width))
            x = ttnn.add(x, self.linear(read, f"{layer}.join"), dtype=BF16)
            normal2, scale2 = self.normalize(x)
            wide = self.linear(normal2, f"{layer}.widen", BF16)
            active = ttnn.silu(wide)
            x = ttnn.add(x, self.linear(active, f"{layer}.narrow"), dtype=BF16)
            if tape is not None:
                tape.append((normal, scale, q, k, v, shares, read, normal2, scale2, wide, active))
        normal, scale = self.normalize(x)
        if tape is not None:
            tape.append((inputs, normal, scale))
        return self.linear(normal, "answer", BF16)

    def outer(self, x, grad):
        """Returns x^T grad. Each core multiplies its own rows, and then the parts are added.

        Two cores share the rows of a large product, because one core has no room for it.
        """
        rows = x.shape[2]
        left, right = x.shape[3] // 32, grad.shape[3] // 32
        halves = 2 if left * right > 100 else 1
        parts = self.grid.x * self.grid.y // halves
        tall, wide = next(
            (h, w)
            for h, w in ((2, 4), (4, 2), (1, 8), (2, 3), (1, 4), (2, 2), (1, 2), (1, 1))
            if (left // halves) % h == 0 and right % w == 0
        )
        products = ttnn.matmul(
            ttnn.reshape(x, (parts, 1, rows // parts, x.shape[3])),
            ttnn.reshape(grad, (parts, 1, rows // parts, grad.shape[3])),
            transpose_a=True,
            dtype=BF16,
            compute_kernel_config=KERNEL,
            program_config=ttnn.MatmulMultiCoreReuseProgramConfig(
                compute_with_storage_grid_size=self.grid,
                in0_block_w=8,
                out_subblock_h=tall,
                out_subblock_w=wide,
                per_core_M=left // halves,
                per_core_N=right,
            ),
        )
        return ttnn.sum(products, dim=0, keepdim=True, compute_kernel_config=SUM)

    def denormalize(self, normal, scale, grad):
        """Returns the gradient of a normalized tensor's input."""
        along = ttnn.mean(ttnn.multiply(normal, grad, dtype=BF16), dim=-1, keepdim=True, compute_kernel_config=SUM)
        return ttnn.multiply(ttnn.subtract(grad, ttnn.multiply(normal, along)), scale, dtype=BF16)

    def back(self, grad, name: str):
        """Returns the gradient of a linear's input."""
        return ttnn.matmul(
            grad,
            self.weights[name],
            transpose_b=True,
            dtype=BF16,
            compute_kernel_config=BACK,
            core_grid=self.cores,
        )

    def backward(self, tape: list, grad) -> dict:
        """Returns the gradient of every matrix from the gradient of the answers."""
        width, heads = self.shape.width, self.shape.heads
        rows = grad.shape[2]
        boards = rows // TOKENS
        depth = width // heads
        grads = {}
        inputs, normal, scale = tape.pop()
        grads["answer"] = self.outer(normal, grad)
        g = self.denormalize(normal, scale, self.back(grad, "answer"))
        for layer in reversed(range(self.shape.layers)):
            normal, scale, q, k, v, shares, read, normal2, scale2, wide, active = tape.pop()
            grads[f"{layer}.narrow"] = self.outer(active, g)
            g_active = self.back(g, f"{layer}.narrow")
            slope = ttnn.sigmoid(wide)
            slope = ttnn.add(slope, ttnn.multiply(active, ttnn.rsub(slope, 1.0)))
            g_wide = ttnn.multiply(g_active, slope, dtype=BF16)
            grads[f"{layer}.widen"] = self.outer(normal2, g_wide)
            g = ttnn.add(g, self.denormalize(normal2, scale2, self.back(g_wide, f"{layer}.widen")))

            grads[f"{layer}.join"] = self.outer(read, g)
            g_read = ttnn.reshape(self.back(g, f"{layer}.join"), (boards, 1, TOKENS, width))
            g_read = ttnn.experimental.nlp_create_qkv_heads(
                g_read, num_heads=heads, num_kv_heads=0, transpose_k_heads=False
            )[0]
            g_v = ttnn.matmul(shares, g_read, transpose_a=True, dtype=BF16, compute_kernel_config=KERNEL)
            g_shares = ttnn.matmul(g_read, v, transpose_b=True, dtype=BF16, compute_kernel_config=KERNEL)
            weighted = ttnn.multiply(g_shares, shares)
            total = ttnn.sum(weighted, dim=-1, keepdim=True, compute_kernel_config=SUM)
            g_scores = ttnn.subtract(weighted, ttnn.multiply(shares, total))
            g_scores = ttnn.multiply(g_scores, 1 / math.sqrt(depth))
            g_q = ttnn.matmul(g_scores, k, dtype=BF16, compute_kernel_config=KERNEL)
            g_k = ttnn.matmul(g_scores, q, transpose_a=True, dtype=BF16, compute_kernel_config=KERNEL)
            parts = [ttnn.experimental.nlp_concat_heads(part) for part in (g_q, g_k, g_v)]
            g_mixed = ttnn.reshape(ttnn.concat(parts, dim=-1), (1, 1, rows, 3 * width))
            grads[f"{layer}.attend"] = self.outer(normal, g_mixed)
            g = ttnn.add(g, self.denormalize(normal, scale, self.back(g_mixed, f"{layer}.attend")))
        grads["embed"] = self.outer(inputs, g)
        g = ttnn.reshape(g, (boards, 1, TOKENS, width))
        grads["place"] = ttnn.sum(g, dim=0, keepdim=True, compute_kernel_config=SUM)
        return grads
