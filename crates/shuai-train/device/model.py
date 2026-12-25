"""The Shuai network on a Tenstorrent mesh: a forward and a backward pass from plain TTNN ops.

`crates/shuai-net` defines the network. This file only computes with it. The loss and the
optimizer stay on the host, so the device never needs more than BF16.
"""

import dataclasses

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
RELU = ttnn.UnaryWithParam(ttnn.UnaryOpType.RELU)
IS_POSITIVE = ttnn.UnaryWithParam(ttnn.UnaryOpType.GTZ)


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
        self.scale = (shape.width // shape.heads) ** -0.5
        self.scaled = ttnn.UnaryWithParam(ttnn.UnaryOpType.MUL_UNARY_SFPU, self.scale)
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

    def linear(self, x, name: str, dtype=BFP8, activation=None):
        return ttnn.experimental.minimal_matmul(
            x,
            self.weights[name],
            dtype=dtype,
            compute_kernel_config=KERNEL,
            fused_activation=activation,
        )

    def back(self, grad, name: str):
        """Returns the gradient of a linear's input."""
        return ttnn.experimental.minimal_matmul(
            grad,
            ttnn.transpose(self.weights[name], -2, -1),
            dtype=BF16,
            compute_kernel_config=BACK,
        )

    def answer(self, inputs):
        """Answers [1, 1, boards * TOKENS, INPUTS] with the fused ops, which keep nothing."""
        width = self.shape.width
        rows = inputs.shape[2]
        x = self.place(inputs)
        for layer in range(self.shape.layers):
            normal = ttnn.rms_norm(x, epsilon=EPSILON, compute_kernel_config=KERNEL)
            read = ttnn.transformer.scaled_dot_product_attention(
                *self.split(self.linear(normal, f"{layer}.attend")),
                is_causal=False,
                compute_kernel_config=KERNEL,
            )
            read = ttnn.reshape(ttnn.experimental.nlp_concat_heads(read), (1, 1, rows, width))
            x = ttnn.add(x, self.linear(read, f"{layer}.join"), dtype=BF16)
            normal = ttnn.rms_norm(x, epsilon=EPSILON, compute_kernel_config=KERNEL)
            active = self.linear(normal, f"{layer}.widen", activation=RELU)
            x = ttnn.add(x, self.linear(active, f"{layer}.narrow"), dtype=BF16)
        normal = ttnn.rms_norm(x, epsilon=EPSILON, compute_kernel_config=KERNEL)
        return self.linear(normal, "answer", BF16)

    def place(self, inputs):
        """Returns the tokens before the first layer."""
        width, rows = self.shape.width, inputs.shape[2]
        x = ttnn.reshape(self.linear(inputs, "embed", BF16), (rows // TOKENS, 1, TOKENS, width))
        return ttnn.reshape(ttnn.add(x, self.weights["place"]), (1, 1, rows, width))

    def split(self, mixed):
        """Returns the heads of the queries, keys and values."""
        boards = mixed.shape[2] // TOKENS
        return ttnn.experimental.nlp_create_qkv_heads(
            ttnn.reshape(mixed, (boards, 1, TOKENS, mixed.shape[3])),
            num_heads=self.shape.heads,
            transpose_k_heads=False,
        )

    def normalize(self, x):
        """Returns x over its root mean square, and that scale."""
        square = ttnn.mean(ttnn.square(x), dim=-1, keepdim=True, compute_kernel_config=SUM)
        scale = ttnn.rsqrt(ttnn.add(square, EPSILON))
        return ttnn.multiply(x, scale, dtype=BFP8), scale

    def forward(self, inputs, tape: list):
        """Answers like `answer`, and puts what the backward pass needs on the tape."""
        width = self.shape.width
        rows = inputs.shape[2]
        x = self.place(inputs)
        for layer in range(self.shape.layers):
            normal, scale = self.normalize(x)
            q, k, v = self.split(self.linear(normal, f"{layer}.attend"))
            scores = ttnn.matmul(q, k, transpose_b=True, dtype=BFP8, compute_kernel_config=KERNEL)
            scores = ttnn.multiply(scores, self.scale, dtype=BFP8)
            shares = ttnn.softmax(scores, dim=-1, compute_kernel_config=KERNEL)
            read = ttnn.matmul(shares, v, dtype=BFP8, compute_kernel_config=KERNEL)
            read = ttnn.reshape(ttnn.experimental.nlp_concat_heads(read), (1, 1, rows, width))
            x = ttnn.add(x, self.linear(read, f"{layer}.join"), dtype=BF16)
            normal2, scale2 = self.normalize(x)
            active = self.linear(normal2, f"{layer}.widen", activation=RELU)
            x = ttnn.add(x, self.linear(active, f"{layer}.narrow"), dtype=BF16)
            tape.append((normal, scale, q, k, v, shares, read, normal2, scale2, active))
        normal, scale = self.normalize(x)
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
        along = ttnn.mean(
            ttnn.multiply(normal, grad, dtype=BF16),
            dim=-1,
            keepdim=True,
            compute_kernel_config=SUM,
        )
        away = ttnn.multiply(normal, along, dtype=BF16)
        return ttnn.multiply(ttnn.subtract(grad, away), scale, dtype=BF16)

    def backward(self, tape: list, grad) -> dict:
        """Returns the gradient of every matrix from the gradient of the answers."""
        width, heads = self.shape.width, self.shape.heads
        rows = grad.shape[2]
        boards = rows // TOKENS
        grads = {}
        inputs, normal, scale = tape.pop()
        grads["answer"] = self.outer(normal, grad)
        g = self.denormalize(normal, scale, self.back(grad, "answer"))
        for layer in reversed(range(self.shape.layers)):
            normal, scale, q, k, v, shares, read, normal2, scale2, active = tape.pop()
            grads[f"{layer}.narrow"] = self.outer(active, g)
            g_active = self.back(g, f"{layer}.narrow")
            g_wide = ttnn.multiply(
                g_active, active, dtype=BFP8, input_tensor_b_activations=[IS_POSITIVE]
            )
            grads[f"{layer}.widen"] = self.outer(normal2, g_wide)
            g = ttnn.add(g, self.denormalize(normal2, scale2, self.back(g_wide, f"{layer}.widen")))

            grads[f"{layer}.join"] = self.outer(read, g)
            g_read = ttnn.reshape(self.back(g, f"{layer}.join"), (boards, 1, TOKENS, width))
            g_read = ttnn.experimental.nlp_create_qkv_heads(
                g_read, num_heads=heads, num_kv_heads=0, transpose_k_heads=False
            )[0]
            g_v = ttnn.matmul(
                shares, g_read, transpose_a=True, dtype=BFP8, compute_kernel_config=KERNEL
            )
            g_shares = ttnn.matmul(
                g_read, v, transpose_b=True, dtype=BF16, compute_kernel_config=KERNEL
            )
            weighted = ttnn.multiply(g_shares, shares)
            total = ttnn.sum(weighted, dim=-1, keepdim=True, compute_kernel_config=SUM)
            g_scores = ttnn.multiply(
                ttnn.subtract(g_shares, total), shares, dtype=BFP8, activations=[self.scaled]
            )
            g_q = ttnn.matmul(g_scores, k, dtype=BFP8, compute_kernel_config=KERNEL)
            g_k = ttnn.matmul(
                g_scores, q, transpose_a=True, dtype=BFP8, compute_kernel_config=KERNEL
            )
            # The heads of queries, keys and values are in this order in the linear's output.
            g_mixed = ttnn.experimental.nlp_concat_heads(ttnn.concat([g_q, g_k, g_v], dim=1))
            g_mixed = ttnn.reshape(g_mixed, (1, 1, rows, 3 * width))
            grads[f"{layer}.attend"] = self.outer(normal, g_mixed)
            g = ttnn.add(g, self.denormalize(normal, scale, self.back(g_mixed, f"{layer}.attend")))
        grads["embed"] = self.outer(inputs, g)
        g = ttnn.reshape(g, (boards, 1, TOKENS, width))
        grads["place"] = ttnn.sum(g, dim=0, keepdim=True, compute_kernel_config=SUM)
        return grads
