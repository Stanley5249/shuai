"""Compares the device's gradients with PyTorch's, then times both passes."""

import math
import time

import torch
import ttnn

from model import INPUTS, OUTPUTS, TOKENS, Model, Shape


def reference(shape: Shape, weights: torch.Tensor, inputs: torch.Tensor):
    """The same network in PyTorch, for [boards, TOKENS, INPUTS]."""
    matrices, start = {}, 0
    for name, rows, columns in shape.matrices():
        matrices[name] = weights[start : start + rows * columns].view(rows, columns).clone().requires_grad_()
        start += rows * columns
    normalize = lambda x: x * (x.square().mean(-1, keepdim=True) + 1e-6).rsqrt()
    split = lambda x: x.view(*x.shape[:2], shape.heads, -1).transpose(1, 2)
    x = inputs @ matrices["embed"] + matrices["place"]
    for layer in range(shape.layers):
        q, k, v = map(split, (normalize(x) @ matrices[f"{layer}.attend"]).chunk(3, -1))
        shares = (q @ k.mT / math.sqrt(q.shape[-1])).softmax(-1)
        x = x + (shares @ v).transpose(1, 2).flatten(2) @ matrices[f"{layer}.join"]
        x = x + torch.relu(normalize(x) @ matrices[f"{layer}.widen"]) @ matrices[f"{layer}.narrow"]
    return normalize(x) @ matrices["answer"], matrices


def main():
    torch.manual_seed(0)
    shape = Shape(width=256, layers=6, heads=8, hidden=768)
    boards = 512
    parts = []
    for name, rows, columns in shape.matrices():
        last = name.split(".")[-1]
        gain = {"place": 0.1, "answer": 0.1, "join": 0.29, "narrow": 0.29}.get(last, 1.0)
        parts.append((torch.rand(rows * columns) * 2 - 1) * gain * math.sqrt(3 / rows))
    weights = torch.cat(parts)
    inputs = torch.rand(2 * boards, TOKENS, INPUTS) * (torch.rand(2 * boards, TOKENS, INPUTS) < 0.3)
    target = torch.randn(2 * boards, TOKENS, OUTPUTS) / boards

    mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 2), trace_region_size=200_000_000)
    model = Model(mesh, shape)
    model.load(weights)
    shard = lambda x: ttnn.from_torch(
        x.reshape(2, 1, boards * TOKENS, -1).to(torch.bfloat16),
        layout=ttnn.TILE_LAYOUT, device=mesh, mesh_mapper=ttnn.ShardTensorToMesh(mesh, 0),
    )
    x, g = shard(inputs), shard(target)
    tape = []
    answers = model.forward(x, tape)
    grads = model.backward(tape, g)
    gather = lambda t: torch.stack([ttnn.to_torch(p).float() for p in ttnn.get_device_tensors(t)])
    expected, matrices = reference(shape, weights, inputs)
    expected.backward(target)
    got = gather(answers).reshape(expected.shape)
    print("answers", f"{(got - expected).norm() / expected.norm():.4f}")
    got = gather(model.answer(x)).reshape(expected.shape)
    print("fused answers", f"{(got - expected).norm() / expected.norm():.4f}")
    for name, matrix in matrices.items():
        got = gather(grads[name]).sum(0).view_as(matrix.grad)
        error = (got - matrix.grad).norm() / matrix.grad.norm()
        if error > 0.02 or name in ("embed", "place", "answer"):
            print(f"{name:12} {error:.4f}")
    del tape, grads, answers

    for what, run in (
        ("forward", lambda: model.answer(x)),
        ("both", lambda: (lambda t: (model.forward(x, t), model.backward(t, g)))([])),
    ):
        trace = ttnn.begin_trace_capture(mesh, cq_id=0)
        kept = run()
        ttnn.end_trace_capture(mesh, trace, cq_id=0)
        ttnn.execute_trace(mesh, trace, cq_id=0, blocking=True)
        start = time.time()
        for _ in range(20):
            ttnn.execute_trace(mesh, trace, cq_id=0, blocking=False)
        ttnn.synchronize_device(mesh)
        seconds = (time.time() - start) / 20
        print(f"{what}: {seconds * 1e3:.1f} ms, {2 * boards / seconds:,.0f} boards/s")
        del kept
        ttnn.release_trace(mesh, trace)
    ttnn.close_mesh_device(mesh)


if __name__ == "__main__":
    main()
