"""Runs the network for `shuai-train`, which starts this script and shares a file with it.

Arguments: the file, its boards, and the width, layers, heads and hidden size of the network.
Each line on stdin names one step. The script answers `done` once the results are in the file.
"""

import sys

import numpy as np
import torch
import ttnn

from model import INPUTS, OUTPUTS, TOKENS, Model, Shape


def main():
    path, boards, *sizes = sys.argv[1:]
    boards = int(boards)
    shape = Shape(*map(int, sizes))
    size = sum(rows * columns for _, rows, columns in shape.matrices())
    rows = boards * TOKENS

    file = np.memmap(path, dtype=np.uint8, mode="r+")
    start = 0

    def part(dtype, *dimensions) -> torch.Tensor:
        nonlocal start
        count = int(np.prod(dimensions)) * dtype.itemsize
        tensor = torch.frombuffer(file[start : start + count], dtype=dtype).view(dimensions)
        start += count
        return tensor

    weights = part(torch.float32, size)
    gradient = part(torch.float32, size)
    inputs = part(torch.bfloat16, rows, INPUTS)
    outputs = part(torch.bfloat16, rows, OUTPUTS)
    slopes = part(torch.bfloat16, rows, OUTPUTS)
    assert start == file.size

    mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 2), trace_region_size=200_000_000)
    chips = mesh.get_num_devices()
    model = Model(mesh, shape)
    model.load(weights)

    def allocate(columns: int):
        return ttnn.allocate_tensor_on_device(
            ttnn.Shape((1, 1, rows // chips, columns)), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, mesh
        )

    def send(tensor: torch.Tensor, target):
        host = ttnn.from_torch(
            tensor.view(chips, 1, rows // chips, -1),
            layout=ttnn.ROW_MAJOR_LAYOUT,
            mesh_mapper=ttnn.ShardTensorToMesh(mesh, 0),
        )
        ttnn.copy_host_to_device_tensor(host, target)

    def receive(tensor, target: torch.Tensor):
        parts = ttnn.get_device_tensors(tensor.cpu())
        for half, chip in zip(target.chunk(chips), parts, strict=True):
            half.copy_(ttnn.to_torch(chip).view_as(half))

    device_inputs, device_slopes = allocate(INPUTS), allocate(OUTPUTS)
    ttnn.copy_host_to_device_tensor(
        ttnn.from_torch(
            torch.zeros(chips, 1, rows // chips, OUTPUTS, dtype=torch.bfloat16),
            layout=ttnn.ROW_MAJOR_LAYOUT,
            mesh_mapper=ttnn.ShardTensorToMesh(mesh, 0),
        ),
        device_slopes,
    )

    def record(run):
        run()  # Compiles the programs, which a trace cannot do.
        trace = ttnn.begin_trace_capture(mesh, cq_id=0)
        results = run()
        ttnn.end_trace_capture(mesh, trace, cq_id=0)
        return trace, results

    def answer():
        x = ttnn.tilize(device_inputs, use_multicore=True)
        return ttnn.untilize(model.answer(x), use_multicore=True)

    def learn():
        tape = []
        x = ttnn.tilize(device_inputs, use_multicore=True)
        return ttnn.untilize(model.forward(x, tape), use_multicore=True), tape

    names = [name for name, _, _ in shape.matrices()]
    spans, end = {}, 0
    for name, tall, wide in shape.matrices():
        spans[name] = (end, end + tall * wide)
        end += tall * wide

    def backward():
        grads = model.backward(list(tape), ttnn.tilize(device_slopes, use_multicore=True))
        return [ttnn.untilize(grads[name], use_multicore=True) for name in names]

    answer_trace, answers = record(answer)
    learn_trace, (learned, tape) = record(learn)
    backward_trace, grads = record(backward)

    def run(trace):
        ttnn.execute_trace(mesh, trace, cq_id=0, blocking=False)

    def step(command: str):
        match command:
            case "load":
                model.load(weights)
            case "answer":
                send(inputs, device_inputs)
                run(answer_trace)
                receive(answers, outputs)
            case "learn":
                send(inputs, device_inputs)
                run(learn_trace)
                receive(learned, outputs)
            case "backward":
                send(slopes, device_slopes)
                run(backward_trace)
                for name, tensor in zip(names, grads, strict=True):
                    parts = [ttnn.to_torch(chip).float() for chip in ttnn.get_device_tensors(tensor.cpu())]
                    first, last = spans[name]
                    torch.sum(torch.stack(parts), 0, out=gradient[first:last].view(parts[0].shape))

    print("ready", flush=True)
    for line in sys.stdin:
        step(line.strip())
        print("done", flush=True)
    ttnn.close_mesh_device(mesh)


if __name__ == "__main__":
    main()
