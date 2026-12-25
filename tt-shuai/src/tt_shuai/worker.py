"""TT-native training worker for `shuai-train`.

Communicates over a shared memory file and stdin/stdout line commands. Keeps FP32 master weights,
EMA average, and AdamW moments resident on the Wormhole N300d mesh so training steps transfer
zero weights or gradients across PCIe.
"""

import dataclasses
from pathlib import Path
import sys
from typing import Any

import numpy as np
import torch
import ttnn

from tt_shuai.mesh import BF16, MeshContext, allocate, first, mapper
from tt_shuai.model import ShuaiModel
from tt_shuai.shape import INPUTS, OUTPUTS, TOKENS, Shape


def _reply(message: str) -> None:
    sys.stdout.write(f"{message}\n")
    sys.stdout.flush()


def _send_rows(
    mesh: ttnn.MeshDevice,
    chips: int,
    rows: int,
    tensor: torch.Tensor,
    target: ttnn.Tensor,
) -> None:
    host = ttnn.from_torch(
        tensor.view(chips, 1, rows // chips, -1),
        layout=ttnn.ROW_MAJOR_LAYOUT,
        mesh_mapper=mapper(mesh, shard=0),
    )
    ttnn.copy_host_to_device_tensor(host, target)


def _receive_rows(chips: int, tensor: ttnn.Tensor, target: torch.Tensor) -> None:
    if chips <= 1:
        target.copy_(ttnn.to_torch(tensor).view_as(target))
        return
    parts = ttnn.get_device_tensors(tensor.cpu())
    for half, chip in zip(target.chunk(chips), parts, strict=True):
        half.copy_(ttnn.to_torch(chip).view_as(half))


def _unpack_stacked_grads(
    model: ShuaiModel,
    stacked: list[ttnn.Tensor],
    target: torch.Tensor,
) -> None:
    spans = model.shape.spans()
    for group, tensor in zip(model.layout.groups, stacked, strict=True):
        data = first(tensor).float()[0, 0]
        row_cursor = 0
        for name in group.names:
            entry = model.layout.by_name[name]
            chunk = data[row_cursor : row_cursor + entry.rows]
            row_cursor += entry.rows
            start, end = spans[name]
            target[start:end].copy_(chunk.reshape(-1))


@dataclasses.dataclass
class _WorkerState:
    mesh: ttnn.MeshDevice
    model: ShuaiModel
    chips: int
    rows: int
    weights: torch.Tensor
    gradient: torch.Tensor
    inputs: torch.Tensor
    outputs: torch.Tensor
    slopes: torch.Tensor
    device_inputs: ttnn.Tensor
    device_slopes: ttnn.Tensor
    answer_trace: Any
    learn_trace: Any
    backward_trace: Any
    answers: ttnn.Tensor
    learned: ttnn.Tensor
    stacked_grads: list[ttnn.Tensor]
    norm_sq: ttnn.Tensor

    def dispatch(self, parts: list[str]) -> str:
        cmd = parts[0]
        reply = "done"
        if cmd == "load":
            self.model.load_weights(self.weights, reset_optimizer=False)
        elif cmd == "init":
            if len(parts) > 1:
                self.model.keep = float(parts[1])
            self.model.load_weights(self.weights, reset_optimizer=True)
        elif cmd == "answer":
            _send_rows(
                self.mesh, self.chips, self.rows, self.inputs, self.device_inputs
            )
            ttnn.execute_trace(self.mesh, self.answer_trace, cq_id=0, blocking=False)
            _receive_rows(self.chips, self.answers, self.outputs)
        elif cmd == "learn":
            _send_rows(
                self.mesh, self.chips, self.rows, self.inputs, self.device_inputs
            )
            ttnn.execute_trace(self.mesh, self.learn_trace, cq_id=0, blocking=False)
            _receive_rows(self.chips, self.learned, self.outputs)
        elif cmd == "step":
            rate = float(parts[1])
            max_norm = float(parts[2])
            keep = float(parts[3]) if len(parts) > 3 else self.model.keep
            _send_rows(
                self.mesh, self.chips, self.rows, self.slopes, self.device_slopes
            )
            ttnn.execute_trace(self.mesh, self.backward_trace, cq_id=0, blocking=False)
            norm = self.model.optimizer_step(
                self.stacked_grads,
                self.norm_sq,
                rate=rate,
                max_norm=max_norm,
                keep=keep,
            )
            reply = f"done {norm:.8g}"
        elif cmd == "backward":
            _send_rows(
                self.mesh, self.chips, self.rows, self.slopes, self.device_slopes
            )
            ttnn.execute_trace(self.mesh, self.backward_trace, cq_id=0, blocking=True)
            _unpack_stacked_grads(self.model, self.stacked_grads, self.gradient)
        else:
            reply = self._dispatch_state(cmd, parts)
        return reply

    def _dispatch_state(self, cmd: str, parts: list[str]) -> str:
        reply = "done"
        if cmd == "use_average":
            self.model.use_average()
        elif cmd == "use_weights":
            self.model.use_weights()
        elif cmd == "export_average":
            self.weights.copy_(self.model.read_average())
        elif cmd == "export_weights":
            self.weights.copy_(self.model.read_weights())
        elif cmd == "save_checkpoint":
            self.model.save_checkpoint(Path(" ".join(parts[1:])))
        elif cmd == "load_checkpoint":
            self.model.load_checkpoint(Path(" ".join(parts[1:])))
            reply = f"done {self.model.steps}"
        else:
            raise ValueError(f"unknown worker command: {cmd}")
        return reply


def main() -> None:
    path_str, boards_str, *sizes = sys.argv[1:]
    boards = int(boards_str)
    shape = Shape(*map(int, sizes))
    size = shape.size()
    rows = boards * TOKENS

    mem = np.memmap(path_str, dtype=np.uint8, mode="r+")
    offset = 0

    def part(dtype: torch.dtype, *dims: int) -> torch.Tensor:
        nonlocal offset
        count = int(np.prod(dims)) * dtype.itemsize
        tensor = torch.frombuffer(mem[offset : offset + count], dtype=dtype).view(dims)
        offset += count
        return tensor

    weights = part(torch.float32, size)
    gradient = part(torch.float32, size)
    inputs = part(torch.bfloat16, rows, INPUTS)
    outputs = part(torch.bfloat16, rows, OUTPUTS)
    slopes = part(torch.bfloat16, rows, OUTPUTS)
    assert offset == mem.size

    chips = 2 if boards >= 2 and boards % 2 == 0 else 1
    with MeshContext(chips=chips, trace_region_size=256_000_000) as mesh:
        model = ShuaiModel(mesh, shape, keep=0.995, with_optimizer=True)
        model.load_weights(weights, reset_optimizer=True)

        device_inputs = allocate(
            (1, 1, rows // chips, INPUTS), BF16, mesh, layout=ttnn.ROW_MAJOR_LAYOUT
        )
        device_slopes = allocate(
            (1, 1, rows // chips, OUTPUTS), BF16, mesh, layout=ttnn.ROW_MAJOR_LAYOUT
        )
        _send_rows(
            mesh,
            chips,
            rows,
            torch.zeros(rows, INPUTS, dtype=torch.bfloat16),
            device_inputs,
        )
        _send_rows(
            mesh,
            chips,
            rows,
            torch.zeros(rows, OUTPUTS, dtype=torch.bfloat16),
            device_slopes,
        )

        tape_holder: list[Any] = []

        def run_answer() -> ttnn.Tensor:
            x = ttnn.tilize(device_inputs, use_multicore=True)
            return ttnn.untilize(model.answer(x), use_multicore=True)

        def run_learn() -> tuple[ttnn.Tensor, list[Any]]:
            tape: list[Any] = []
            x = ttnn.tilize(device_inputs, use_multicore=True)
            return ttnn.untilize(model.forward(x, tape), use_multicore=True), tape

        def run_backward_reduce() -> tuple[list[ttnn.Tensor], ttnn.Tensor]:
            g = ttnn.tilize(device_slopes, use_multicore=True)
            grads = model.backward(list(tape_holder), g)
            return model.reduce_and_norm(grads)

        # Warm up and compile EVERY program BEFORE capturing traces.
        _a0 = run_answer()
        _l0, _t0 = run_learn()
        tape_holder.clear()
        tape_holder.extend(_t0)
        _s0, _n0 = run_backward_reduce()
        model.optimizer_step(_s0, _n0, rate=1e-4, max_norm=0.5, keep=0.995)
        model.use_average()
        model.use_weights()
        ttnn.synchronize_device(mesh)
        del _a0, _l0, _t0, _s0, _n0
        tape_holder.clear()
        model.load_weights(weights, reset_optimizer=True)
        ttnn.synchronize_device(mesh)

        def capture(fn: Any) -> tuple[Any, Any]:
            trace = ttnn.begin_trace_capture(mesh, cq_id=0)
            result = fn()
            ttnn.end_trace_capture(mesh, trace, cq_id=0)
            return trace, result

        answer_trace, answers = capture(run_answer)
        learn_trace, (learned, captured_tape) = capture(run_learn)
        tape_holder.clear()
        tape_holder.extend(captured_tape)
        backward_trace, (stacked_grads, norm_sq) = capture(run_backward_reduce)

        state = _WorkerState(
            mesh=mesh,
            model=model,
            chips=chips,
            rows=rows,
            weights=weights,
            gradient=gradient,
            inputs=inputs,
            outputs=outputs,
            slopes=slopes,
            device_inputs=device_inputs,
            device_slopes=device_slopes,
            answer_trace=answer_trace,
            learn_trace=learn_trace,
            backward_trace=backward_trace,
            answers=answers,
            learned=learned,
            stacked_grads=stacked_grads,
            norm_sq=norm_sq,
        )

        _reply("ready")
        for raw_line in sys.stdin:
            parts = raw_line.strip().split()
            if parts:
                _reply(state.dispatch(parts))

        del state, answers, learned, captured_tape, stacked_grads, norm_sq
        tape_holder.clear()
        ttnn.release_trace(mesh, answer_trace)
        ttnn.release_trace(mesh, learn_trace)
        ttnn.release_trace(mesh, backward_trace)
        model.release()


if __name__ == "__main__":
    main()
