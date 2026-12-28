"""TT-native training worker for `shuai-train`.

Communicates over a shared memory file and stdin/stdout line commands. Keeps FP32 master weights,
EMA average, and AdamW moments resident on the Wormhole N300d mesh so training steps transfer
zero weights or gradients across PCIe.
"""

from collections.abc import Callable
import dataclasses
import json
import os
from pathlib import Path
import queue
import sys
import threading
import time
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
import ttnn

from tt_shuai.mesh import BF16, DRAM, MeshContext, allocate, first, flight_span, mapper
from tt_shuai.model import ShuaiModel
from tt_shuai.shape import INPUTS, OUTPUTS, TOKENS, Shape
from tt_shuai.stream import MOVE_WORDS, RIVAL_STRIDE, DreamMemory, Stream

if TYPE_CHECKING:
    from tt_shuai.diagnostics import Sample


_REPLY_LOCK = threading.Lock()


def _reply(message: str) -> None:
    with _REPLY_LOCK:
        sys.stdout.write(f"{message}\n")
        sys.stdout.flush()


class _WorkerProfile:
    """Opt-in per-command timing breakdown printed to stderr when SHUAI_PROFILE=1."""

    def __init__(self, enabled: bool) -> None:
        self.enabled = enabled
        self.samples: dict[str, list[int]] = {}

    def add(self, key: str, ns: int) -> None:
        self.samples.setdefault(key, []).append(ns)

    def print_summary(self) -> None:
        if not self.enabled or not self.samples:
            return
        sys.stderr.write("[profile worker] per-command breakdown:\n")
        for key, values in self.samples.items():
            ordered = sorted(values)
            n = len(ordered)
            total = sum(ordered) / 1e6
            mean = total / n
            p50 = ordered[n // 2] / 1e6
            p95 = ordered[(n - 1) * 95 // 100] / 1e6
            hi = ordered[-1] / 1e6
            sys.stderr.write(
                f"  {key:<24} n={n:4d}  sum={total:7.1f}ms  mean={mean:6.2f}ms  "
                f"p50={p50:6.2f}ms  p95={p95:6.2f}ms  max={hi:6.2f}ms\n"
            )
        sys.stderr.flush()


def _send_rows(
    mesh: ttnn.MeshDevice,
    chips: int,
    rows: int,
    tensor: torch.Tensor,
    target: ttnn.Tensor,
    *,
    profile: _WorkerProfile | None = None,
    prefix: str = "",
) -> None:
    if profile is None or not profile.enabled:
        host = ttnn.from_torch(
            tensor.view(chips, 1, rows // chips, -1),
            layout=ttnn.ROW_MAJOR_LAYOUT,
            mesh_mapper=mapper(mesh, shard=0),
        )
        ttnn.copy_host_to_device_tensor(host, target)
        return
    t0 = time.perf_counter_ns()
    host = ttnn.from_torch(
        tensor.view(chips, 1, rows // chips, -1),
        layout=ttnn.ROW_MAJOR_LAYOUT,
        mesh_mapper=mapper(mesh, shard=0),
    )
    t1 = time.perf_counter_ns()
    ttnn.copy_host_to_device_tensor(host, target)
    t2 = time.perf_counter_ns()
    profile.add(f"{prefix}.from_torch", t1 - t0)
    profile.add(f"{prefix}.h2d", t2 - t1)


def _receive_rows(
    chips: int,
    tensor: ttnn.Tensor,
    target: torch.Tensor,
    *,
    profile: _WorkerProfile | None = None,
    prefix: str = "",
) -> None:
    if profile is None or not profile.enabled:
        if chips <= 1:
            target.copy_(ttnn.to_torch(tensor).view_as(target))
            return
        parts = ttnn.get_device_tensors(tensor.cpu())
        for half, chip in zip(target.chunk(chips), parts, strict=True):
            half.copy_(ttnn.to_torch(chip).view_as(half))
        return
    t0 = time.perf_counter_ns()
    if chips <= 1:
        host = ttnn.to_torch(tensor)
        t1 = time.perf_counter_ns()
        target.copy_(host.view_as(target))
        t2 = time.perf_counter_ns()
        profile.add(f"{prefix}.exec_and_d2h", t1 - t0)
        profile.add(f"{prefix}.to_torch_copy", t2 - t1)
        return
    host_mesh = tensor.cpu()
    t1 = time.perf_counter_ns()
    parts = ttnn.get_device_tensors(host_mesh)
    for half, chip in zip(target.chunk(chips), parts, strict=True):
        half.copy_(ttnn.to_torch(chip).view_as(half))
    t2 = time.perf_counter_ns()
    profile.add(f"{prefix}.exec_and_d2h", t1 - t0)
    profile.add(f"{prefix}.to_torch_copy", t2 - t1)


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
    profile: _WorkerProfile

    def _run_forward(self, prefix: str, trace: Any, out: ttnn.Tensor) -> None:
        t0 = time.perf_counter_ns() if self.profile.enabled else 0
        _send_rows(
            self.mesh,
            self.chips,
            self.rows,
            self.inputs,
            self.device_inputs,
            profile=self.profile,
            prefix=prefix,
        )
        te = time.perf_counter_ns() if self.profile.enabled else 0
        ttnn.execute_trace(self.mesh, trace, cq_id=0, blocking=False)
        if self.profile.enabled:
            self.profile.add(f"{prefix}.enqueue", time.perf_counter_ns() - te)
        _receive_rows(
            self.chips, out, self.outputs, profile=self.profile, prefix=prefix
        )
        if self.profile.enabled:
            self.profile.add(f"{prefix}.total", time.perf_counter_ns() - t0)

    def _run_step(self, parts: list[str]) -> str:
        t0 = time.perf_counter_ns() if self.profile.enabled else 0
        rate = float(parts[1])
        max_norm = float(parts[2])
        keep = float(parts[3]) if len(parts) > 3 else self.model.keep
        _send_rows(
            self.mesh,
            self.chips,
            self.rows,
            self.slopes,
            self.device_slopes,
            profile=self.profile,
            prefix="step",
        )
        te = time.perf_counter_ns() if self.profile.enabled else 0
        ttnn.execute_trace(self.mesh, self.backward_trace, cq_id=0, blocking=False)
        to = time.perf_counter_ns() if self.profile.enabled else 0
        samples: list[Sample] | None = [] if parts[4:] == ["stats"] else None
        norm = self.model.optimizer_step(
            self.stacked_grads,
            self.norm_sq,
            rate=rate,
            max_norm=max_norm,
            keep=keep,
            samples=samples,
        )
        if self.profile.enabled:
            t_end = time.perf_counter_ns()
            self.profile.add("step.enqueue", to - te)
            self.profile.add("step.exec_and_opt", t_end - to)
            self.profile.add("step.total", t_end - t0)
        reply = f"done {norm:.8g}"
        if samples is not None:
            reply += " " + json.dumps(samples, allow_nan=False, separators=(",", ":"))
        return reply

    def dispatch(self, parts: list[str]) -> str:
        cmd = parts[0]
        if cmd in {"answer", "learn", "step"} and len(parts) >= 6 and parts[-5] == "@":
            run_id, attempt, training_round, step = parts[-4:]
            with flight_span(
                f"shuai.{cmd}",
                int(training_round),
                int(step),
                int(attempt),
                text=run_id,
            ):
                return self._execute(parts[:-5])
        return self._execute(parts)

    def _execute(self, parts: list[str]) -> str:
        cmd = parts[0]
        reply = "done"
        if cmd == "answer":
            self._run_forward("answer", self.answer_trace, self.answers)
        elif cmd == "learn":
            self._run_forward("learn", self.learn_trace, self.learned)
        elif cmd == "step":
            reply = self._run_step(parts)
        elif cmd == "backward":
            _send_rows(
                self.mesh, self.chips, self.rows, self.slopes, self.device_slopes
            )
            ttnn.execute_trace(self.mesh, self.backward_trace, cq_id=0, blocking=True)
            _unpack_stacked_grads(self.model, self.stacked_grads, self.gradient)
        else:
            reply = _state(self.model, self.weights, parts)
        return reply


def _state(model: ShuaiModel, weights: torch.Tensor, parts: list[str]) -> str:
    """Runs the commands that move weights and optimizer state."""
    cmd = parts[0]
    if cmd == "init":
        if len(parts) > 1:
            model.keep = float(parts[1])
        model.load_weights(weights, reset_optimizer=True)
    elif cmd == "load":
        model.load_weights(weights, reset_optimizer=False)
    elif cmd == "use_average":
        model.use_average()
    elif cmd == "use_weights":
        model.use_weights()
    elif cmd == "export_average":
        weights.copy_(model.read_average())
    elif cmd == "export_weights":
        weights.copy_(model.read_weights())
    elif cmd == "save_checkpoint":
        model.save_checkpoint(Path(parts[1]))
    elif cmd == "load_checkpoint":
        model.load_checkpoint(Path(parts[1]))
        return f"done {model.steps}"
    else:
        raise ValueError(f"unknown worker command: {cmd}")
    return "done"


class _Waiter:
    """Tells the trainer when the outputs of each half and the norm of each update are there.

    It has a thread of its own, because the worker copies inputs of one half while the card
    answers the other.
    """

    def __init__(self) -> None:
        self.items: queue.SimpleQueue[Any] = queue.SimpleQueue()
        self.error: BaseException | None = None
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self) -> None:
        try:
            while (item := self.items.get()) is not None:
                event, answer = item
                if event is None and isinstance(answer, threading.Event):
                    answer.set()
                    continue
                ttnn.event_synchronize(event)
                _reply(answer())
        except BaseException as exc:  # noqa: BLE001 - the main thread raises it again
            self.error = exc
            # Unblock any caller waiting on drain() so the worker exits cleanly instead of hanging.
            while True:
                try:
                    pending = self.items.get_nowait()
                except queue.Empty:
                    break
                if (
                    pending is not None
                    and pending[0] is None
                    and isinstance(pending[1], threading.Event)
                ):
                    pending[1].set()

    def _check_error(self) -> None:
        if self.error is not None:
            raise RuntimeError("background stream waiter failed") from self.error

    def add(self, event: Any, answer: Callable[[], str] = lambda: "done") -> None:
        """Sends the reply once the event has passed, after all earlier replies."""
        self._check_error()
        self.items.put((event, answer))

    def drain(self) -> None:
        """Waits until every previously queued asynchronous reply has been sent."""
        self._check_error()
        done = threading.Event()
        self.items.put((None, done))
        while not done.wait(timeout=0.05):
            self._check_error()
        self._check_error()

    def close(self) -> None:
        self.items.put(None)
        self.thread.join()
        self._check_error()


def _run_stream(stream: Stream, waiter: _Waiter, parts: list[str]) -> None:
    """Runs one command. The waiter replies once per answered half and once per update."""
    cmd, *args = parts
    if cmd == "play":
        waiter.add(stream.play(*map(int, args)))
    elif cmd == "learn":
        waiter.add(stream.learn(int(args[0])))
    elif cmd == "backward":
        if event := stream.backward(int(args[0])):
            waiter.add(event)
    elif cmd == "update":
        samples: list[Sample] | None = [] if args[3:] == ["stats"] else None
        rate, max_norm, keep = map(float, args[:3])
        event = stream.update(rate, max_norm, keep, samples)

        def answer() -> str:
            reply = f"done {stream.read_norm():.8g}"
            if samples is not None:
                reply += " " + json.dumps(
                    samples, allow_nan=False, separators=(",", ":")
                )
            return reply

        waiter.add(event, answer)
    else:
        raise ValueError(f"unknown stream command: {cmd}")


def _serve_stream(
    mesh: ttnn.MeshDevice,
    model: ShuaiModel,
    ticks: int,
    weights: torch.Tensor,
    order: torch.Tensor,
    *,
    dream: DreamMemory | None,
    rival: tuple[ShuaiModel, torch.Tensor] | None,
    **shared: torch.Tensor,
) -> None:
    samples = (
        "SHUAI_RECORD" in os.environ and os.getenv("SHUAI_GRADIENT_INTERVAL") != "0"
    )
    stream = Stream(
        mesh,
        model,
        ticks,
        order=order.view(torch.int32).numpy().view(np.uint32),
        samples=samples,
        dream=dream,
        rival=rival,
        **shared,
    )
    model.load_weights(weights, reset_optimizer=True)
    # A thread gets the interpreter as soon as a call into TTNN returns.
    sys.setswitchinterval(1e-5)
    waiter = _Waiter()
    _reply("ready")
    busy = {"play", "learn", "backward", "update"}
    for raw_line in sys.stdin:
        stripped = raw_line.strip()
        if not stripped:
            continue
        cmd_head = stripped.split(maxsplit=1)
        if cmd_head[0] in {"save_checkpoint", "load_checkpoint"} and len(cmd_head) == 2:
            waiter.drain()
            ttnn.synchronize_device(mesh)
            _reply(_state(model, weights, cmd_head))
            continue
        parts = stripped.split()
        tag: list[str] = []
        if len(parts) >= 6 and parts[-5] == "@":
            parts, tag = parts[:-5], parts[-4:]
        if not parts:
            continue
        if parts[0] == "load_rival" and rival is not None:
            waiter.drain()
            ttnn.synchronize_device(mesh)
            rival[0].load_weights(weights)
            _reply("done")
        elif parts[0] not in busy:
            waiter.drain()
            ttnn.synchronize_device(mesh)
            _reply(_state(model, weights, parts))
        elif tag:
            run_id, attempt, training_round, step = tag
            numbers = int(training_round), int(step), int(attempt)
            with flight_span(f"shuai.{parts[0]}", *numbers, text=run_id):
                _run_stream(stream, waiter, parts)
        else:
            _run_stream(stream, waiter, parts)
    waiter.close()
    ttnn.synchronize_device(mesh)
    stream.release()
    model.release()
    if rival is not None:
        rival[0].release()


def main() -> None:
    path_str, boards_str, *sizes = sys.argv[1:]
    boards = int(boards_str)
    # A sixth size asks for a PPO stream with rounds of that many ticks. Three more give the ticks
    # to imagine, the boards of each batch that do and the weight of their latent positions, and
    # the last one asks for a rival.
    shape = Shape(
        *map(int, sizes[:5]),
        spatial=os.environ.get("SHUAI_SPATIAL") == "1",
    )
    ticks, steps, dreamers, latent, has_rival = (*map(float, sizes[5:]), *[0.0] * 5)[:5]
    ticks, steps, dreamers = int(ticks), int(steps), int(dreamers)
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
    dream = None
    if dreamers:
        numbers = dreamers * TOKENS * sum(DreamMemory.columns(steps))
        dream = DreamMemory(
            steps,
            dreamers,
            moves=part(torch.int32, ticks, 2, steps * dreamers // 2 * MOVE_WORDS),
            order=part(torch.int32, ticks * (steps + 1) * dreamers)
            .numpy()
            .view(np.uint32),
            outputs=part(torch.bfloat16, numbers),
            slopes=part(torch.bfloat16, numbers),
            latent=latent,
        )
    rival_outputs = None
    if has_rival:
        rival_outputs = part(torch.bfloat16, rows // RIVAL_STRIDE, OUTPUTS)
    assert offset == mem.size

    chips = 2 if boards >= 2 and boards % 2 == 0 else 1
    with MeshContext(
        chips=chips, trace_region_size=256_000_000, queues=2 if ticks else 1
    ) as mesh:
        model = ShuaiModel(mesh, shape, keep=0.995, with_optimizer=True)
        model.load_weights(weights, reset_optimizer=True)
        if ticks:
            rival = None
            if rival_outputs is not None:
                rival = ShuaiModel(mesh, shape, with_optimizer=False), rival_outputs
                rival[0].load_weights(weights)
            _serve_stream(
                mesh,
                model,
                ticks,
                weights,
                gradient,
                dream=dream,
                rival=rival,
                inputs=inputs,
                outputs=outputs,
                slopes=slopes,
            )
            return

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
            x = model.tiles(device_inputs)
            return ttnn.untilize(
                model.answer(x), use_multicore=True, memory_config=DRAM
            )

        def run_learn() -> tuple[ttnn.Tensor, list[Any]]:
            tape: list[Any] = []
            x = model.tiles(device_inputs)
            out = ttnn.untilize(
                model.forward(x, tape), use_multicore=True, memory_config=DRAM
            )
            return out, tape

        def run_backward_reduce() -> tuple[list[ttnn.Tensor], ttnn.Tensor]:
            g = model.tiles(device_slopes)
            grads = model.backward(
                list(tape_holder), g, lambda: model.tiles(device_inputs)
            )
            return model.reduce_and_norm(grads)

        # Warm up and compile EVERY program BEFORE capturing traces.
        _a0 = run_answer()
        _l0, _t0 = run_learn()
        tape_holder.clear()
        tape_holder.extend(_t0)
        _s0, _n0 = run_backward_reduce()
        model.optimizer_step(
            _s0,
            _n0,
            rate=1e-4,
            max_norm=0.5,
            keep=0.995,
            samples=[]
            if "SHUAI_RECORD" in os.environ
            and os.getenv("SHUAI_GRADIENT_INTERVAL") != "0"
            else None,
        )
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

        profile = _WorkerProfile(
            os.environ.get("SHUAI_PROFILE", "").lower() in {"1", "true"}
        )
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
            profile=profile,
        )

        _reply("ready")
        for raw_line in sys.stdin:
            stripped = raw_line.strip()
            if not stripped:
                continue
            cmd_head = stripped.split(maxsplit=1)
            if (
                cmd_head[0] in {"save_checkpoint", "load_checkpoint"}
                and len(cmd_head) == 2
            ):
                _reply(state.dispatch(cmd_head))
                continue
            parts = stripped.split()
            if parts:
                _reply(state.dispatch(parts))
        profile.print_summary()

        del state, answers, learned, captured_tape, stacked_grads, norm_sq
        tape_holder.clear()
        ttnn.release_trace(mesh, answer_trace)
        ttnn.release_trace(mesh, learn_trace)
        ttnn.release_trace(mesh, backward_trace)
        model.release()


if __name__ == "__main__":
    main()
