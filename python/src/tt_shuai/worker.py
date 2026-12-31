"""TT-native training worker for `shuai-train`.

Communicates over a shared memory file and stdin/stdout line commands. Keeps FP32 master weights,
EMA average, and AdamW moments resident on the Wormhole N300d mesh so training steps transfer
zero weights or gradients across PCIe.
"""

from collections.abc import Callable
import json
import os
from pathlib import Path
import queue
import sys
import threading
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
import ttnn

from tt_shuai.mesh import MeshContext, flight_span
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
        if cmd_head[0] == "chunk":
            stream.send_chunk(*map(int, cmd_head[1].split()))
            continue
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
    # The sixth size is the ticks of a round. Three more give the ticks to imagine, the boards of
    # each batch that do and the weight of their latent positions, and the last one asks for a rival.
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
    with MeshContext(chips=chips, trace_region_size=256_000_000, queues=2) as mesh:
        model = ShuaiModel(mesh, shape, keep=0.995, with_optimizer=True)
        model.load_weights(weights, reset_optimizer=True)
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


if __name__ == "__main__":
    main()
