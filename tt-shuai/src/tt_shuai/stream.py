"""Overlaps PPO play and learning with the host.

Observations stay on the card after play, so learning only sends which boards it wants. Each
batch runs as two halves. The host works on one half while the card computes the other.
"""

from collections.abc import Callable
from typing import Any

import numpy as np
import numpy.typing as npt
import torch
import ttnn

from tt_shuai.diagnostics import Sample
from tt_shuai.mesh import BF16, DRAM, allocate, mapper
from tt_shuai.model import ShuaiModel
from tt_shuai.ops.gather import gather_boards
from tt_shuai.shape import OUTPUTS, TOKENS
from tt_shuai.sparse import CHUNK, CHUNK_PAGES, CHUNKS, FIELDS, PAGE

HALVES = 2
WORK, MOVE = 0, 1
type Numbers = npt.NDArray[np.uint32]


class Stream:
    """Traces and buffers for rounds of `ticks` ticks.

    Board `b` of a tick is in half `b // 512`, and in each half the first 256 boards are on
    chip 0. `inputs` holds sparse boards as `[halves, chunks, chips, words]`, and then the fields
    of each board. `order` holds `tick * boards + b` for every place of every batch.
    """

    def __init__(
        self,
        mesh: ttnn.MeshDevice,
        model: ShuaiModel,
        ticks: int,
        *,
        inputs: torch.Tensor,
        outputs: torch.Tensor,
        slopes: torch.Tensor,
        order: Numbers,
        samples: bool,
    ) -> None:
        self.mesh = mesh
        self.model = model
        self.chips = int(mesh.get_num_devices())
        self.boards = outputs.shape[0] // TOKENS
        self.share = self.boards // HALVES // self.chips
        self.order = order
        rows = self.share * TOKENS

        def host(tensor: torch.Tensor) -> list[ttnn.Tensor]:
            """Wraps each half of the shared memory without a copy."""
            return [
                ttnn.from_torch(
                    half.view(self.chips, 1, rows, -1),
                    layout=ttnn.ROW_MAJOR_LAYOUT,
                    mesh_mapper=mapper(mesh, shard=0),
                )
                for half in tensor.chunk(HALVES)
            ]

        def device(columns: int) -> ttnn.Tensor:
            return allocate(
                (1, 1, rows, columns), BF16, mesh, layout=ttnn.ROW_MAJOR_LAYOUT
            )

        words = HALVES * CHUNKS * self.chips * CHUNK
        flat = inputs.view(torch.int32).flatten()
        self.fields = flat[words:].numpy().view(np.uint32)[: self.boards * FIELDS]
        self.fields = self.fields.reshape(HALVES, -1, FIELDS)
        self.host_chunks = [
            [
                ttnn.from_torch(
                    chunk.reshape(self.chips, 1, CHUNK_PAGES, PAGE),
                    layout=ttnn.ROW_MAJOR_LAYOUT,
                    mesh_mapper=mapper(mesh, shard=0),
                )
                for chunk in half.chunk(CHUNKS)
            ]
            for half in flat[:words].chunk(HALVES)
        ]
        self.host_outputs = host(outputs)
        self.host_slopes = host(slopes)
        self.slots = [
            [
                allocate(
                    (1, 1, CHUNK_PAGES, PAGE),
                    ttnn.int32,
                    mesh,
                    layout=ttnn.ROW_MAJOR_LAYOUT,
                )
                for _ in range(CHUNKS)
            ]
            for _ in range(HALVES * (ticks + 1))
        ]
        self.slopes = [device(OUTPUTS) for _ in range(HALVES)]
        self.index = [
            allocate(
                (1, 1, 1, FIELDS * self.share),
                ttnn.uint32,
                mesh,
                layout=ttnn.ROW_MAJOR_LAYOUT,
            )
            for _ in range(HALVES)
        ]
        self.addresses = np.array(
            [[chunk.buffer_address() for chunk in slot] for slot in self.slots],
            dtype=np.uint32,
        )
        # The address, first word and length of every board on the card.
        self.where = np.zeros(((ticks + 1) * self.boards, FIELDS), dtype=np.uint32)
        self.where[:, 0] = self.addresses[0, 0]
        self.kept: list[Any] = []
        self._capture(samples=samples)

    def _inputs(self, half: int) -> ttnn.Tensor:
        return gather_boards(self.slots[0][0], self.index[half])

    def _capture(self, *, samples: bool) -> None:
        model = self.model
        whole = np.arange(self.boards, dtype=np.uint32).reshape(HALVES, -1)
        for half in range(HALVES):
            self._send_index(half, whole[half])
            ttnn.copy_host_to_device_tensor(
                self.host_slopes[half], self.slopes[half], cq_id=WORK
            )
        ttnn.synchronize_device(self.mesh)

        def answer(half: int) -> ttnn.Tensor:
            out = model.answer(self._inputs(half))
            return ttnn.untilize(out, use_multicore=True, memory_config=DRAM)

        def learn(half: int) -> tuple[ttnn.Tensor, list[Any]]:
            tape: list[Any] = []
            out = model.forward(self._inputs(half), tape)
            return ttnn.untilize(out, use_multicore=True, memory_config=DRAM), tape

        def backward(half: int, tape: list[Any]) -> dict[str, ttnn.Tensor]:
            return model.backward(
                list(tape), model.tiles(self.slopes[half]), lambda: self._inputs(half)
            )

        def reduce(
            grads: list[dict[str, ttnn.Tensor]],
        ) -> tuple[list[ttnn.Tensor], ttnn.Tensor]:
            return model.reduce_and_norm(*grads)

        # Every program has to exist before the first trace.
        warm = [answer(0), learn(0)]
        first = backward(0, warm[1][1])
        stacked, norm = reduce([first, first])
        model.optimizer_step(
            stacked, norm, rate=0.0, max_norm=1.0, samples=[] if samples else None
        )
        model.use_average()
        model.use_weights()
        ttnn.synchronize_device(self.mesh)
        del warm, first, stacked, norm

        def capture(run: Callable[[], Any]) -> tuple[Any, Any]:
            trace = ttnn.begin_trace_capture(self.mesh, cq_id=WORK)
            result = run()
            ttnn.end_trace_capture(self.mesh, trace, cq_id=WORK)
            # Later traces must not reuse what an earlier one leaves for them.
            self.kept.append(result)
            return trace, result

        halves = range(HALVES)
        self.answers = [capture(lambda h=h: answer(h)) for h in halves]
        self.learns = [capture(lambda h=h: learn(h)) for h in halves]
        self.backwards = [
            capture(lambda h=h: backward(h, self.learns[h][1][1])) for h in halves
        ]
        self.reduce_trace, (self.stacked, self.norm) = capture(
            lambda: reduce([grads for _, grads in self.backwards])
        )

    def release(self) -> None:
        for trace, _ in [*self.answers, *self.learns, *self.backwards]:
            ttnn.release_trace(self.mesh, trace)
        ttnn.release_trace(self.mesh, self.reduce_trace)
        self.kept.clear()
        del self.answers, self.learns, self.backwards, self.stacked, self.norm

    def _send_index(self, half: int, wanted: Numbers) -> None:
        """Sends where the wanted boards are. Each chip can only read its own."""
        chip = wanted % self.boards // self.share % self.chips
        if (chip != np.arange(len(wanted)) // self.share).any():
            raise ValueError("a batch asks a chip for a board that the other one holds")
        table = torch.from_numpy(
            self.where[wanted].reshape(self.chips, 1, 1, FIELDS * self.share)
        )
        host = ttnn.from_torch(
            table,
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            mesh_mapper=mapper(self.mesh, shard=0),
        )
        ttnn.copy_host_to_device_tensor(host, self.index[half], cq_id=MOVE)

    def _after(self, first: int, then: int) -> None:
        ttnn.wait_for_event(then, ttnn.record_event(self.mesh, first))

    def _read(self, half: int, out: ttnn.Tensor, queue: int) -> Any:
        """Starts to copy outputs to shared memory and returns the event of their arrival."""
        ttnn.copy_device_to_host_tensor(
            out, self.host_outputs[half], blocking=False, cq_id=queue
        )
        return ttnn.record_event(self.mesh, queue)

    def play(self, tick: int, half: int, chunks: int) -> Any:
        """Keeps the inputs of a half as `tick` and starts to answer them.

        Returns the event after which the outputs are in shared memory.
        """
        slot = tick * HALVES + half
        for source, target in zip(
            self.host_chunks[half][:chunks], self.slots[slot], strict=False
        ):
            ttnn.copy_host_to_device_tensor(source, target, cq_id=MOVE)
        size = self.boards // HALVES
        base = tick * self.boards + half * size
        chunk, first, words = self.fields[half].T
        self.where[base : base + size] = np.stack(
            [self.addresses[slot][chunk], first, words], axis=1
        )
        self._send_index(half, np.arange(base, base + size, dtype=np.uint32))
        self._after(MOVE, WORK)
        trace, out = self.answers[half]
        ttnn.execute_trace(self.mesh, trace, cq_id=WORK, blocking=False)
        # A read on the other queue would hold back the inputs of the other half.
        return self._read(half, out, WORK)

    def learn(self, batch: int) -> list[Any]:
        """Starts the forward passes of a batch of `order`, and returns an event per half."""
        base = batch * self.boards
        wanted = self.order[base : base + self.boards].reshape(HALVES, -1)
        for half in range(HALVES):
            self._send_index(half, wanted[half])
        self._after(MOVE, WORK)
        done = []
        for trace, _ in self.learns:
            ttnn.execute_trace(self.mesh, trace, cq_id=WORK, blocking=False)
            done.append(ttnn.record_event(self.mesh, WORK))
        # One half can leave while the card computes the next.
        events = []
        for half, (_, (out, _)) in enumerate(self.learns):
            ttnn.wait_for_event(MOVE, done[half])
            events.append(self._read(half, out, MOVE))
        return events

    def backward(self, half: int) -> None:
        """Starts the backward pass from the slopes in shared memory."""
        ttnn.copy_host_to_device_tensor(
            self.host_slopes[half], self.slopes[half], cq_id=MOVE
        )
        self._after(MOVE, WORK)
        ttnn.execute_trace(
            self.mesh, self.backwards[half][0], cq_id=WORK, blocking=False
        )

    def update(
        self, rate: float, max_norm: float, keep: float, samples: list[Sample] | None
    ) -> float:
        """Adds both halves and both chips and updates the weights."""
        ttnn.execute_trace(self.mesh, self.reduce_trace, cq_id=WORK, blocking=False)
        return self.model.optimizer_step(
            self.stacked,
            self.norm,
            rate=rate,
            max_norm=max_norm,
            keep=keep,
            samples=samples,
        )
