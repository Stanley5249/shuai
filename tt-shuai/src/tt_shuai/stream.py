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
from tt_shuai.shape import INPUTS, OUTPUTS, TOKENS

HALVES = 2
WORK, MOVE = 0, 1
type Numbers = npt.NDArray[np.uint32]


class Stream:
    """Traces and buffers for rounds of `ticks` ticks.

    Board `b` of a tick is in half `b // 512`, and in each half the first 256 boards are on
    chip 0. `order` holds `tick * boards + b` for every place of every batch.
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
        self.boards = inputs.shape[0] // TOKENS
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

        self.host_inputs = host(inputs)
        self.host_outputs = host(outputs)
        self.host_slopes = host(slopes)
        self.slots = [device(INPUTS) for _ in range(HALVES * (ticks + 1))]
        self.slopes = [device(OUTPUTS) for _ in range(HALVES)]
        self.index = [
            allocate(
                (1, 1, 1, 2 * self.share),
                ttnn.uint32,
                mesh,
                layout=ttnn.ROW_MAJOR_LAYOUT,
            )
            for _ in range(HALVES)
        ]
        self.addresses = np.array(
            [slot.buffer_address() for slot in self.slots], dtype=np.uint32
        )
        self.pending: list[Any] = [None] * HALVES
        self.kept: list[Any] = []
        self._capture(samples=samples)

    def _inputs(self, half: int) -> ttnn.Tensor:
        return gather_boards(self.slots[0], self.index[half])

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
        spot = wanted % self.boards
        slot = wanted // self.boards * HALVES + spot // (self.boards // HALVES)
        chip = spot // self.share % self.chips
        if (chip != np.arange(len(wanted)) // self.share).any():
            raise ValueError("a batch asks a chip for a board that the other one holds")
        pairs = np.stack([self.addresses[slot], spot % self.share], axis=1)
        table = torch.from_numpy(
            pairs.astype(np.uint32).reshape(self.chips, 1, 1, 2 * self.share)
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

    def _forward(self, half: int, trace: Any, out: ttnn.Tensor) -> None:
        self._after(MOVE, WORK)
        ttnn.execute_trace(self.mesh, trace, cq_id=WORK, blocking=False)
        self.pending[half] = out, ttnn.record_event(self.mesh, WORK)

    def play(self, tick: int, half: int) -> None:
        """Keeps the inputs of a half as `tick` and starts to answer them."""
        slot = tick * HALVES + half
        ttnn.copy_host_to_device_tensor(
            self.host_inputs[half], self.slots[slot], cq_id=MOVE
        )
        size = self.boards // HALVES
        base = tick * self.boards + half * size
        self._send_index(half, np.arange(base, base + size, dtype=np.uint32))
        trace, out = self.answers[half]
        self._forward(half, trace, out)

    def learn(self, batch: int, half: int) -> None:
        """Starts the forward pass of half a batch of `order`."""
        size = self.boards // HALVES
        base = batch * self.boards + half * size
        self._send_index(half, self.order[base : base + size])
        trace, (out, _) = self.learns[half]
        self._forward(half, trace, out)

    def wait(self, half: int) -> None:
        """Blocks until the outputs of a half are in shared memory.

        The read starts here, because it would hold back the writes of the other half.
        """
        out, done = self.pending[half]
        ttnn.wait_for_event(MOVE, done)
        ttnn.copy_device_to_host_tensor(
            out, self.host_outputs[half], blocking=True, cq_id=MOVE
        )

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
