"""Overlaps PPO play and learning with the host.

Observations stay on the card after play, so learning only sends which boards it wants. Each
batch runs as two halves. The host works on one half while the card computes the other.
"""

from collections.abc import Callable
import dataclasses
import math
from typing import Any

import numpy as np
import numpy.typing as npt
import torch
import ttnn

from tt_shuai.diagnostics import Sample, matrix_statistics
from tt_shuai.mesh import BF16, DRAM, allocate, free, mapper
from tt_shuai.model import SUM, ShuaiModel
from tt_shuai.ops.gather import gather_boards
from tt_shuai.shape import FORESIGHT, OUTPUTS, TOKENS
from tt_shuai.sparse import CHUNK, CHUNK_PAGES, CHUNKS, FIELDS, PAGE

# Words of the moves of one step: the numbers that all tokens share, and two entries per player.
MOVE_WORDS = 32
MOVE_ENTRIES = 4

HALVES = 2
# One of so many boards of each half also gets an answer from the rival. Each core gathers an equal
# run of boards, so a chip needs a multiple of 64. `device.rs` agrees.
RIVAL_STRIDE = 4
# Numbers of a page of answers. A page of one token is so small that the read takes twice as long.
PAGE_NUMBERS = 16 * OUTPUTS
WORK, MOVE = 0, 1
type Numbers = npt.NDArray[np.uint32]


def leave_answers(out: ttnn.Tensor) -> ttnn.Tensor:
    """Stores answers in the order of the tokens, in pages that the host reads quickly."""
    rows = ttnn.untilize(out, use_multicore=True, memory_config=DRAM)
    count = int(rows.shape[-2]) * int(rows.shape[-1])
    return ttnn.reshape(rows, (1, 1, count // PAGE_NUMBERS, PAGE_NUMBERS))


@dataclasses.dataclass
class DreamMemory:
    """Shared memory for the boards of each batch that also learn to imagine `steps` ticks.

    `moves` holds `[batches, chips, steps, boards / chips, MOVE_WORDS]` words, and `order` the
    first decision of each board and the real positions after it. Outputs and slopes hold the foresight of the first position,
    and then the answers and foresight after each step.
    """

    steps: int
    boards: int
    moves: torch.Tensor
    order: Numbers
    outputs: torch.Tensor
    slopes: torch.Tensor
    latent: float = 0.0

    @staticmethod
    def columns(steps: int) -> list[int]:
        return [FORESIGHT, *[OUTPUTS, FORESIGHT] * steps]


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
        dream: DreamMemory | None = None,
        rival: tuple[ShuaiModel, torch.Tensor] | None = None,
    ) -> None:
        self.mesh = mesh
        self.dream = dream
        self.model = model
        self.chips = int(mesh.get_num_devices())
        self.boards = outputs.shape[0] // TOKENS
        self.share = self.boards // HALVES // self.chips
        self.order = order
        rows = self.share * TOKENS

        def host(tensor: torch.Tensor, columns: int) -> list[ttnn.Tensor]:
            """Wraps each half of the shared memory without a copy."""
            return [
                ttnn.from_torch(
                    half.view(self.chips, 1, -1, columns),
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
        self.host_outputs = host(outputs, PAGE_NUMBERS)
        self.host_slopes = host(slopes, OUTPUTS)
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
        self.host_index = [self._shared_fields(self.share) for _ in range(HALVES)]
        self.addresses = np.array(
            [[chunk.buffer_address() for chunk in slot] for slot in self.slots],
            dtype=np.uint32,
        )
        # The address, first word and length of every board on the card.
        self.where = np.zeros(((ticks + 1) * self.boards, FIELDS), dtype=np.uint32)
        self.where[:, 0] = self.addresses[0, 0]
        # The chunks of each half that left before the rest of its observations was ready.
        self.sent: list[set[int]] = [set() for _ in range(HALVES)]
        self.kept: list[Any] = []
        self.done: list[Any] = []
        # The backward pass of each half, which still reads its index.
        self.reading: list[Any] = [None] * (HALVES + 1)
        if dream is not None:
            self._open_dream(dream)
        self.rival: ShuaiModel | None = None
        self.rival_index: list[ttnn.Tensor] = []
        self.host_rival_index: list[tuple[Numbers, ttnn.Tensor]] = []
        self.host_rival: list[ttnn.Tensor] = []
        if rival is not None:
            self.rival, memory = rival
            count = self.share // RIVAL_STRIDE
            self.rival_index = [
                allocate(
                    (1, 1, 1, FIELDS * count),
                    ttnn.uint32,
                    mesh,
                    layout=ttnn.ROW_MAJOR_LAYOUT,
                )
                for _ in range(HALVES)
            ]
            self.host_rival_index = [self._shared_fields(count) for _ in range(HALVES)]
            self.host_rival = [
                ttnn.from_torch(
                    half.view(self.chips, 1, -1, PAGE_NUMBERS),
                    layout=ttnn.ROW_MAJOR_LAYOUT,
                    mesh_mapper=mapper(mesh, shard=0),
                )
                for half in memory.chunk(HALVES)
            ]
        self._capture(samples=samples)

    def _open_dream(self, dream: DreamMemory) -> None:
        mesh, chips = self.mesh, self.chips
        share = dream.boards // chips
        rows = share * TOKENS

        def host(memory: torch.Tensor) -> list[ttnn.Tensor]:
            sizes = [dream.boards * TOKENS * n for n in dream.columns(dream.steps)]
            return [
                ttnn.from_torch(
                    part.view(chips, 1, rows, -1),
                    layout=ttnn.ROW_MAJOR_LAYOUT,
                    mesh_mapper=mapper(mesh, shard=0),
                )
                for part in memory.split(sizes)
            ]

        self.dream_outputs = host(dream.outputs)
        self.host_dream_slopes = host(dream.slopes)
        self.dream_slopes = [
            allocate((1, 1, rows, columns), BF16, mesh, layout=ttnn.ROW_MAJOR_LAYOUT)
            for columns in dream.columns(dream.steps)
        ]
        pages = dream.steps * share * MOVE_WORDS // PAGE
        self.host_moves = [
            ttnn.from_torch(
                batch.reshape(chips, 1, pages, PAGE),
                layout=ttnn.ROW_MAJOR_LAYOUT,
                mesh_mapper=mapper(mesh, shard=0),
            )
            for batch in dream.moves
        ]
        self.moves = allocate(
            (1, 1, pages, PAGE), ttnn.int32, mesh, layout=ttnn.ROW_MAJOR_LAYOUT
        )
        self.dream_indices = [
            allocate(
                (1, 1, 1, FIELDS * share),
                ttnn.uint32,
                mesh,
                layout=ttnn.ROW_MAJOR_LAYOUT,
            )
            for _ in range(dream.steps + 1)
        ]
        self.move_index = []
        for step in range(dream.steps):
            fields = np.zeros((share, FIELDS), dtype=np.uint32)
            fields[:, 0] = self.moves.buffer_address()
            fields[:, 1] = (step * share + np.arange(share)) * MOVE_WORDS
            fields[:, 2] = MOVE_ENTRIES
            index = allocate(
                (1, 1, 1, FIELDS * share),
                ttnn.uint32,
                mesh,
                layout=ttnn.ROW_MAJOR_LAYOUT,
            )
            table = torch.from_numpy(
                np.tile(fields.reshape(1, 1, 1, -1), (chips, 1, 1, 1))
            )
            ttnn.copy_host_to_device_tensor(self._words(table), index, cq_id=WORK)
            self.move_index.append(index)

    def _shared_fields(self, share: int) -> tuple[Numbers, ttnn.Tensor]:
        """Returns the fields of boards and a host tensor over the same memory."""
        table = np.zeros(self.chips * share * FIELDS, dtype=np.uint32)
        return table, self._words(
            torch.from_numpy(table).view(self.chips, 1, 1, FIELDS * share)
        )

    def _words(self, table: torch.Tensor) -> ttnn.Tensor:
        return ttnn.from_torch(
            table,
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            mesh_mapper=mapper(self.mesh, shard=0),
        )

    def _inputs(self, half: int) -> ttnn.Tensor:
        boards = gather_boards(self.slots[0][0], self.index[half])
        if self.model.shape.width > 128:
            dram = ttnn.to_memory_config(boards, DRAM)
            free(boards)
            return dram
        return boards

    def _capture(self, *, samples: bool) -> None:
        model = self.model
        whole = np.arange(self.boards, dtype=np.uint32).reshape(HALVES, -1)
        for half in range(HALVES):
            self._send_index(half, whole[half])
            ttnn.copy_host_to_device_tensor(
                self.host_slopes[half], self.slopes[half], cq_id=WORK
            )
        dream = self.dream
        if dream is not None:
            share = dream.boards // self.chips
            first = np.arange(share, dtype=np.uint32)
            chips = [first + chip * self.share for chip in range(self.chips)]
            boards = np.tile(np.concatenate(chips), dream.steps + 1)
            self._send_dream(boards.astype(np.uint32), 0)
            for source, target in zip(
                self.host_dream_slopes, self.dream_slopes, strict=True
            ):
                ttnn.copy_host_to_device_tensor(source, target, cq_id=WORK)
        ttnn.synchronize_device(self.mesh)

        def dream_inputs(step: int = 0) -> ttnn.Tensor:
            boards = gather_boards(self.slots[0][0], self.dream_indices[step])
            if model.shape.width > 128:
                dram = ttnn.to_memory_config(boards, DRAM)
                free(boards)
                return dram
            return boards

        def dream_moves(step: int) -> ttnn.Tensor:
            moves = gather_boards(self.moves, self.move_index[step])
            if model.shape.width > 128:
                dram = ttnn.to_memory_config(moves, DRAM)
                free(moves)
                return dram
            return moves

        def imagine() -> tuple[list[ttnn.Tensor], list[Any], list[ttnn.Tensor]]:
            assert dream is not None
            tape: list[Any] = []
            goals: list[ttnn.Tensor] = []
            if dream.latent:
                goals = [
                    model.represent(dream_inputs(k + 1)) for k in range(dream.steps)
                ]
            outs = model.imagine(dream_inputs(), dream_moves, dream.steps, tape)
            return outs, tape, goals

        def imagine_backward(
            tape: list[Any], goals: list[ttnn.Tensor]
        ) -> dict[str, ttnn.Tensor]:
            assert dream is not None
            return model.imagine_backward(
                list(tape),
                self.dream_slopes,
                dream_inputs,
                dream_moves,
                goals=goals,
                pull=dream.latent / (dream.boards * dream.steps),
            )

        def answer(half: int) -> ttnn.Tensor:
            return leave_answers(model.answer(self._inputs(half)))

        def learn(half: int) -> tuple[ttnn.Tensor, list[Any]]:
            tape: list[Any] = []
            out = model.forward(self._inputs(half), tape)
            return leave_answers(out), tape

        def backward(half: int, tape: list[Any]) -> dict[str, ttnn.Tensor]:
            return model.backward(
                list(tape), model.tiles(self.slopes[half]), lambda: self._inputs(half)
            )

        def finish(
            grads: list[dict[str, ttnn.Tensor]],
        ) -> tuple[list[ttnn.Tensor], ttnn.Tensor]:
            stacked, norm_sq = model.reduce_and_norm(*grads)
            model.apply(stacked, norm_sq)
            return stacked, norm_sq

        def oppose(half: int) -> ttnn.Tensor:
            assert self.rival is not None
            boards = gather_boards(self.slots[0][0], self.rival_index[half])
            if self.rival.shape.width > 128:
                dram = ttnn.to_memory_config(boards, DRAM)
                free(boards)
                boards = dram
            return leave_answers(self.rival.answer(boards))

        # Every program has to exist before the first trace.
        warm = [answer(0), learn(0)]
        if self.rival is not None:
            for half in range(HALVES):
                self._send_rival(half, half * (self.boards // HALVES))
            ttnn.synchronize_device(self.mesh)
            warm.append(oppose(0))
        one = backward(0, warm[1][1])
        parts = [one, one]
        if dream is not None:
            dreamt = imagine()
            parts.append(imagine_backward(*dreamt[1:]))
            del dreamt
        model.send_settings(rate=0.0, max_norm=1.0)
        stacked, norm = finish(parts)
        if samples:
            assert model.p is not None
            matrix_statistics(model.layout, stacked, ttnn.clone(model.p), model.p, SUM)
        model.use_average()
        model.use_weights()
        ttnn.synchronize_device(self.mesh)
        del warm, one, parts, stacked, norm

        def capture(run: Callable[[], Any]) -> tuple[Any, Any]:
            trace = ttnn.begin_trace_capture(self.mesh, cq_id=WORK)
            result = run()
            ttnn.end_trace_capture(self.mesh, trace, cq_id=WORK)
            # Later traces must not reuse what an earlier one leaves for them.
            self.kept.append(result)
            return trace, result

        halves = range(HALVES)
        self.answers = [capture(lambda h=h: answer(h)) for h in halves]
        self.rivals = []
        if self.rival is not None:
            self.rivals = [capture(lambda h=h: oppose(h)) for h in halves]
        self.learns = [capture(lambda h=h: learn(h)) for h in halves]
        if dream is not None:
            self.learns.append(capture(imagine))
        self.backwards = [
            capture(lambda h=h: backward(h, self.learns[h][1][1])) for h in halves
        ]
        if dream is not None:
            self.backwards.append(
                capture(lambda: imagine_backward(*self.learns[HALVES][1][1:]))
            )
        self.finish_trace, (self.stacked, self.norm_sq) = capture(
            lambda: finish([grads for _, grads in self.backwards])
        )
        self.host_norm_sq = ttnn.allocate_tensor_on_host(self.norm_sq.spec, self.mesh)

    def release(self) -> None:
        for trace, _ in [*self.answers, *self.rivals, *self.learns, *self.backwards]:
            ttnn.release_trace(self.mesh, trace)
        ttnn.release_trace(self.mesh, self.finish_trace)
        self.kept.clear()
        del (
            self.answers,
            self.rivals,
            self.learns,
            self.backwards,
            self.stacked,
            self.norm_sq,
        )

    def _send_index(self, half: int, wanted: Numbers) -> None:
        """Sends where the wanted boards are. Each chip can only read its own."""
        chip = wanted % self.boards // self.share % self.chips
        if (chip != np.arange(len(wanted)) // self.share).any():
            raise ValueError("a batch asks a chip for a board that the other one holds")
        self._send_fields(half, self.where[wanted])

    def _send_fields(self, half: int, fields: Numbers) -> None:
        table, host = self.host_index[half]
        table[:] = fields.reshape(-1)
        if self.reading[half] is not None:
            ttnn.wait_for_event(MOVE, self.reading[half])
            self.reading[half] = None
        ttnn.copy_host_to_device_tensor(host, self.index[half], cq_id=MOVE)

    def _send_rival(self, half: int, base: int) -> None:
        size = self.boards // HALVES
        table, host = self.host_rival_index[half]
        table[:] = self.where[base : base + size][
            RIVAL_STRIDE - 1 :: RIVAL_STRIDE
        ].reshape(-1)
        ttnn.copy_host_to_device_tensor(host, self.rival_index[half], cq_id=MOVE)

    def _send_dream(self, wanted: Numbers, batch: int) -> None:
        """Sends where the first boards of a dream are, and the moves that follow."""
        assert self.dream is not None
        share = self.dream.boards // self.chips
        chip = wanted % self.boards // self.share % self.chips
        if (chip != np.arange(len(wanted)) // share % self.chips).any():
            raise ValueError("a dream starts on a board that the other chip holds")
        tables = self.where[wanted].reshape(-1, self.chips, 1, 1, FIELDS * share)
        if self.reading[HALVES] is not None:
            ttnn.wait_for_event(MOVE, self.reading[HALVES])
            self.reading[HALVES] = None
        for table, index in zip(tables, self.dream_indices, strict=True):
            ttnn.copy_host_to_device_tensor(
                self._words(torch.from_numpy(table)), index, cq_id=MOVE
            )
        ttnn.copy_host_to_device_tensor(self.host_moves[batch], self.moves, cq_id=MOVE)

    def _after(self, first: int, then: int) -> None:
        ttnn.wait_for_event(then, ttnn.record_event(self.mesh, first))

    def _read(self, half: int, out: ttnn.Tensor, queue: int) -> Any:
        """Starts to copy outputs to shared memory and returns the event of their arrival."""
        ttnn.copy_device_to_host_tensor(
            out, self.host_outputs[half], blocking=False, cq_id=queue
        )
        return ttnn.record_event(self.mesh, queue)

    def send_chunk(self, tick: int, half: int, chunk: int) -> None:
        """Sends a full chunk of `tick` while the host fills the next ones."""
        ttnn.copy_host_to_device_tensor(
            self.host_chunks[half][chunk],
            self.slots[tick * HALVES + half][chunk],
            cq_id=MOVE,
        )
        self.sent[half].add(chunk)

    def play(self, tick: int, half: int, chunks: int) -> Any:
        """Keeps the inputs of a half as `tick` and starts to answer them.

        Returns the event after which the outputs are in shared memory.
        """
        slot = tick * HALVES + half
        for chunk in range(chunks):
            if chunk not in self.sent[half]:
                self.send_chunk(tick, half, chunk)
        self.sent[half].clear()
        size = self.boards // HALVES
        base = tick * self.boards + half * size
        chunk, first, words = self.fields[half].T
        where = self.where[base : base + size]
        where[:, 0] = self.addresses[slot][chunk]
        where[:, 1] = first
        where[:, 2] = words
        self._send_fields(half, where)
        if self.rivals:
            self._send_rival(half, base)
        self._after(MOVE, WORK)
        trace, out = self.answers[half]
        ttnn.execute_trace(self.mesh, trace, cq_id=WORK, blocking=False)
        if self.rivals:
            trace, rival_out = self.rivals[half]
            ttnn.execute_trace(self.mesh, trace, cq_id=WORK, blocking=False)
            ttnn.copy_device_to_host_tensor(
                rival_out, self.host_rival[half], blocking=False, cq_id=WORK
            )
        # A read on the other queue would hold back the inputs of the other half.
        return self._read(half, out, WORK)

    def learn(self, batch: int) -> Any:
        """Starts the forward passes of a batch of `order`.

        Returns the event after which the outputs of the first half are in shared memory.
        """
        base = batch * self.boards
        wanted = self.order[base : base + self.boards].reshape(HALVES, -1)
        for half in range(HALVES):
            self._send_index(half, wanted[half])
        if self.dream is not None:
            size = self.dream.boards * (self.dream.steps + 1)
            self._send_dream(self.dream.order[batch * size :][:size], batch)
        self._after(MOVE, WORK)
        self.done = []
        for trace, _ in self.learns:
            ttnn.execute_trace(self.mesh, trace, cq_id=WORK, blocking=False)
            self.done.append(ttnn.record_event(self.mesh, WORK))
        return self._leave(0)

    def _leave(self, half: int) -> Any:
        """Reads the outputs of a half while the card computes something else."""
        ttnn.wait_for_event(MOVE, self.done[half])
        if half == HALVES:
            outs = self.learns[half][1][0]
            for out, host in zip(outs, self.dream_outputs, strict=True):
                ttnn.copy_device_to_host_tensor(out, host, blocking=False, cq_id=MOVE)
            return ttnn.record_event(self.mesh, MOVE)
        return self._read(half, self.learns[half][1][0], MOVE)

    def backward(self, half: int) -> Any:
        """Starts the backward pass from the slopes in shared memory.

        Returns the event of the outputs of the next half, if there is one. Their read waits for
        that half, so it must not come before these slopes in the queue.
        """
        pairs = (
            zip(self.host_dream_slopes, self.dream_slopes, strict=True)
            if half == HALVES
            else [(self.host_slopes[half], self.slopes[half])]
        )
        for source, target in pairs:
            ttnn.copy_host_to_device_tensor(source, target, cq_id=MOVE)
        self._after(MOVE, WORK)
        ttnn.execute_trace(
            self.mesh, self.backwards[half][0], cq_id=WORK, blocking=False
        )
        self.reading[half] = ttnn.record_event(self.mesh, WORK)
        return self._leave(half + 1) if half + 1 < len(self.learns) else None

    def update(
        self, rate: float, max_norm: float, keep: float, samples: list[Sample] | None
    ) -> Any:
        """Adds both halves and both chips and updates the weights.

        Returns the event after which `read_norm` works. The card can meanwhile take the next
        batch. Samples of the matrices make it wait.
        """
        model = self.model
        assert model.p is not None
        before = ttnn.clone(model.p) if samples is not None else None
        model.send_settings(rate=rate, max_norm=max_norm, keep=keep, queue=MOVE)
        self._after(MOVE, WORK)
        ttnn.execute_trace(self.mesh, self.finish_trace, cq_id=WORK, blocking=False)
        ttnn.copy_device_to_host_tensor(
            self.norm_sq, self.host_norm_sq, blocking=False, cq_id=WORK
        )
        event = ttnn.record_event(self.mesh, WORK)
        if samples is not None and before is not None:
            samples.extend(
                matrix_statistics(model.layout, self.stacked, before, model.p, SUM)
            )
        return event

    def read_norm(self) -> float:
        """Returns the gradient norm of the last update before clipping."""
        parts = ttnn.get_device_tensors(self.host_norm_sq)
        norm_sq = float(ttnn.to_torch(parts[0]).flatten()[0])
        if not math.isfinite(norm_sq) or norm_sq < 0.0:
            return float("nan")
        return math.sqrt(norm_sq)
