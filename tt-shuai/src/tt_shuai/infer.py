"""Low-latency single-chip Tenstorrent inference engine and shared-memory worker for `shuai`."""

from pathlib import Path
import sys
from typing import Any

import numpy as np
import torch
import ttnn

from tt_shuai.mesh import BF16, MeshContext, allocate
from tt_shuai.model import ShuaiModel
from tt_shuai.shape import INPUTS, OUTPUTS, TOKENS, Shape, load_safetensors


def _reply(message: str) -> None:
    sys.stdout.write(f"{message}\n")
    sys.stdout.flush()


class InferenceEngine:
    """Single-chip traced inference engine supporting batch 1 and micro-batches up to `max_batch`."""

    def __init__(
        self,
        mesh: ttnn.MeshDevice,
        shape: Shape,
        flat_weights: torch.Tensor,
        *,
        max_batch: int = 16,
        capture: bool = True,
    ) -> None:
        assert max_batch >= 1
        self.mesh = mesh
        self.shape = shape
        self.max_batch = max_batch
        self.model = ShuaiModel(mesh, shape, with_optimizer=False)
        self.model.load_weights(flat_weights, reset_optimizer=False)

        # Capture traces for power-of-two/key buckets up to max_batch so live search never recompiles.
        buckets = sorted(
            {b for b in (1, 4, 8, 16, 32, 64, 128, max_batch) if 1 <= b <= max_batch}
        )
        self._buckets = buckets
        self._host_padded: dict[int, torch.Tensor] = {
            b: torch.zeros(b, TOKENS, INPUTS, dtype=torch.bfloat16) for b in buckets
        }
        self._inputs: dict[int, ttnn.Tensor] = {}
        self._outputs: dict[int, ttnn.Tensor] = {}
        self._traces: dict[int, Any] = {}

        for batch in buckets:
            rows = batch * TOKENS
            dev_in = allocate(
                (1, 1, rows, INPUTS), BF16, mesh, layout=ttnn.ROW_MAJOR_LAYOUT
            )
            zeros = ttnn.from_torch(
                torch.zeros(1, 1, rows, INPUTS, dtype=torch.bfloat16),
                layout=ttnn.ROW_MAJOR_LAYOUT,
            )
            ttnn.copy_host_to_device_tensor(zeros, dev_in)
            self._inputs[batch] = dev_in

        # Compile every bucket BEFORE capturing the first trace to keep trace allocations safe.
        for batch in buckets:
            dev_in = self._inputs[batch]
            x = ttnn.tilize(dev_in, use_multicore=True)
            out = ttnn.untilize(self.model.answer(x), use_multicore=True)
            ttnn.synchronize_device(mesh)
            del x, out

        if capture:
            self.capture_traces()

    def capture_traces(self) -> None:
        """Captures traces for every batch bucket (must run after all device buffers are allocated)."""
        assert not self._traces
        for batch in self._buckets:
            dev_in = self._inputs[batch]
            trace = ttnn.begin_trace_capture(self.mesh, cq_id=0)
            x = ttnn.tilize(dev_in, use_multicore=True)
            out = ttnn.untilize(self.model.answer(x), use_multicore=True)
            ttnn.end_trace_capture(self.mesh, trace, cq_id=0)
            self._traces[batch] = trace
            self._outputs[batch] = out
        ttnn.synchronize_device(self.mesh)

    def release_traces(self) -> None:
        """Releases active traces so new device buffers can be safely allocated before re-capture."""
        self._outputs.clear()
        for trace in self._traces.values():
            ttnn.release_trace(self.mesh, trace)
        self._traces.clear()

    def infer(self, boards: torch.Tensor) -> torch.Tensor:
        """Evaluates `[count, TOKENS, INPUTS]` FP32/BF16 boards -> `[count, TOKENS, OUTPUTS]` FP32."""
        assert boards.ndim == 3
        count = boards.shape[0]
        assert 1 <= count <= self.max_batch
        assert boards.shape[1] == TOKENS
        assert boards.shape[2] == INPUTS

        bucket = next(b for b in self._buckets if b >= count)
        if count < bucket:
            padded = self._host_padded[bucket]
            padded[:count].copy_(boards)
            padded[count:].zero_()
            host_bf16 = padded.view(1, 1, bucket * TOKENS, INPUTS)
        else:
            host_bf16 = (
                boards.to(torch.bfloat16)
                .contiguous()
                .view(1, 1, bucket * TOKENS, INPUTS)
            )

        host_tt = ttnn.from_torch(host_bf16, layout=ttnn.ROW_MAJOR_LAYOUT)
        ttnn.copy_host_to_device_tensor(host_tt, self._inputs[bucket])
        ttnn.execute_trace(self.mesh, self._traces[bucket], cq_id=0, blocking=False)
        out = ttnn.to_torch(self._outputs[bucket]).float().view(bucket, TOKENS, OUTPUTS)
        return out[:count].contiguous()

    def release(self) -> None:
        self.release_traces()
        for dev_in in self._inputs.values():
            if dev_in.is_allocated():
                ttnn.deallocate(dev_in)
        self._inputs.clear()
        self._host_padded.clear()
        self.model.release()


def main() -> None:
    shm_path, max_batch_str, model_path = sys.argv[1:4]
    max_batch = int(max_batch_str)
    shape, flat_weights, _ = load_safetensors(Path(model_path))

    mem = np.memmap(shm_path, dtype=np.uint8, mode="r+")
    in_bytes = max_batch * TOKENS * INPUTS * 4
    out_bytes = max_batch * TOKENS * OUTPUTS * 4
    assert mem.size == in_bytes + out_bytes
    inputs = torch.frombuffer(mem[:in_bytes], dtype=torch.float32).view(
        max_batch, TOKENS, INPUTS
    )
    outputs = torch.frombuffer(mem[in_bytes:], dtype=torch.float32).view(
        max_batch, TOKENS, OUTPUTS
    )

    trace_bytes = 256_000_000 if max_batch > 16 else 128_000_000
    with MeshContext(chips=1, trace_region_size=trace_bytes) as mesh:
        engines = [InferenceEngine(mesh, shape, flat_weights, max_batch=max_batch)]
        _reply("ready")
        for raw_line in sys.stdin:
            stripped = raw_line.strip()
            if not stripped:
                continue
            parts = stripped.split(maxsplit=1)
            cmd = parts[0]
            if cmd == "infer":
                if len(parts) < 2:
                    raise ValueError("infer requires count")
                infer_args = parts[1].split()
                count = int(infer_args[0])
                slot = int(infer_args[1]) if len(infer_args) > 1 else 0
                if not 0 <= slot < len(engines):
                    raise ValueError(f"invalid infer slot: {slot}")
                result = engines[slot].infer(inputs[:count])
                outputs[:count].copy_(result)
                _reply("done")
            elif cmd == "load":
                if len(parts) < 2:
                    raise ValueError("load requires model path")
                extra_shape, extra_weights, _ = load_safetensors(Path(parts[1]))
                slot = len(engines)
                # Release all active traces BEFORE allocating new model/input DRAM buffers;
                # otherwise TTNN trace allocations overlap and corrupt slot >= 1 outputs.
                for engine in engines:
                    engine.release_traces()
                ttnn.synchronize_device(mesh)
                engines.append(
                    InferenceEngine(
                        mesh,
                        extra_shape,
                        extra_weights,
                        max_batch=max_batch,
                        capture=False,
                    )
                )
                for engine in engines:
                    engine.capture_traces()
                _reply(f"loaded {slot}")
            else:
                raise ValueError(f"unknown infer worker command: {cmd}")
        for engine in engines:
            engine.release()


if __name__ == "__main__":
    main()
