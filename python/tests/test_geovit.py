"""CPU and Wormhole N300d correctness tests for GeoViT (`spatial=True`) and wide `Stream`."""

from pathlib import Path

import numpy as np
import pytest
import torch
import ttnn

from tt_shuai.mesh import BF16, DRAM, MeshContext, first, gather_host, upload
from tt_shuai.model import ShuaiModel
from tt_shuai.reference import forward_backward_reference, forward_reference
from tt_shuai.shape import (
    INPUTS,
    OUTPUTS,
    TOKENS,
    Shape,
    load_safetensors,
    random_weights,
    save_safetensors,
)
from tt_shuai.sparse import CHUNK, CHUNKS, FIELDS
from tt_shuai.stream import HALVES, Stream


def test_geovit_cpu_shift_equivariance():
    """Interior tokens on a 2-layer GeoViT are exactly equivariant to 2D token-grid shifts."""
    shape = Shape(width=64, layers=2, heads=2, hidden=192, spatial=True)
    weights = random_weights(shape, seed=7)
    gen = torch.Generator().manual_seed(13)
    x1 = torch.zeros(1, TOKENS, INPUTS)
    t1 = 3 * 8 + 3
    t2 = 4 * 8 + 4
    x1[0, t1] = torch.randn(INPUTS, generator=gen)
    x2 = torch.zeros(1, TOKENS, INPUTS)
    x2[0, t2] = x1[0, t1]
    y1 = forward_reference(shape, weights, x1)
    y2 = forward_reference(shape, weights, x2)
    assert torch.allclose(y1[0, t1], y2[0, t2], atol=1e-5)


def test_safetensors_rejects_unknown_obs_and_preserves_spatial(tmp_path: Path):
    """Safetensors metadata rejects unknown observation schemas and round-trips `spatial`."""
    shape = Shape(width=64, layers=2, heads=2, hidden=192, spatial=True)
    weights = random_weights(shape, seed=3)
    path = tmp_path / "geovit.safetensors"
    save_safetensors(path, shape, weights, obs="v3")
    loaded_shape, loaded_weights = load_safetensors(path)
    assert loaded_shape == shape
    assert torch.equal(loaded_weights, weights)

    bad_path = tmp_path / "bad_obs.safetensors"
    save_safetensors(bad_path, shape, weights, obs="v99")
    with pytest.raises(ValueError, match="unknown observation schema"):
        load_safetensors(bad_path)


@pytest.mark.device
@pytest.mark.parametrize(
    ("width", "heads", "hidden"),
    [
        (128, 4, 384),  # L1 row-sharded path
        (256, 8, 768),  # DRAM path
    ],
)
def test_geovit_device_forward_backward_matches_cpu_reference(
    width: int, heads: int, hidden: int
):
    """Verifies GeoViT forward + backward (both L1-sharded and DRAM) on N300d against FP32 autograd."""
    shape = Shape(width=width, layers=2, heads=heads, hidden=hidden, spatial=True)
    weights = random_weights(shape, seed=19)
    boards = 512
    gen = torch.Generator().manual_seed(23)
    inputs = torch.randn(boards, TOKENS, INPUTS, generator=gen) * 0.25
    slopes = torch.randn(boards, TOKENS, OUTPUTS, generator=gen) * 0.05

    ref_out, ref_grads = forward_backward_reference(shape, weights, inputs, slopes)

    with MeshContext(chips=2, trace_region_size=256_000_000) as mesh:
        model = ShuaiModel(mesh, shape, with_optimizer=True)
        model.load_weights(weights, reset_optimizer=True)

        x_rm = upload(
            mesh,
            inputs.view(2, 1, (boards // 2) * TOKENS, INPUTS).to(torch.bfloat16),
            dtype=BF16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            shard=0,
        )
        s_rm = upload(
            mesh,
            slopes.view(2, 1, (boards // 2) * TOKENS, OUTPUTS).to(torch.bfloat16),
            dtype=BF16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            shard=0,
        )

        tape: list[object] = []
        x_tiled = model.tiles(x_rm)
        out_dev = ttnn.untilize(
            model.forward(x_tiled, tape), use_multicore=True, memory_config=DRAM
        )
        out_host = torch.cat(
            [
                part.float().view(boards // 2, TOKENS, OUTPUTS)
                for part in gather_host(out_dev)
            ],
            dim=0,
        )

        fwd_cos = torch.nn.functional.cosine_similarity(
            out_host.reshape(-1), ref_out.reshape(-1), dim=0
        ).item()
        assert fwd_cos > 0.998, f"GeoViT forward cosine {fwd_cos:.5f}"

        g_tiled = model.tiles(s_rm)
        grads = model.backward(tape, g_tiled, lambda: model.tiles(x_rm))
        stacked, norm_sq = model.reduce_and_norm(grads)

        for group, tensor in zip(model.layout.groups, stacked, strict=True):
            data = first(tensor).float()[0, 0]
            cursor = 0
            for name in group.names:
                entry = model.layout.by_name[name]
                got = data[cursor : cursor + entry.rows, : entry.columns]
                cursor += entry.rows
                exp = ref_grads[name]
                cos = torch.nn.functional.cosine_similarity(
                    got.reshape(-1), exp.reshape(-1), dim=0
                ).item()
                assert cos > 0.985, f"GeoViT grad cosine for {name} was {cos:.5f}"

        norm = model.optimizer_step(stacked, norm_sq, rate=1e-4, max_norm=0.5)
        assert norm > 0.0
        assert torch.isfinite(torch.tensor(norm))
        model.release()


@pytest.mark.device
def test_stream_supports_wide_baseline_shape_without_l1_dram_crash():
    """Verifies PPO `Stream` captures and steps cleanly for `width=256` (DRAM fallback)."""
    shape = Shape(width=256, layers=2, heads=8, hidden=768, spatial=True)
    weights = random_weights(shape, seed=31)
    boards = 1024
    ticks = 2
    rows = boards * TOKENS
    words = HALVES * CHUNKS * 2 * CHUNK
    inputs = torch.zeros(rows, INPUTS, dtype=torch.bfloat16)
    flat = inputs.view(torch.int32).flatten()
    fields = (
        flat[words:]
        .numpy()
        .view(np.uint32)[: boards * FIELDS]
        .reshape(HALVES, -1, FIELDS)
    )
    fields[:, :, 0] = 0
    fields[:, :, 1] = 0
    fields[:, :, 2] = 0
    outputs = torch.zeros(rows, OUTPUTS, dtype=torch.bfloat16)
    slopes = torch.full((rows, OUTPUTS), 0.01, dtype=torch.bfloat16)
    order = np.arange(ticks * boards, dtype=np.uint32)

    with MeshContext(chips=2, trace_region_size=256_000_000, queues=2) as mesh:
        model = ShuaiModel(mesh, shape, with_optimizer=True)
        model.load_weights(weights, reset_optimizer=True)
        stream = Stream(
            mesh,
            model,
            ticks,
            inputs=inputs,
            outputs=outputs,
            slopes=slopes,
            order=order,
            samples=False,
        )
        for tick in range(ticks):
            for half in range(HALVES):
                ttnn.event_synchronize(stream.play(tick, half, 1))
        ttnn.event_synchronize(stream.learn(0))
        ev = stream.backward(0)
        assert ev is not None
        ttnn.event_synchronize(ev)
        stream.backward(1)
        ttnn.event_synchronize(stream.update(1e-4, 0.5, 0.998, None))
        norm = stream.read_norm()
        assert norm >= 0.0
        assert torch.isfinite(torch.tensor(norm))
        stream.release()
        model.release()
