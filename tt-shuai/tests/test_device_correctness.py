"""Device correctness tests comparing TT-native ops, optimizer, and full model against CPU FP32 reference."""

from pathlib import Path

import pytest
import torch
import ttnn

from tt_shuai.mesh import BF16, DRAM, FP32, MeshContext, first, gather_host, upload
from tt_shuai.model import ShuaiModel
from tt_shuai.ops.optimizer import (
    StateLayout,
    adamw_ema_step,
    state_to_bf16,
    step_settings,
)
from tt_shuai.reference import (
    OptimizerConfig,
    ReferenceOptimizer,
    forward_backward_reference,
    imagine_reference,
    represent_reference,
)
from tt_shuai.shape import (
    DEFAULT_SHAPE,
    INPUTS,
    OUTPUTS,
    TOKENS,
    Shape,
    flatten_weights,
    random_weights,
    unflatten_weights,
)
from tt_shuai.stream import DreamMemory

pytestmark = pytest.mark.device


@pytest.fixture(scope="module")
def mesh():
    with MeshContext(chips=2, trace_region_size=256_000_000) as device:
        yield device


def test_adamw_ema_kernel_matches_cpu_reference(mesh: ttnn.MeshDevice):
    """Compares 5 steps of fused Metalium AdamW+EMA+BF16 refresh (with clipping) against CPU FP32."""
    shape = Shape(width=64, layers=1, heads=2, hidden=128)
    layout = StateLayout(shape)
    init = random_weights(shape, seed=42)
    ref = ReferenceOptimizer(shape, init, keep=0.95)
    cfg = OptimizerConfig()

    packed_init = layout.pack_host(init)
    p = upload(mesh, packed_init, dtype=FP32)
    avg = upload(mesh, packed_init, dtype=FP32)
    m = upload(mesh, torch.zeros_like(packed_init), dtype=FP32)
    v = upload(mesh, torch.zeros_like(packed_init), dtype=FP32)
    w_bf16 = {
        name: upload(
            mesh, torch.zeros(1, 1, rows, cols, dtype=torch.bfloat16), dtype=BF16
        )
        for name, rows, cols in shape.matrices()
    }

    gen = torch.Generator().manual_seed(99)
    for step in range(1, 6):
        grad_flat = torch.randn(shape.size(), generator=gen) * 0.2
        # Give the reference the exact BF16-quantized gradient so we isolate optimizer math error.
        grad_bf16 = grad_flat.to(torch.bfloat16).float()
        rate = 1e-3 * step
        max_norm = 0.5
        ref_norm = ref.step(grad_bf16, rate=rate, max_norm=max_norm)

        grad_mats = unflatten_weights(shape, grad_bf16)
        stacked_grads = []
        for group in layout.groups:
            cat = torch.cat([grad_mats[name] for name in group.names], dim=0)
            stacked_grads.append(
                upload(mesh, cat[None, None].to(torch.bfloat16), dtype=BF16)
            )

        adamw_ema_step(
            layout,
            p=p,
            m=m,
            v=v,
            avg=avg,
            stacked_grads=stacked_grads,
            weights_bf16=w_bf16,
            norm_sq=upload(mesh, torch.full((1, 1, 1, 1), ref_norm**2), dtype=FP32),
            settings=upload(
                mesh,
                step_settings(cfg, step=step, rate=rate, max_norm=max_norm, keep=0.95),
                dtype=ttnn.uint32,
                layout=ttnn.ROW_MAJOR_LAYOUT,
            ),
        )

    got_p = layout.unpack_host(first(p))
    got_avg = layout.unpack_host(first(avg))
    got_m = layout.unpack_host(first(m))
    got_v = layout.unpack_host(first(v))

    assert (got_p - ref.weights).norm() / ref.weights.norm() < 1e-4
    assert (got_avg - ref.average).norm() / ref.average.norm() < 1e-4
    assert (got_m - ref.first).norm() / ref.first.norm() < 1e-4
    assert (got_v - ref.second).norm() / ref.second.norm() < 1e-3

    # Verify BF16 working weights match `p` converted to BF16 (allowing 1-ULP midpoint tie differences).
    p_mats = unflatten_weights(shape, got_p)
    for name, mat in p_mats.items():
        got_w = first(w_bf16[name]).to(torch.bfloat16)[0, 0]
        exp_w = mat.to(torch.bfloat16)
        ulp_diff = (got_w.view(torch.int16) - exp_w.view(torch.int16)).abs()
        assert int(ulp_diff.max().item()) <= 1

    # Verify `state_to_bf16` switches active BF16 weights to `avg`.
    state_to_bf16(layout, avg, w_bf16)
    avg_mats = unflatten_weights(shape, got_avg)
    for name, mat in avg_mats.items():
        got_w = first(w_bf16[name]).to(torch.bfloat16)[0, 0]
        exp_w = mat.to(torch.bfloat16)
        ulp_diff = (got_w.view(torch.int16) - exp_w.view(torch.int16)).abs()
        assert int(ulp_diff.max().item()) <= 1


def test_full_model_forward_backward_multistep_and_resume(
    mesh: ttnn.MeshDevice,
    tmp_path: Path,
):
    """Verifies outputs, gradients, 2-chip reduction, multi-step AdamW+EMA, and checkpoint resume."""
    shape = DEFAULT_SHAPE
    boards_per_chip = 64
    total_boards = 2 * boards_per_chip
    init = random_weights(shape, seed=0)

    gen = torch.Generator().manual_seed(7)
    inputs_a = torch.rand(total_boards, TOKENS, INPUTS, generator=gen) * (
        torch.rand(total_boards, TOKENS, INPUTS, generator=gen) < 0.3
    )
    slopes_a = (
        torch.randn(total_boards, TOKENS, OUTPUTS, generator=gen) / boards_per_chip
    )
    inputs_b = torch.rand(total_boards, TOKENS, INPUTS, generator=gen) * (
        torch.rand(total_boards, TOKENS, INPUTS, generator=gen) < 0.3
    )
    slopes_b = (
        torch.randn(total_boards, TOKENS, OUTPUTS, generator=gen) / boards_per_chip
    )

    model = ShuaiModel(mesh, shape, keep=0.995)
    model.load_weights(init, reset_optimizer=True)

    def shard(tensor: torch.Tensor) -> ttnn.Tensor:
        return upload(
            mesh,
            tensor.reshape(2, 1, boards_per_chip * TOKENS, -1).to(torch.bfloat16),
            dtype=BF16,
            shard=0,
        )

    # Step 1: compare forward, fused answer, and reduced gradients against CPU FP32 reference.
    x_dev, g_dev = shard(inputs_a), shard(slopes_a)
    tape: list[object] = []
    out_train = model.forward(x_dev, tape)
    out_fused = model.answer(x_dev)
    grads = model.backward(tape, g_dev)
    stacked, norm_sq = model.reduce_and_norm(grads)

    ref_out, ref_grads = forward_backward_reference(shape, init, inputs_a, slopes_a)
    got_train = torch.stack([p.float() for p in gather_host(out_train)]).reshape(
        ref_out.shape
    )
    got_fused = torch.stack([p.float() for p in gather_host(out_fused)]).reshape(
        ref_out.shape
    )

    train_err = float((got_train - ref_out).norm() / ref_out.norm())
    fused_err = float((got_fused - ref_out).norm() / ref_out.norm())
    assert train_err < 0.035, f"train forward error too large: {train_err:.4f}"
    assert fused_err < 0.035, f"fused answer error too large: {fused_err:.4f}"
    assert torch.equal(got_train, got_fused), "train and answer forward diverged"

    # Verify both chips hold identical reduced gradients after `reduce_and_norm`.
    for tensor in stacked:
        c0, c1 = gather_host(tensor)
        assert torch.equal(c0, c1), "chips diverged after all_gather gradient reduction"

    ref_flat_grad = flatten_weights(shape, ref_grads)
    ref_norm = float(ref_flat_grad.double().square().sum().sqrt().item())
    tt_norm = model.optimizer_step(stacked, norm_sq, rate=4e-4, max_norm=0.5)
    assert abs(tt_norm - ref_norm) / ref_norm < 0.08

    # Compare 1-step updated weights and EMA against CPU reference optimizer.
    ref_opt = ReferenceOptimizer(shape, init, keep=0.995)
    ref_opt.step(ref_flat_grad, rate=4e-4, max_norm=0.5)
    w_step1 = model.read_weights()
    avg_step1 = model.read_average()
    assert float((w_step1 - ref_opt.weights).norm() / ref_opt.weights.norm()) < 0.01
    assert float((avg_step1 - ref_opt.average).norm() / ref_opt.average.norm()) < 0.01

    # Save checkpoint, run step 2 continuously, then restore checkpoint and replay step 2: must match identically.
    ckpt_path = tmp_path / "ckpt.safetensors"
    model.save_checkpoint(ckpt_path)

    x2_dev, g2_dev = shard(inputs_b), shard(slopes_b)
    tape2: list[object] = []
    model.forward(x2_dev, tape2)
    grads2 = model.backward(tape2, g2_dev)
    stacked2, norm_sq2 = model.reduce_and_norm(grads2)
    model.optimizer_step(stacked2, norm_sq2, rate=4e-4, max_norm=0.5)
    w_cont = model.read_weights()
    avg_cont = model.read_average()
    m_cont, v_cont = model.read_moments()

    # Restore from checkpoint and replay step 2 on a fresh model instance.
    model2 = ShuaiModel(mesh, shape, keep=0.995)
    model2.load_checkpoint(ckpt_path)
    assert model2.steps == 1
    tape2b: list[object] = []
    model2.forward(x2_dev, tape2b)
    grads2b = model2.backward(tape2b, g2_dev)
    stacked2b, norm_sq2b = model2.reduce_and_norm(grads2b)
    model2.optimizer_step(stacked2b, norm_sq2b, rate=4e-4, max_norm=0.5)

    assert torch.equal(model2.read_weights(), w_cont)
    assert torch.equal(model2.read_average(), avg_cont)
    m_res, v_res = model2.read_moments()
    assert torch.equal(m_res, m_cont)
    assert torch.equal(v_res, v_cont)

    model2.release()
    model.release()


def test_l1_layout_matches_the_reference_and_replays(mesh: ttnn.MeshDevice):
    """Checks the sharded pass, and that a replayed trace repeats its own first answers."""
    shape = Shape(width=128, layers=6, heads=4, hidden=384)
    boards = 1024
    init = random_weights(shape, seed=3)
    gen = torch.Generator().manual_seed(8)
    inputs = torch.rand(boards, TOKENS, INPUTS, generator=gen)
    inputs = (inputs * (inputs > 0.7)).bfloat16()
    slopes = (torch.randn(boards, TOKENS, OUTPUTS, generator=gen) / boards).bfloat16()

    def send(tensor: torch.Tensor) -> ttnn.Tensor:
        rows = tensor.reshape(2, 1, boards // 2 * TOKENS, -1)
        return upload(mesh, rows, layout=ttnn.ROW_MAJOR_LAYOUT, shard=0)

    model = ShuaiModel(mesh, shape, with_optimizer=False)
    model.load_weights(init)
    x, g = send(inputs), send(slopes)
    assert model.tiles(x).is_sharded()

    def run() -> tuple[ttnn.Tensor, ttnn.Tensor, list[ttnn.Tensor]]:
        tape: list[object] = []
        answer = ttnn.to_memory_config(model.answer(model.tiles(x)), DRAM)
        out = ttnn.to_memory_config(model.forward(model.tiles(x), tape), DRAM)
        grads = model.backward(tape, model.tiles(g), lambda: model.tiles(x))
        return answer, out, model.reduce_and_norm(grads)[0]

    def read(tensors: list[ttnn.Tensor]) -> list[torch.Tensor]:
        return [torch.stack([p.float() for p in gather_host(t)]) for t in tensors]

    answer, out, stacked = run()
    first_run = read([answer, out, *stacked])
    del answer, out, stacked
    ref_out, ref_grads = forward_backward_reference(
        shape, init, inputs.float(), slopes.float()
    )
    assert torch.equal(first_run[0], first_run[1])
    got = first_run[0].reshape(ref_out.shape)
    assert (got - ref_out).norm() / ref_out.norm() < 0.035
    for group, grads in zip(model.layout.groups, first_run[2:], strict=True):
        assert torch.equal(grads[0], grads[1])
        ref = torch.cat([ref_grads[name] for name in group.names])
        error = (grads[0].reshape(ref.shape) - ref).norm() / ref.norm()
        assert error < 0.15, f"gradient error {error:.4f} at width {group.columns}"

    trace = ttnn.begin_trace_capture(mesh, cq_id=0)
    answer, out, stacked = run()
    ttnn.end_trace_capture(mesh, trace, cq_id=0)
    for _ in range(3):
        ttnn.execute_trace(mesh, trace, cq_id=0, blocking=True)
    for before, after in zip(first_run, read([answer, out, *stacked]), strict=True):
        assert torch.equal(before, after)
    ttnn.release_trace(mesh, trace)
    model.release()


def test_matrix_statistics_match_fp32_state(mesh: ttnn.MeshDevice):
    shape = DEFAULT_SHAPE
    model = ShuaiModel(mesh, shape, keep=0.995)
    initial = random_weights(shape, seed=41)
    initial[: INPUTS * shape.width] = 0
    model.load_weights(initial, reset_optimizer=True)
    gen = torch.Generator().manual_seed(45)
    gradients = {}
    for name, rows, columns in shape.matrices():
        grad = torch.randn((1, 1, rows, columns), generator=gen).bfloat16()
        grad[:, :, ::3, ::2] = 0
        if name == "place":
            grad.zero_()
        gradients[name] = upload(mesh, grad, dtype=BF16)
    stacked, norm_sq = model.reduce_and_norm(gradients)
    samples = []
    norm = model.optimizer_step(
        stacked, norm_sq, rate=0.001, max_norm=0.5, samples=samples
    )
    updated = model.read_weights()
    assert len(samples) == len(shape.matrices())
    energy = 0.0
    for row in samples:
        name = row["matrix"]
        start, end = shape.spans()[name]
        old = initial[start:end]
        grad = first(gradients[name]).float() * 2
        assert row["gradient_l2"] == pytest.approx(grad.norm().item(), rel=0.002)
        assert row["max_abs"] == grad.abs().max().item()
        assert row["zero_ratio"] == pytest.approx(
            (grad == 0).float().mean().item(), abs=1e-6
        )
        if old.norm().item():
            ratio = (updated[start:end] - old).norm() / old.norm()
            assert row["update_ratio"] == pytest.approx(ratio.item(), rel=0.002)
        else:
            assert row["update_ratio"] is None
        energy += row["gradient_l2"] ** 2
    assert energy**0.5 == pytest.approx(norm, rel=0.002)
    model.release()


def test_imagined_steps_match_the_reference(mesh: ttnn.MeshDevice):
    """Checks the unrolled dynamics against autograd, with weights that several steps share."""
    shape = Shape(width=128, layers=2, heads=4, hidden=384, dynamics=1)
    boards, steps, pull = 256, 3, 40.0
    init = random_weights(shape, seed=5)
    gen = torch.Generator().manual_seed(6)
    inputs = torch.rand(boards, TOKENS, INPUTS, generator=gen)
    inputs = (inputs * (inputs > 0.7)).bfloat16()
    moves = [
        (torch.rand(boards, TOKENS, INPUTS, generator=gen) > 0.99).bfloat16()
        for _ in range(steps)
    ]
    slopes = [
        (torch.randn(boards, TOKENS, columns, generator=gen) / boards).bfloat16()
        for columns in DreamMemory.columns(steps)
    ]

    def send(tensor: torch.Tensor) -> ttnn.Tensor:
        rows = tensor.reshape(2, 1, boards // 2 * TOKENS, -1)
        return upload(mesh, rows, layout=ttnn.ROW_MAJOR_LAYOUT, shard=0)

    futures = [inputs.roll(k + 1, dims=0) for k in range(steps)]
    model = ShuaiModel(mesh, shape, with_optimizer=False)
    model.load_weights(init)
    x, acts, g = send(inputs), list(map(send, moves)), list(map(send, slopes))
    goals = [model.represent(model.tiles(send(future))) for future in futures]
    tape: list[object] = []
    outs = model.imagine(model.tiles(x), lambda k: model.tiles(acts[k]), steps, tape)
    grads = model.imagine_backward(
        tape,
        g,
        lambda: model.tiles(x),
        lambda k: model.tiles(acts[k]),
        goals=goals,
        pull=pull,
    )
    assert not tape
    ref_goals = [represent_reference(shape, init, future) for future in futures]
    ref_outs, ref_grads = imagine_reference(
        shape, init, inputs, moves, slopes, goals=ref_goals, pull=pull
    )
    for place, (out, ref) in enumerate(zip(outs, ref_outs, strict=True)):
        got = torch.cat([part.float() for part in gather_host(out)]).reshape(ref.shape)
        error = (got - ref).norm() / ref.norm()
        assert error < 0.05, f"output {place} differs by {error:.4f}"
    assert grads.keys() == ref_grads.keys()
    for name, ref in ref_grads.items():
        parts = [part.float() for part in gather_host(grads[name])]
        got = torch.stack(parts).sum(0).reshape(ref.shape)
        error = (got - ref).norm() / ref.norm()
        assert error < 0.15, f"gradient of {name} differs by {error:.4f}"
    model.release()
