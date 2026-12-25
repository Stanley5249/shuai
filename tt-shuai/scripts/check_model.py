"""Checks TT-native forward, backward, reduction, and AdamW+EMA accuracy against CPU FP32."""

import argparse

import torch

from tt_shuai.mesh import BF16, MeshContext, gather_host, upload
from tt_shuai.model import ShuaiModel
from tt_shuai.reference import ReferenceOptimizer, forward_backward_reference
from tt_shuai.shape import (
    DEFAULT_SHAPE,
    INPUTS,
    OUTPUTS,
    TOKENS,
    flatten_weights,
    random_weights,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare TT-native Shuai against CPU FP32 reference."
    )
    parser.add_argument("--boards", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    shape = DEFAULT_SHAPE
    boards_per_chip = args.boards // 2
    weights = random_weights(shape, seed=args.seed)
    gen = torch.Generator().manual_seed(args.seed + 1)
    inputs = torch.rand(args.boards, TOKENS, INPUTS, generator=gen) * (
        torch.rand(args.boards, TOKENS, INPUTS, generator=gen) < 0.3
    )
    slopes = torch.randn(args.boards, TOKENS, OUTPUTS, generator=gen) / boards_per_chip

    with MeshContext(chips=2, trace_region_size=256_000_000) as mesh:
        model = ShuaiModel(mesh, shape, keep=0.995)
        model.load_weights(weights, reset_optimizer=True)

        x_dev = upload(
            mesh,
            inputs.reshape(2, 1, boards_per_chip * TOKENS, INPUTS).to(torch.bfloat16),
            dtype=BF16,
            shard=0,
        )
        g_dev = upload(
            mesh,
            slopes.reshape(2, 1, boards_per_chip * TOKENS, OUTPUTS).to(torch.bfloat16),
            dtype=BF16,
            shard=0,
        )

        tape: list[object] = []
        ans_train = model.forward(x_dev, tape)
        ans_fused = model.answer(x_dev)
        grads = model.backward(tape, g_dev)
        stacked, norm_sq = model.reduce_and_norm(grads)
        tt_norm = model.optimizer_step(stacked, norm_sq, rate=4e-4, max_norm=0.5)

        got_train = torch.stack([p.float() for p in gather_host(ans_train)]).reshape(
            args.boards, TOKENS, OUTPUTS
        )
        got_fused = torch.stack([p.float() for p in gather_host(ans_fused)]).reshape(
            args.boards, TOKENS, OUTPUTS
        )
        got_grads = {
            name: torch.stack([p.float() for p in gather_host(tensor)])
            .sum(0)
            .view(rows, cols)
            for (name, rows, cols), tensor in (
                ((n, r, c), grads[n]) for n, r, c in shape.matrices()
            )
        }
        got_w1 = model.read_weights()
        got_avg1 = model.read_average()
        model.release()

    ref_out, ref_grads = forward_backward_reference(shape, weights, inputs, slopes)
    ref_flat_grad = flatten_weights(shape, ref_grads)
    ref_opt = ReferenceOptimizer(shape, weights, keep=0.995)
    ref_norm = ref_opt.step(ref_flat_grad, rate=4e-4, max_norm=0.5)

    print(f"answers (train): {(got_train - ref_out).norm() / ref_out.norm():.4f}")
    print(f"answers (fused): {(got_fused - ref_out).norm() / ref_out.norm():.4f}")
    max_err = 0.0
    max_name = ""
    for name, ref_g in ref_grads.items():
        err = float((got_grads[name] - ref_g).norm() / ref_g.norm())
        if err > max_err:
            max_err, max_name = err, name
        if err > 0.03 or name in ("embed", "place", "answer"):
            print(f"  {name:12} {err:.4f}")
    print(f"max grad error: {max_name} = {max_err:.4f}")
    print(
        f"grad norm: tt={tt_norm:.4f} ref={ref_norm:.4f} rel={abs(tt_norm - ref_norm) / ref_norm:.4f}"
    )
    print(
        f"1-step weights rel err: {(got_w1 - ref_opt.weights).norm() / ref_opt.weights.norm():.6f}"
    )
    print(
        f"1-step average rel err: {(got_avg1 - ref_opt.average).norm() / ref_opt.average.norm():.6f}"
    )


if __name__ == "__main__":
    main()
