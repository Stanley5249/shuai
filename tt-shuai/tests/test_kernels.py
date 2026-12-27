"""Device unit tests for custom Metalium C++ kernels against FP32 PyTorch reference."""

import pytest
import torch
import ttnn

from tt_shuai.mesh import BF16, BFP8, MeshContext, first, free, upload
from tt_shuai.ops.attention import attn_bwd, attn_fwd
from tt_shuai.ops.norm import rms_norm_bwd, rms_norm_fwd
from tt_shuai.ops.outer import outer_product
from tt_shuai.reference import rms_norm_ref
from tt_shuai.shape import TOKENS

pytestmark = pytest.mark.device


@pytest.fixture(scope="module")
def mesh():
    with MeshContext(chips=1, trace_region_size=64_000_000) as device:
        yield device


@pytest.mark.parametrize("has_residual", [False, True])
def test_rms_norm_fwd_and_bwd_match_fp32_reference(
    mesh: ttnn.MeshDevice,
    has_residual: bool,
):
    gen = torch.Generator().manual_seed(17 if has_residual else 13)
    rows, width = 256, 256
    x_h = torch.randn(1, 1, rows, width, generator=gen)
    dx_h = torch.randn(1, 1, rows, width, generator=gen) * 0.5
    grad_h = torch.randn(1, 1, rows, width, generator=gen)
    res_g_h = torch.randn(1, 1, rows, width, generator=gen) * 0.5

    x_ref = (x_h + dx_h) if has_residual else x_h
    x_ref = x_ref.clone().detach().requires_grad_(True)
    y_ref = rms_norm_ref(x_ref)
    y_ref.backward(grad_h)
    assert x_ref.grad is not None
    gx_ref = x_ref.grad + (res_g_h if has_residual else 0.0)

    x_dev = upload(mesh, x_h.to(torch.bfloat16), dtype=BF16)
    dx_dev = upload(mesh, dx_h.to(torch.bfloat16), dtype=BFP8) if has_residual else None
    norm_dev, x_sum_dev, inv_rms_dev = rms_norm_fwd(
        x_dev, residual=dx_dev, out_dtype=BFP8, emit_scale=True
    )
    assert inv_rms_dev is not None
    got_norm = first(norm_dev).float()
    assert float((got_norm - y_ref.detach()).norm() / y_ref.detach().norm()) < 0.015
    if has_residual:
        assert x_sum_dev is not None
        got_x_sum = first(x_sum_dev).float()
        assert float((got_x_sum - x_ref.detach()).norm() / x_ref.detach().norm()) < 0.01

    grad_dev = upload(mesh, grad_h.to(torch.bfloat16), dtype=BF16)
    res_g_dev = (
        upload(mesh, res_g_h.to(torch.bfloat16), dtype=BF16) if has_residual else None
    )
    gx_dev = rms_norm_bwd(
        norm_dev, inv_rms_dev, grad_dev, residual=res_g_dev, out_dtype=BF16
    )
    got_gx = first(gx_dev).float()
    err = float((got_gx - gx_ref).norm() / gx_ref.norm())
    assert err < 0.015, f"rms_norm_bwd error {err:.4f} (residual={has_residual})"

    free(x_dev, dx_dev, norm_dev, x_sum_dev, inv_rms_dev, grad_dev, res_g_dev, gx_dev)


@pytest.mark.parametrize("boards", [1, 16])
def test_attn_fwd_and_bwd_match_fp32_reference(
    mesh: ttnn.MeshDevice,
    boards: int,
):
    gen = torch.Generator().manual_seed(23 + boards)
    heads = 8
    head_dim = 32
    width = heads * head_dim
    rows = boards * TOKENS

    qkv_h = torch.randn(boards, TOKENS, 3 * width, generator=gen) * 0.8
    do_h = torch.randn(boards, TOKENS, width, generator=gen)

    qkv_ref = qkv_h.clone().detach().requires_grad_(True)
    q, k, v = (
        part.view(boards, TOKENS, heads, head_dim).transpose(1, 2)
        for part in qkv_ref.chunk(3, dim=-1)
    )
    scores = (q @ k.mT) * (head_dim**-0.5)
    probs = scores.softmax(dim=-1)
    out_ref = (probs @ v).transpose(1, 2).flatten(2)
    out_ref.backward(do_h)
    assert qkv_ref.grad is not None

    qkv_dev = upload(
        mesh, qkv_h.reshape(1, 1, rows, 3 * width).to(torch.bfloat16), dtype=BFP8
    )
    do_dev = upload(
        mesh, do_h.reshape(1, 1, rows, width).to(torch.bfloat16), dtype=BF16
    )

    out_dev = attn_fwd(qkv_dev, heads=heads, out_dtype=BFP8)
    got_out = first(out_dev).float().reshape(boards, TOKENS, width)
    fwd_err = float((got_out - out_ref.detach()).norm() / out_ref.detach().norm())
    assert fwd_err < 0.02, f"attn_fwd error {fwd_err:.4f}"

    dqkv_dev = attn_bwd(qkv_dev, do_dev, heads=heads, out_dtype=BFP8)
    got_dqkv = first(dqkv_dev).float().reshape(boards, TOKENS, 3 * width)
    bwd_err = float((got_dqkv - qkv_ref.grad).norm() / qkv_ref.grad.norm())
    assert bwd_err < 0.03, f"attn_bwd error {bwd_err:.4f}"

    free(qkv_dev, do_dev, out_dev, dqkv_dev)


@pytest.mark.parametrize(
    ("m_dim", "n_dim"),
    [(256, 768), (768, 256), (512, 256), (256, 96)],
)
def test_outer_product_matches_fp32_reference(
    mesh: ttnn.MeshDevice,
    m_dim: int,
    n_dim: int,
):
    gen = torch.Generator().manual_seed(31 + m_dim + n_dim)
    rows = 4096
    x_h = torch.randn(rows, m_dim, generator=gen) * 0.5
    g_h = torch.randn(rows, n_dim, generator=gen) * 0.5
    ref = x_h.T @ g_h

    x_dtype = BF16 if m_dim == 512 else BFP8
    g_dtype = BFP8 if n_dim == 768 else BF16
    x_dev = upload(mesh, x_h[None, None].to(torch.bfloat16), dtype=x_dtype)
    g_dev = upload(mesh, g_h[None, None].to(torch.bfloat16), dtype=g_dtype)

    out_dev = outer_product(x_dev, g_dev, out_dtype=BF16)
    got = first(out_dev).float()[0, 0]
    err = float((got - ref).norm() / ref.norm())
    assert err < 0.015, f"outer_product ({m_dim}x{n_dim}) error {err:.4f}"

    free(x_dev, g_dev, out_dev)
