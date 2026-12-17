import pytest
import torch

from flash_attn.cute.interface import flash_attn_func, flash_attn_varlen_func


def _require_sm100():
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    major, _ = torch.cuda.get_device_capability()
    if major not in (10, 11):
        pytest.skip(f"SM100/SM110 required, got SM{major}x")


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("head_dim", [64, 128, 256])
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("num_splits", [1, 4])
@pytest.mark.parametrize("pack_gqa", [False, True])
def test_dense_fp32_out_dtype(dtype, head_dim, causal, num_splits, pack_gqa):
    """FP32 output preserves accumulator precision across dense shapes, splits, and backward."""
    _require_sm100()
    torch.manual_seed(0)
    q = torch.randn(2, 256, 8, head_dim, device="cuda", dtype=dtype, requires_grad=True)
    k = torch.randn(2, 256, 2, head_dim, device="cuda", dtype=dtype, requires_grad=True)
    v = torch.randn(2, 256, 2, head_dim, device="cuda", dtype=dtype, requires_grad=True)

    out_native, _ = flash_attn_func(
        q, k, v, causal=causal, num_splits=num_splits, pack_gqa=pack_gqa
    )
    out_fp32, _ = flash_attn_func(
        q, k, v, causal=causal, num_splits=num_splits, pack_gqa=pack_gqa, out_dtype=torch.float32
    )
    assert out_fp32.dtype == torch.float32
    assert torch.isfinite(out_fp32).all()

    ref = torch.nn.functional.scaled_dot_product_attention(
        q.float().transpose(1, 2),
        k.float().transpose(1, 2).repeat_interleave(4, dim=1),
        v.float().transpose(1, 2).repeat_interleave(4, dim=1),
        is_causal=causal,
    ).transpose(1, 2)
    err_native = (out_native.float() - ref).abs().max().item()
    err_fp32 = (out_fp32 - ref).abs().max().item()
    assert err_fp32 <= err_native

    if num_splits == 1:
        dout = torch.randn_like(out_fp32)
        dq, dk, dv = torch.autograd.grad(out_fp32, (q, k, v), dout)
        assert dq.dtype == dtype and dk.dtype == dtype and dv.dtype == dtype
        assert torch.isfinite(dq).all() and torch.isfinite(dk).all() and torch.isfinite(dv).all()


@pytest.mark.parametrize("head_dim", [64, 128, 256])
def test_varlen_fp32_out_dtype(head_dim):
    """Varlen forward and backward accept out_dtype=torch.float32."""
    _require_sm100()
    torch.manual_seed(0)
    q = torch.randn(512, 12, head_dim, device="cuda", dtype=torch.float16, requires_grad=True)
    k = torch.randn(512, 4, head_dim, device="cuda", dtype=torch.float16, requires_grad=True)
    v = torch.randn(512, 4, head_dim, device="cuda", dtype=torch.float16, requires_grad=True)
    cu = torch.tensor([0, 192, 512], device="cuda", dtype=torch.int32)

    out_fp32, _ = flash_attn_varlen_func(
        q, k, v,
        cu_seqlens_q=cu, cu_seqlens_k=cu,
        max_seqlen_q=320, max_seqlen_k=320,
        causal=True, out_dtype=torch.float32,
    )
    assert out_fp32.dtype == torch.float32
    assert torch.isfinite(out_fp32).all()

    dq, dk, dv = torch.autograd.grad(out_fp32, (q, k, v), torch.randn_like(out_fp32))
    assert dq.dtype == torch.float16
    assert torch.isfinite(dq).all() and torch.isfinite(dk).all() and torch.isfinite(dv).all()


def test_invalid_out_dtype_raises():
    """Unsupported out_dtype values fail loudly with ValueError."""
    _require_sm100()
    q = torch.randn(1, 64, 4, 128, device="cuda", dtype=torch.float16)
    k = torch.randn(1, 64, 4, 128, device="cuda", dtype=torch.float16)
    v = torch.randn(1, 64, 4, 128, device="cuda", dtype=torch.float16)
    with pytest.raises(ValueError, match="Unsupported out_dtype"):
        flash_attn_func(q, k, v, out_dtype=torch.bfloat16)
