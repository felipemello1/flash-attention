import pytest
import torch

from flash_attn.cute.config import FwdHeuristicInputs, select_fwd_config, validate_fwd_config
from flash_attn.cute.interface import flash_attn_func, flash_attn_varlen_func


def _require_sm100():
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    major, _ = torch.cuda.get_device_capability()
    if major not in (10, 11):
        pytest.skip(f"SM100/SM110 required, got SM{major}x")


@pytest.mark.parametrize("head_dim,head_dim_v", [(64, 64), (128, 128), (192, 128), (256, 256)])
@pytest.mark.parametrize("arch", [100, 103])
def test_config_selection_fp32_out_cpu(head_dim, head_dim_v, arch):
    """Config selection and validation produce a legal SMEM layout for every supported fp32-out shape."""
    inputs = FwdHeuristicInputs(
        device_arch=arch,
        num_sms=148,
        dtype="torch.float16",
        head_dim=head_dim,
        head_dim_v=head_dim_v,
        num_heads=16,
        num_heads_kv=4,
        batch_size=2,
        total_q=512,
        total_k=512,
        max_seqlen_q=256,
        max_seqlen_k=256,
        causal=True,
        out_is_fp32=True,
    )
    cfg = select_fwd_config(inputs)
    validate_fwd_config(cfg, inputs)


def test_config_selection_fp32_out_rejects_swapab_cpu():
    """Single-query decode picks SwapAB by default and switches off SwapAB when out_is_fp32=True."""
    inputs = FwdHeuristicInputs(
        device_arch=103,
        num_sms=148,
        dtype="torch.float16",
        head_dim=128,
        head_dim_v=128,
        num_heads=16,
        num_heads_kv=4,
        batch_size=64,
        total_q=64,
        total_k=64 * 4096,
        max_seqlen_q=1,
        max_seqlen_k=4096,
        causal=True,
    )
    assert select_fwd_config(inputs).use_swapab
    cfg_fp32 = select_fwd_config(inputs._replace(out_is_fp32=True))
    validate_fwd_config(cfg_fp32, inputs._replace(out_is_fp32=True))
    assert not cfg_fp32.use_swapab


def test_validate_fwd_config_rejects_hd192_fp32_out_cpu():
    """validate_fwd_config rejects padded head_dim_v >= 192 except 256 for out_is_fp32=True."""
    inputs = FwdHeuristicInputs(
        device_arch=100,
        num_sms=148,
        dtype="torch.float16",
        head_dim=192,
        head_dim_v=192,
        num_heads=8,
        num_heads_kv=8,
        batch_size=1,
        total_q=128,
        total_k=256,
        max_seqlen_q=128,
        max_seqlen_k=256,
        out_is_fp32=True,
    )
    cfg = select_fwd_config(inputs._replace(out_is_fp32=False))
    with pytest.raises(ValueError, match="padded value head dimensions >= 192"):
        validate_fwd_config(cfg, inputs)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("head_dim,head_dim_v", [(64, 64), (128, 128), (192, 128), (256, 256)])
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("num_splits", [1, 4])
@pytest.mark.parametrize("pack_gqa", [False, True])
def test_dense_fp32_out_dtype(dtype, head_dim, head_dim_v, causal, num_splits, pack_gqa):
    """FP32 output preserves accumulator precision across partial tiles, diff head dims, splits, and backward."""
    _require_sm100()
    torch.manual_seed(0)
    # Non-multiple-of-128 seqlen exercises partial-tile epilogue bounds.
    q = torch.randn(2, 300, 8, head_dim, device="cuda", dtype=dtype, requires_grad=True)
    k = torch.randn(2, 300, 2, head_dim, device="cuda", dtype=dtype, requires_grad=True)
    v = torch.randn(2, 300, 2, head_dim_v, device="cuda", dtype=dtype, requires_grad=True)

    out_native, _ = flash_attn_func(
        q, k, v, causal=causal, num_splits=num_splits, pack_gqa=pack_gqa
    )
    out_fp32, _ = flash_attn_func(
        q, k, v, causal=causal, num_splits=num_splits, pack_gqa=pack_gqa, out_dtype=torch.float32
    )
    assert out_fp32.dtype == torch.float32
    assert torch.isfinite(out_fp32).all()
    if num_splits == 1:
        # Unsplit fp32 output skips only the final cast; rounding back matches native bit for bit.
        assert torch.equal(out_fp32.to(dtype), out_native)
        assert not torch.equal(out_fp32, out_fp32.to(dtype).float())
    else:
        ref = torch.nn.functional.scaled_dot_product_attention(
            q.float().transpose(1, 2),
            k.float().transpose(1, 2).repeat_interleave(4, dim=1),
            v.float().transpose(1, 2).repeat_interleave(4, dim=1),
            is_causal=causal,
        ).transpose(1, 2)
        err_native = (out_native.float() - ref).abs().max().item()
        err_fp32 = (out_fp32 - ref).abs().max().item()
        assert err_fp32 < err_native

    if num_splits == 1 and head_dim == head_dim_v:
        dout = torch.randn_like(out_fp32)
        dq, dk, dv = torch.autograd.grad(out_fp32, (q, k, v), dout)
        dq_nat, dk_nat, dv_nat = torch.autograd.grad(out_native, (q, k, v), dout.to(dtype))
        assert dq.dtype == dtype and dk.dtype == dtype and dv.dtype == dtype
        torch.testing.assert_close(dq, dq_nat, atol=1e-2, rtol=1e-2)
        torch.testing.assert_close(dk, dk_nat, atol=1e-2, rtol=1e-2)
        torch.testing.assert_close(dv, dv_nat, atol=1e-2, rtol=1e-2)


@pytest.mark.parametrize("head_dim", [64, 128, 256])
def test_varlen_fp32_out_dtype(head_dim):
    """Varlen forward matches native bit-for-bit after rounding and runs backward cleanly."""
    _require_sm100()
    torch.manual_seed(0)
    q = torch.randn(512, 12, head_dim, device="cuda", dtype=torch.float16, requires_grad=True)
    k = torch.randn(512, 4, head_dim, device="cuda", dtype=torch.float16, requires_grad=True)
    v = torch.randn(512, 4, head_dim, device="cuda", dtype=torch.float16, requires_grad=True)
    cu = torch.tensor([0, 192, 512], device="cuda", dtype=torch.int32)

    out_native, _ = flash_attn_varlen_func(
        q, k, v, cu_seqlens_q=cu, cu_seqlens_k=cu, max_seqlen_q=320, max_seqlen_k=320, causal=True
    )
    out_fp32, _ = flash_attn_varlen_func(
        q, k, v,
        cu_seqlens_q=cu, cu_seqlens_k=cu,
        max_seqlen_q=320, max_seqlen_k=320,
        causal=True, out_dtype=torch.float32,
    )
    assert out_fp32.dtype == torch.float32
    assert torch.equal(out_fp32.half(), out_native)
    assert not torch.equal(out_fp32, out_fp32.half().float())

    dout = torch.randn_like(out_fp32)
    dq, dk, dv = torch.autograd.grad(out_fp32, (q, k, v), dout)
    dq_nat, dk_nat, dv_nat = torch.autograd.grad(out_native, (q, k, v), dout.half())
    assert dq.dtype == torch.float16
    torch.testing.assert_close(dq, dq_nat, atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(dk, dk_nat, atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(dv, dv_nat, atol=1e-2, rtol=1e-2)


def test_decode_single_query_fp32_out_rejects_swapab():
    """Single-query decode bypasses SwapAB cleanly and returns accurate fp32 output."""
    _require_sm100()
    torch.manual_seed(0)
    q = torch.randn(4, 1, 16, 128, device="cuda", dtype=torch.float16)
    k = torch.randn(4, 512, 4, 128, device="cuda", dtype=torch.float16)
    v = torch.randn(4, 512, 4, 128, device="cuda", dtype=torch.float16)
    out_fp32, _ = flash_attn_func(q, k, v, out_dtype=torch.float32)
    assert out_fp32.dtype == torch.float32
    ref = torch.nn.functional.scaled_dot_product_attention(
        q.float().transpose(1, 2),
        k.float().transpose(1, 2).repeat_interleave(4, dim=1),
        v.float().transpose(1, 2).repeat_interleave(4, dim=1),
    ).transpose(1, 2)
    torch.testing.assert_close(out_fp32, ref, atol=5e-4, rtol=5e-4)


def test_invalid_out_dtype_raises():
    """Unsupported out_dtype or head_dim_v values fail loudly with ValueError."""
    _require_sm100()
    q = torch.randn(1, 64, 4, 128, device="cuda", dtype=torch.float16)
    k = torch.randn(1, 64, 4, 128, device="cuda", dtype=torch.float16)
    v = torch.randn(1, 64, 4, 128, device="cuda", dtype=torch.float16)
    with pytest.raises(ValueError, match="Unsupported out_dtype"):
        flash_attn_func(q, k, v, out_dtype=torch.bfloat16)

    q512 = torch.randn(1, 64, 4, 512, device="cuda", dtype=torch.float16)
    with pytest.raises(ValueError, match="out_dtype=torch.float32 requires"):
        flash_attn_func(q512, q512, q512, out_dtype=torch.float32)
