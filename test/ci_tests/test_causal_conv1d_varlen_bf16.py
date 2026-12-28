# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Tests for gfx938 fused channel-last varlen BF16 causal_conv1d (width=4)."""

import pytest
import torch
import torch.nn.functional as F

import lightop.attention
from lightop.attention import (
    can_use_causal_conv1d_varlen_bf16,
    causal_conv1d_varlen_bf16,
    is_causal_conv1d_varlen_bf16_prepared,
    prepare_causal_conv1d_varlen_bf16,
)


def _require_gfx938() -> None:
    if not (torch.version.hip and torch.cuda.is_available()):
        pytest.skip("HIP GPU required")
    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    if getattr(props, "gcnArchName", "").split(":")[0] != "gfx938":
        pytest.skip("gfx938 GPU required")


def _bf16_ulp_diff(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    assert a.dtype == torch.bfloat16 and b.dtype == torch.bfloat16
    assert torch.isfinite(a).all() and torch.isfinite(b).all()
    au = a.view(torch.uint16).to(torch.int32)
    bu = b.view(torch.uint16).to(torch.int32)
    ai = torch.where((au & 0x8000) != 0, 0x8000 - au, au)
    bi = torch.where((bu & 0x8000) != 0, 0x8000 - bu, bu)
    return (ai - bi).abs()


def _torch_ref(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias,
    conv_pool: torch.Tensor,
    seq_lens,
    cache_indices: torch.Tensor,
    has_initial_state: torch.Tensor,
    *,
    activation: str = "silu",
):
    """Exact PyTorch FP32 reference for varlen channel-last causal_conv1d (W=4)."""
    T, C = x.shape
    out = torch.empty_like(x)
    pool_out = conv_pool.clone() if conv_pool is not None else None
    w = weight.float()
    b = bias.float() if bias is not None else None
    offset = 0
    for i, sl in enumerate(seq_lens):
        slot = int(cache_indices[i].item()) if cache_indices is not None else -1
        hi = bool(has_initial_state[i].item()) if has_initial_state is not None else False
        if sl == 0:
            continue
        seg = x[offset : offset + sl].float()  # [sl, C]
        if hi and slot >= 0 and pool_out is not None:
            init = pool_out[slot].float()  # [3, C]
        else:
            init = torch.zeros((3, C), device=x.device, dtype=torch.float32)
        padded = torch.cat([init, seg], dim=0)  # [sl+3, C]
        acc = (
            padded[0:sl] * w[:, 0]
            + padded[1 : sl + 1] * w[:, 1]
            + padded[2 : sl + 2] * w[:, 2]
            + padded[3 : sl + 3] * w[:, 3]
        )
        if b is not None:
            acc = acc + b
        if activation in ("silu", "swish"):
            acc = F.silu(acc)
        out[offset : offset + sl] = acc.to(torch.bfloat16)
        if slot >= 0 and pool_out is not None:
            pool_out[slot] = padded[sl : sl + 3].to(torch.bfloat16)
        offset += sl
    return out, pool_out


def test_public_exports() -> None:
    for name in (
        "can_use_causal_conv1d_varlen_bf16",
        "causal_conv1d_varlen_bf16",
        "is_causal_conv1d_varlen_bf16_prepared",
        "prepare_causal_conv1d_varlen_bf16",
    ):
        assert name in lightop.attention.__all__
        assert hasattr(lightop.attention, name)


@pytest.mark.parametrize(
    "seq_lens",
    [
        [1, 2, 3, 4, 31, 32, 33, 65],
        [0, 1, 0, 2, 0, 3, 0, 17],
        [6144, 6144, 2048],
    ],
)
@pytest.mark.parametrize("with_bias", [False, True])
@pytest.mark.parametrize("activation", ["silu", None])
@pytest.mark.parametrize("cidx_dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("split_qkv", [False, True])
def test_causal_conv1d_varlen_bf16_accuracy_and_states(
    seq_lens, with_bias: bool, activation, cidx_dtype, split_qkv: bool
) -> None:
    _require_gfx938()
    torch.manual_seed(1234)
    dev = torch.device("cuda")
    C = 4608 if split_qkv else 1536
    splits = (1536, 1536, 1536) if split_qkv else None
    T = sum(seq_lens)
    num_seqs = len(seq_lens)

    x = torch.randn((T, C), device=dev, dtype=torch.bfloat16)
    weight = torch.randn((C, 4), device=dev, dtype=torch.bfloat16) * 0.5
    bias = torch.randn((C,), device=dev, dtype=torch.bfloat16) * 0.25 if with_bias else None
    pool_orig = torch.randn((num_seqs + 4, 3, C), device=dev, dtype=torch.bfloat16)
    qsl = torch.tensor([0] + [sum(seq_lens[: i + 1]) for i in range(num_seqs)], device=dev, dtype=torch.int32)
    cidx_list = [i + 1 if i % 4 != 3 else -1 for i in range(num_seqs)]
    cidx = torch.tensor(cidx_list, device=dev, dtype=cidx_dtype)
    has_init = torch.tensor([i % 2 == 0 for i in range(num_seqs)], device=dev, dtype=torch.bool)

    pool_got = pool_orig.clone()
    out_ref, pool_ref = _torch_ref(
        x, weight, bias, pool_orig, seq_lens, cidx, has_init, activation=activation
    )
    res = causal_conv1d_varlen_bf16(
        x,
        weight,
        bias,
        pool_got,
        qsl,
        cidx,
        has_init,
        max(seq_lens),
        activation=activation,
        splits=splits,
    )
    torch.cuda.synchronize()
    if split_qkv:
        q, k, v = res
        assert q.is_contiguous() and k.is_contiguous() and v.is_contiguous()
        assert q.shape == (T, 1536) and k.shape == (T, 1536) and v.shape == (T, 1536)
        out_got = torch.cat([q, k, v], dim=-1)
    else:
        out_got = res
        assert out_got.is_contiguous() and out_got.shape == (T, C)

    torch.testing.assert_close(out_got, out_ref, rtol=1.6e-2, atol=1.6e-2)
    torch.testing.assert_close(pool_got, pool_ref, rtol=0, atol=0)


@pytest.mark.parametrize("weight_dtype", [torch.bfloat16, torch.float32])
def test_causal_conv1d_varlen_bf16_matches_hcu_library_bit_exact(weight_dtype) -> None:
    _require_gfx938()
    try:
        from causal_conv1d import causal_conv1d_fn_hcu
    except ImportError:
        pytest.skip("causal_conv1d_fn_hcu not installed")

    torch.manual_seed(77)
    dev = torch.device("cuda")
    seq_lens = [1, 2, 3, 17, 6144, 2048]
    T, C = sum(seq_lens), 4608
    splits = (1536, 1536, 1536)
    x = torch.randn((T, C), device=dev, dtype=torch.bfloat16)
    weight = torch.randn((C, 4), device=dev, dtype=weight_dtype)
    # Also exercise slot-strided conv_pool (like SGLang fused Mamba pool)
    pool_backing = torch.randn((len(seq_lens) + 2, 4, C), device=dev, dtype=torch.bfloat16)
    pool_orig = pool_backing[:, :3, :]
    qsl = torch.tensor([0] + [sum(seq_lens[: i + 1]) for i in range(len(seq_lens))], device=dev, dtype=torch.int32)
    cidx = torch.arange(len(seq_lens), device=dev, dtype=torch.int32)
    has_init = torch.tensor([True, False, True, True, True, False], device=dev, dtype=torch.bool)

    pool_ref = pool_orig.clone()
    cs_ref = pool_ref.transpose(-1, -2)
    qs, ks, vs = x.transpose(0, 1).split(splits, dim=0)
    qw, kw, vw = weight.split(splits, dim=0)
    qst, kst, vst = cs_ref.split(splits, dim=-2)
    rq = causal_conv1d_fn_hcu(qs, qw, None, initial_states=qst, query_start_loc=qsl, cache_indices=cidx, has_initial_state=has_init, seq_lens_cpu=seq_lens, activation="silu").transpose(0, 1)
    rk = causal_conv1d_fn_hcu(ks, kw, None, initial_states=kst, query_start_loc=qsl, cache_indices=cidx, has_initial_state=has_init, seq_lens_cpu=seq_lens, activation="silu").transpose(0, 1)
    rv = causal_conv1d_fn_hcu(vs, vw, None, initial_states=vst, query_start_loc=qsl, cache_indices=cidx, has_initial_state=has_init, seq_lens_cpu=seq_lens, activation="silu").transpose(0, 1)

    pool_got_backing = pool_backing.clone()
    pool_got = pool_got_backing[:, :3, :]
    gq, gk, gv = causal_conv1d_varlen_bf16(
        x, weight, None, pool_got, qsl, cidx, has_init, max(seq_lens), activation="silu", splits=splits
    )
    torch.cuda.synchronize()
    torch.testing.assert_close(pool_got, pool_ref, rtol=0, atol=0)
    if weight_dtype == torch.bfloat16:
        torch.testing.assert_close(gq, rq, rtol=0, atol=0)
        torch.testing.assert_close(gk, rk, rtol=0, atol=0)
        torch.testing.assert_close(gv, rv, rtol=0, atol=0)
    else:
        # FP32 weights: BF16*FP32 FMA vs library accumulation order matches
        # >=99.99% bit-for-bit, <= 1 BF16 ULP for all |ref| >= 1e-3, and
        # <= 1e-5 abs error on near-zero cancellation elements (|ref| < 1e-3).
        for got, ref in ((gq, rq), (gk, rk), (gv, rv)):
            ulp = _bf16_ulp_diff(got, ref)
            exact_ratio = (ulp == 0).float().mean().item()
            assert exact_ratio >= 0.9999, f"exact_ratio={exact_ratio:.6f}"
            non_tiny = ref.abs() >= 1e-3
            if non_tiny.any():
                max_ulp = int(ulp[non_tiny].max().item())
                assert max_ulp <= 1, f"max_ulp={max_ulp} for |ref|>=1e-3"
            tiny = ~non_tiny
            if tiny.any():
                max_tiny_abs = (got[tiny].float() - ref[tiny].float()).abs().max().item()
                assert max_tiny_abs <= 1e-5, f"max_tiny_abs={max_tiny_abs:.3e}"


def test_causal_conv1d_varlen_bf16_validation_and_cuda_graph() -> None:
    _require_gfx938()
    prepare_causal_conv1d_varlen_bf16()
    assert is_causal_conv1d_varlen_bf16_prepared()

    dev = torch.device("cuda")
    x = torch.randn((64, 4608), device=dev, dtype=torch.bfloat16)
    w = torch.randn((4608, 4), device=dev, dtype=torch.bfloat16)
    pool = torch.randn((4, 3, 4608), device=dev, dtype=torch.bfloat16)
    qsl = torch.tensor([0, 32, 64], device=dev, dtype=torch.int32)
    cidx = torch.tensor([0, 1], device=dev, dtype=torch.int32)
    hi = torch.tensor([True, False], device=dev, dtype=torch.bool)

    assert not can_use_causal_conv1d_varlen_bf16(x, w[:, :3].contiguous(), None, pool, qsl, cidx, hi, 32)
    assert not can_use_causal_conv1d_varlen_bf16(x, w, None, pool, qsl, cidx, hi, 32, activation="gelu")
    assert not can_use_causal_conv1d_varlen_bf16(x, w, None, pool, qsl, cidx, hi, 32, splits=(1004, 1004, 2600))
    assert not can_use_causal_conv1d_varlen_bf16(x, w, None, pool, qsl, cidx, hi, 32, splits=(1536, 1536, 1544))
    assert not can_use_causal_conv1d_varlen_bf16(x, w, None, pool, qsl, cidx, hi, -1)

    pool_e = pool.clone()
    qe, ke, ve = causal_conv1d_varlen_bf16(x, w, None, pool_e, qsl, cidx, hi, 32, splits=(1536, 1536, 1536))
    torch.cuda.synchronize()

    pool_g = pool.clone()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        qg, kg, vg = causal_conv1d_varlen_bf16(x, w, None, pool_g, qsl, cidx, hi, 32, splits=(1536, 1536, 1536))
    pool_g.copy_(pool)
    g.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(qg, qe, rtol=0, atol=0)
    torch.testing.assert_close(kg, ke, rtol=0, atol=0)
    torch.testing.assert_close(vg, ve, rtol=0, atol=0)
    torch.testing.assert_close(pool_g, pool_e, rtol=0, atol=0)


@pytest.mark.parametrize("cp_size", [1, 3, 8])
@pytest.mark.parametrize("weight_dtype", [torch.bfloat16, torch.float32])
def test_causal_conv1d_rank_major_and_kda_helpers_bit_exact(
    cp_size: int, weight_dtype: torch.dtype
) -> None:
    _require_gfx938()
    from lightop.attention import (
        can_use_copy_conv_track_states_bf16,
        can_use_copy_ssm_slots_inplace,
        can_use_cp_reorder_kda_gates_bf16,
        copy_conv_track_states_bf16,
        copy_ssm_slots_inplace,
        cp_reorder_kda_gates_bf16,
    )

    torch.manual_seed(91 + cp_size)
    dev = torch.device("cuda")
    seq_lens = [1, 2, 3, 19, 137, 64]
    total_tokens = sum(seq_lens)
    rows_per_rank = (total_tokens + cp_size - 1) // cp_size
    padded_rows = rows_per_rank * cp_size
    C = 4608
    splits = (1536, 1536, 1536)

    def _to_rank_major(t: torch.Tensor) -> torch.Tensor:
        if cp_size == 1:
            return t.contiguous()
        pad = t.new_zeros((padded_rows, t.shape[1]))
        pad[: t.shape[0]] = t
        return pad.reshape(rows_per_rank, cp_size, t.shape[1]).transpose(0, 1).flatten(0, 1).contiguous()

    # 1. Rank-major causal_conv1d matches token-order 0-bit
    x_seq = torch.randn((total_tokens, C), device=dev, dtype=torch.bfloat16)
    x_rm = _to_rank_major(x_seq)
    w = torch.randn((C, 4), device=dev, dtype=weight_dtype)
    pool_orig = torch.randn((len(seq_lens) + 4, 3, C), device=dev, dtype=torch.bfloat16)
    qsl = torch.tensor([0] + [sum(seq_lens[: i + 1]) for i in range(len(seq_lens))], device=dev, dtype=torch.int32)
    cidx = torch.arange(len(seq_lens), device=dev, dtype=torch.int32)
    hi = torch.tensor([True, False, True, True, True, False], device=dev, dtype=torch.bool)

    pool_seq = pool_orig.clone()
    rq, rk, rv = causal_conv1d_varlen_bf16(
        x_seq, w, None, pool_seq, qsl, cidx, hi, max(seq_lens), activation="silu", splits=splits
    )
    pool_rm = pool_orig.clone()
    gq, gk, gv = causal_conv1d_varlen_bf16(
        x_rm,
        w,
        None,
        pool_rm,
        qsl,
        cidx,
        hi,
        max(seq_lens),
        activation="silu",
        splits=splits,
        cp_size=cp_size,
        cp_rows_per_rank=rows_per_rank if cp_size > 1 else 0,
        total_tokens=total_tokens,
    )
    torch.cuda.synchronize()
    torch.testing.assert_close(gq, rq, rtol=0, atol=0)
    torch.testing.assert_close(gk, rk, rtol=0, atol=0)
    torch.testing.assert_close(gv, rv, rtol=0, atol=0)
    torch.testing.assert_close(pool_rm, pool_seq, rtol=0, atol=0)

    # 2. Fused KDA gate reorder matches token-order 0-bit
    fa_seq = torch.randn((total_tokens, 128), device=dev, dtype=torch.bfloat16)
    ga_seq = torch.randn((total_tokens, 128), device=dev, dtype=torch.bfloat16)
    beta_seq = torch.randn((total_tokens, 12), device=dev, dtype=torch.bfloat16)
    fa_rm, ga_rm, beta_rm = _to_rank_major(fa_seq), _to_rank_major(ga_seq), _to_rank_major(beta_seq)
    assert can_use_cp_reorder_kda_gates_bf16(fa_rm, ga_rm, beta_rm, cp_size, total_tokens)
    fa_got, ga_got, beta_got = cp_reorder_kda_gates_bf16(fa_rm, ga_rm, beta_rm, cp_size, total_tokens)
    torch.cuda.synchronize()
    torch.testing.assert_close(fa_got, fa_seq, rtol=0, atol=0)
    torch.testing.assert_close(ga_got, ga_seq, rtol=0, atol=0)
    torch.testing.assert_close(beta_got, beta_seq, rtol=0, atol=0)

    # 3. C2 copy_conv_track_states_bf16 (slot-strided pool + rank-major x) matches PyTorch 0-bit
    pool_backing = torch.randn((16, 4, C), device=dev, dtype=torch.bfloat16)
    track_idx = torch.tensor([[0, 0, 0], [1, 2, 3], [total_tokens - 3, total_tokens - 2, total_tokens - 1]], device=dev, dtype=torch.int64)
    dst_slots = torch.tensor([11, 13, 15], device=dev, dtype=torch.int64)
    pool_ref = pool_backing.clone()[:, :3, :]
    conv_ref = pool_ref.transpose(-1, -2)
    conv_ref[dst_slots] = x_seq.transpose(0, 1)[:, track_idx].transpose(0, 1)
    pool_got = pool_backing.clone()[:, :3, :]
    assert can_use_copy_conv_track_states_bf16(
        x_rm, pool_got, track_idx, dst_slots, cp_size=cp_size, cp_rows_per_rank=rows_per_rank if cp_size > 1 else 0
    )
    copy_conv_track_states_bf16(
        x_rm, pool_got, track_idx, dst_slots, cp_size=cp_size, cp_rows_per_rank=rows_per_rank if cp_size > 1 else 0
    )
    torch.cuda.synchronize()
    torch.testing.assert_close(pool_got, pool_ref, rtol=0, atol=0)

    # 4. C3 copy_ssm_slots_inplace matches PyTorch 0-bit
    ssm = torch.randn((24, 12, 128, 128), device=dev, dtype=weight_dtype)
    src_s = torch.tensor([0, 2, 5, 7], device=dev, dtype=torch.int64)
    dst_s = torch.tensor([12, 15, 19, 23], device=dev, dtype=torch.int64)
    ssm_ref = ssm.clone()
    ssm_ref[dst_s] = ssm_ref[src_s]
    ssm_got = ssm.clone()
    assert not can_use_copy_ssm_slots_inplace(ssm_got, src_s, dst_s)
    assert can_use_copy_ssm_slots_inplace(
        ssm_got, src_s, dst_s, disjoint_verified=True
    )
    copy_ssm_slots_inplace(ssm_got, src_s, dst_s, disjoint_verified=True)
    torch.cuda.synchronize()
    torch.testing.assert_close(ssm_got, ssm_ref, rtol=0, atol=0)


def test_causal_conv1d_helpers_grid_and_overlap_validation() -> None:
    from lightop.attention import (
        can_use_copy_conv_track_states_bf16,
        can_use_copy_ssm_slots_inplace,
        copy_ssm_slots_inplace,
    )

    _require_gfx938()
    dev = torch.device("cuda:0")
    x = torch.randn((32, 64), device=dev, dtype=torch.bfloat16)
    w = torch.randn((64, 4), device=dev, dtype=torch.float32)
    qsl = torch.tensor([0, 32], device=dev, dtype=torch.int32)
    pool = torch.randn((4, 3, 64), device=dev, dtype=torch.bfloat16)

    # Overlap between x and conv_pool is rejected
    aliased_pool = x[:12].view(4, 3, 64)
    assert not can_use_causal_conv1d_varlen_bf16(x, w, None, aliased_pool, qsl, None, None, 32)
    track = torch.zeros((2, 3), device=dev, dtype=torch.int32)
    dst = torch.tensor([0, 1], device=dev, dtype=torch.int32)
    assert not can_use_copy_conv_track_states_bf16(x, aliased_pool, track, dst)

    # Metadata inconsistency: max_seq_len > out_tokens, or non-empty output with
    # max_seq_len == 0 / num_seqs == 0 / num_seqs * max_seq_len < out_tokens.
    x8 = torch.randn((8, 24), device=dev, dtype=torch.bfloat16)
    w24 = torch.randn((24, 4), device=dev, dtype=torch.bfloat16)
    qsl8 = torch.tensor([0, 8], device=dev, dtype=torch.int32)
    assert not can_use_causal_conv1d_varlen_bf16(
        x8, w24, None, None, qsl8, None, None, 8,
        splits=(8, 8, 8), cp_size=2, cp_rows_per_rank=4, total_tokens=7,
    )
    assert not can_use_causal_conv1d_varlen_bf16(
        x8, w24, None, None, qsl8, None, None, 0, splits=(8, 8, 8)
    )
    assert not can_use_causal_conv1d_varlen_bf16(
        x8, w24, None, None, torch.tensor([0], device=dev, dtype=torch.int32), None, None, 8
    )
    assert not can_use_causal_conv1d_varlen_bf16(
        x8, w24, None, None, qsl8, None, None, 4
    )
    # Empty batch (out_tokens == 0, max_seq_len == 0) is valid and returns empty tensors.
    x0 = torch.empty((0, 24), device=dev, dtype=torch.bfloat16)
    qsl0 = torch.tensor([0], device=dev, dtype=torch.int32)
    assert can_use_causal_conv1d_varlen_bf16(x0, w24, None, None, qsl0, None, None, 0, splits=(8, 8, 8))
    eq, ek, ev = causal_conv1d_varlen_bf16(x0, w24, None, None, qsl0, None, None, 0, splits=(8, 8, 8))
    assert eq.shape == (0, 8) and ek.shape == (0, 8) and ev.shape == (0, 8)

    # Grid Y/Z overflow (> 65535) is rejected
    assert not can_use_causal_conv1d_varlen_bf16(
        x, w, None, pool, qsl, None, None, 65536 * 32
    )
    huge_qsl = torch.zeros((65537,), device=dev, dtype=torch.int32)
    assert not can_use_causal_conv1d_varlen_bf16(x, w, None, pool, huge_qsl, None, None, 32)
    huge_track = torch.zeros((22000, 3), device=dev, dtype=torch.int32)
    huge_dst = torch.zeros((22000,), device=dev, dtype=torch.int32)
    assert not can_use_copy_conv_track_states_bf16(x, pool, huge_track, huge_dst)
    ssm = torch.randn((4, 16), device=dev, dtype=torch.float32)
    huge_idx = torch.zeros((65536,), device=dev, dtype=torch.int32)
    assert not can_use_copy_ssm_slots_inplace(ssm, huge_idx, huge_idx, disjoint_verified=True)

    # Swap and chain indices are rejected without disjoint_verified=True;
    # single-pair copy is trivially disjoint and allowed by default.
    swap_s = torch.tensor([0, 1], device=dev, dtype=torch.int32)
    swap_d = torch.tensor([1, 0], device=dev, dtype=torch.int32)
    chain_d = torch.tensor([1, 2], device=dev, dtype=torch.int32)
    assert not can_use_copy_ssm_slots_inplace(ssm, swap_s, swap_d)
    assert not can_use_copy_ssm_slots_inplace(ssm, swap_s, chain_d)
    with pytest.raises(ValueError):
        copy_ssm_slots_inplace(ssm, swap_s, swap_d)
    one_s = torch.tensor([0], device=dev, dtype=torch.int32)
    one_d = torch.tensor([2], device=dev, dtype=torch.int32)
    assert can_use_copy_ssm_slots_inplace(ssm, one_s, one_d)
    ssm_one = ssm.clone()
    copy_ssm_slots_inplace(ssm_one, one_s, one_d)
    torch.cuda.synchronize()
    torch.testing.assert_close(ssm_one[2], ssm[0], rtol=0, atol=0)


@pytest.mark.parametrize("idx_dtype", [torch.int32, torch.int64])
def test_causal_conv1d_and_state_copy_pool_bounds_guard(idx_dtype: torch.dtype) -> None:
    """Out-of-range indices (positive >= cap, int64 > 2^31, negative sentinels)
    must never corrupt guard slots outside the pool view."""
    from lightop.attention import (
        copy_conv_track_states_bf16,
        copy_ssm_slots_inplace,
    )

    _require_gfx938()
    dev = torch.device("cuda:0")
    torch.manual_seed(303)
    C = 64
    big_oob = (1 << 33) + 1 if idx_dtype == torch.int64 else 1000

    # 1. causal_conv1d_varlen_bf16: guard region around 4-slot conv_pool view
    #    plus inconsistent qsl tail (> out_tokens) clamped safely on device.
    pool_backing = torch.full((10, 3, C), -7.5, device=dev, dtype=torch.bfloat16)
    pool_view = pool_backing[2:6]  # 4 valid slots [0..3]; guard [0:2] & [6:10]
    pool_view.copy_(torch.randn((4, 3, C), device=dev, dtype=torch.bfloat16))
    x = torch.randn((8, C), device=dev, dtype=torch.bfloat16)
    w = torch.randn((C, 4), device=dev, dtype=torch.bfloat16)
    qsl = torch.tensor([0, 3, 5, 7, 11], device=dev, dtype=torch.int32)
    cidx = torch.tensor([1, 4, -1, big_oob], device=dev, dtype=idx_dtype)
    hi = torch.tensor([True, True, True, True], device=dev, dtype=torch.bool)
    out = causal_conv1d_varlen_bf16(
        x, w, None, pool_view, qsl, cidx, hi, 7, total_tokens=7
    )
    torch.cuda.synchronize()
    assert out.shape == (7, C)
    assert torch.equal(pool_backing[:2], torch.full((2, 3, C), -7.5, device=dev, dtype=torch.bfloat16))
    assert torch.equal(pool_backing[6:], torch.full((4, 3, C), -7.5, device=dev, dtype=torch.bfloat16))
    # Valid slot 1 was updated with x[0:3]
    torch.testing.assert_close(pool_view[1], x[:3], rtol=0, atol=0)

    # 2. copy_conv_track_states_bf16: guard pool + out-of-range track/slot indices
    track_backing = torch.full((10, 3, C), 3.25, device=dev, dtype=torch.bfloat16)
    track_view = track_backing[2:6]
    track_orig = track_view.clone()
    track_idx = torch.tensor(
        [[0, 1, 2], [0, 8, 1], [0, big_oob, 2], [-1, 1, 2]],
        device=dev,
        dtype=idx_dtype,
    )
    dst_slots = torch.tensor([2, 0, 4, big_oob], device=dev, dtype=idx_dtype)
    copy_conv_track_states_bf16(x, track_view, track_idx, dst_slots)
    torch.cuda.synchronize()
    assert torch.equal(track_backing[:2], torch.full((2, 3, C), 3.25, device=dev, dtype=torch.bfloat16))
    assert torch.equal(track_backing[6:], torch.full((4, 3, C), 3.25, device=dev, dtype=torch.bfloat16))
    torch.testing.assert_close(track_view[2], x[:3], rtol=0, atol=0)
    # Row 1: tap 0 (tok=0) and tap 2 (tok=1) valid, tap 1 (tok=8 == in_rows) skipped!
    torch.testing.assert_close(track_view[0, 0], x[0], rtol=0, atol=0)
    torch.testing.assert_close(track_view[0, 1], track_orig[0, 1], rtol=0, atol=0)
    torch.testing.assert_close(track_view[0, 2], x[1], rtol=0, atol=0)
    torch.testing.assert_close(track_view[1], track_orig[1], rtol=0, atol=0)
    torch.testing.assert_close(track_view[3], track_orig[3], rtol=0, atol=0)

    # 3. copy_ssm_slots_inplace: guard slots outside 4-slot view stay intact
    ssm_backing = torch.full((10, 32), -9.0, device=dev, dtype=torch.float32)
    ssm_view = ssm_backing[2:6]
    ssm_view.copy_(torch.randn((4, 32), device=dev, dtype=torch.float32))
    ssm_orig = ssm_view.clone()
    src_idx = torch.tensor([0, 4, -1, big_oob], device=dev, dtype=idx_dtype)
    dst_idx = torch.tensor([3, 1, 2, 4], device=dev, dtype=idx_dtype)
    copy_ssm_slots_inplace(ssm_view, src_idx, dst_idx, disjoint_verified=True)
    torch.cuda.synchronize()
    assert torch.equal(ssm_backing[:2], torch.full((2, 32), -9.0, device=dev, dtype=torch.float32))
    assert torch.equal(ssm_backing[6:], torch.full((4, 32), -9.0, device=dev, dtype=torch.float32))
    torch.testing.assert_close(ssm_view[3], ssm_orig[0], rtol=0, atol=0)
    torch.testing.assert_close(ssm_view[1], ssm_orig[1], rtol=0, atol=0)
    torch.testing.assert_close(ssm_view[2], ssm_orig[2], rtol=0, atol=0)


@pytest.mark.parametrize("cp_size,cp_chunks,shard", [(8, 4, 16), (3, 3, 10)])
@pytest.mark.parametrize("w_dtype", [torch.bfloat16, torch.float32])
def test_causal_conv1d_and_track_chunked_cp_rank_major_parity(
    cp_size: int, cp_chunks: int, shard: int, w_dtype: torch.dtype
) -> None:
    """Chunked CP rank-major layout [chunks, cp_size, shard, C] must match
    token-order causal_conv1d_varlen_bf16 and copy_conv_track_states_bf16
    bit-for-bit."""
    from lightop.attention import (
        can_use_copy_conv_track_states_bf16,
        copy_conv_track_states_bf16,
    )

    _require_gfx938()
    dev = torch.device("cuda:0")
    torch.manual_seed(700 + cp_size * 10 + cp_chunks)

    total = cp_chunks * cp_size * shard
    C = 192
    splits = (64, 64, 64)
    seq_lens = [total // 3, total // 3, total - 2 * (total // 3)]
    qsl = torch.tensor(
        [0, seq_lens[0], seq_lens[0] + seq_lens[1], total],
        device=dev,
        dtype=torch.int32,
    )
    cidx = torch.tensor([2, 0, 5], device=dev, dtype=torch.int32)
    hi = torch.tensor([True, False, True], device=dev, dtype=torch.bool)

    x_seq = torch.randn((total, C), device=dev, dtype=torch.bfloat16)
    x_chunked = (
        x_seq.view(cp_chunks, shard, cp_size, C)
        .transpose(1, 2)
        .reshape(total, C)
        .contiguous()
    )
    w = torch.randn((C, 4), device=dev, dtype=w_dtype)
    pool_ref = torch.randn((8, 3, C), device=dev, dtype=torch.bfloat16)
    pool_chunked = pool_ref.clone()

    assert not can_use_causal_conv1d_varlen_bf16(
        x_chunked,
        w,
        None,
        pool_chunked,
        qsl,
        cidx,
        hi,
        max(seq_lens),
        splits=splits,
        cp_size=1,
        cp_rows_per_rank=0,
        cp_chunks=2,
    )
    assert not can_use_causal_conv1d_varlen_bf16(
        x_chunked,
        w,
        None,
        pool_chunked,
        qsl,
        cidx,
        hi,
        max(seq_lens),
        splits=splits,
        cp_size=cp_size,
        cp_rows_per_rank=shard,
        cp_chunks=cp_chunks + 1,
    )

    q_ref, k_ref, v_ref = causal_conv1d_varlen_bf16(
        x_seq, w, None, pool_ref, qsl, cidx, hi, max(seq_lens), splits=splits
    )
    q_ch, k_ch, v_ch = causal_conv1d_varlen_bf16(
        x_chunked,
        w,
        None,
        pool_chunked,
        qsl,
        cidx,
        hi,
        max(seq_lens),
        splits=splits,
        cp_size=cp_size,
        cp_rows_per_rank=shard,
        total_tokens=total,
        cp_chunks=cp_chunks,
    )
    torch.cuda.synchronize()
    assert torch.equal(q_ch, q_ref)
    assert torch.equal(k_ch, k_ref)
    assert torch.equal(v_ch, v_ref)
    assert torch.equal(pool_chunked, pool_ref)

    track_idx = torch.tensor(
        [
            [0, 1, 2],
            [total // 2 - 2, total // 2 - 1, total // 2],
            [total - 3, total - 2, total - 1],
        ],
        device=dev,
        dtype=torch.int64,
    )
    dst_slots = torch.tensor([1, 4, 6], device=dev, dtype=torch.int32)
    tpool_ref = torch.zeros((8, 3, C), device=dev, dtype=torch.bfloat16)
    tpool_ch = torch.zeros((8, 3, C), device=dev, dtype=torch.bfloat16)
    assert can_use_copy_conv_track_states_bf16(
        x_chunked,
        tpool_ch,
        track_idx,
        dst_slots,
        cp_size=cp_size,
        cp_rows_per_rank=shard,
        cp_chunks=cp_chunks,
    )
    copy_conv_track_states_bf16(x_seq, tpool_ref, track_idx, dst_slots)
    copy_conv_track_states_bf16(
        x_chunked,
        tpool_ch,
        track_idx,
        dst_slots,
        cp_size=cp_size,
        cp_rows_per_rank=shard,
        cp_chunks=cp_chunks,
    )
    torch.cuda.synchronize()
    assert torch.equal(tpool_ch, tpool_ref)


@pytest.mark.parametrize("cp_size,cp_chunks", [(1, 1), (8, 4)])
def test_kda_prefill_compact_grid(cp_size, cp_chunks) -> None:
    """Compare the int32 fast path to the generic int64 slot kernel."""
    _require_gfx938()
    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    if props.name != "BW1100" or props.multi_processor_count != 64:
        pytest.skip("requires 64-CU BW1100")
    x = torch.randn(32768, 4608, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(4608, 4, device=x.device, dtype=torch.float32)
    seed = x.new_empty((6, 3, 4608)).normal_()
    starts = torch.tensor([0, 1, 3, 35, len(x)], device=x.device, dtype=torch.int32)
    prefix = torch.tensor([True, False, True, True], device=x.device)
    slots = torch.tensor([4, 2, 1, 3], device=x.device, dtype=torch.int32)

    def run(indices):
        pool = seed.clone()
        out = causal_conv1d_varlen_bf16(
            x, w, None, pool, starts, indices, prefix, len(x) - 35,
            splits=[1536] * 3,
            cp_size=cp_size,
            cp_chunks=cp_chunks,
            cp_rows_per_rank=len(x) // (cp_size * cp_chunks) if cp_size > 1 else 0,
            total_tokens=len(x),
        )
        return (*out, pool)

    for actual, expected in zip(run(slots), run(slots.long()), strict=True):
        assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))
