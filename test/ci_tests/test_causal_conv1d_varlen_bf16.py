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
        # FP32 weights: BF16*FP32 FMA vs library accumulation order can differ
        # by 1 BF16 ULP on <0.01% of elements near rounding midpoints.
        for got, ref in ((gq, rq), (gk, rk), (gv, rv)):
            exact_ratio = (got == ref).float().mean().item()
            assert exact_ratio >= 0.9999, f"exact_ratio={exact_ratio:.6f}"
            torch.testing.assert_close(got, ref, rtol=1.6e-2, atol=1e-4)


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
