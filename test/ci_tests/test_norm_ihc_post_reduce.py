# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Tests for gfx938 128-thread tree-reduction iHC post-reduce HIP operator."""

import pytest
import torch

import lightop.norm
import lightop.norm.ihc_reduce as ihc_mod
from lightop.norm import (
    can_use_ihc_post_reduce,
    ihc_post_reduce,
    is_ihc_post_reduce_prepared,
    prepare_ihc_post_reduce,
)


def _require_gfx938() -> None:
    if not (torch.version.hip and torch.cuda.is_available()):
        pytest.skip("HIP GPU required")
    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    if getattr(props, "gcnArchName", "").split(":")[0] != "gfx938":
        pytest.skip("gfx938 GPU required")


def _make_inputs(rows: int, seed: int, *, weight_rows: int = 8):
    torch.manual_seed(seed)
    hidden = torch.randn((rows, 7168), device="cuda", dtype=torch.bfloat16)
    residual = torch.randn((rows, 4 * 7168), device="cuda", dtype=torch.bfloat16)
    shared = torch.randn((rows, 7168), device="cuda", dtype=torch.bfloat16)
    post = torch.rand((rows, 4), device="cuda", dtype=torch.float32) * 2.0
    weight = torch.randn((weight_rows, 4 * 7168), device="cuda", dtype=torch.float32)
    return hidden, residual, shared, post, weight


def _exact_tree_ref(
    hidden: torch.Tensor,
    residual: torch.Tensor,
    post: torch.Tensor,
    weight: torch.Tensor,
    *,
    soft_clamp_limit=None,
    shared=None,
    alpha: float = 1.0,
):
    """Exact FP32 reduction-tree reference matching the 128-thread HIP layout."""
    rows = hidden.shape[0]
    if rows == 0:
        return (
            torch.empty_like(residual),
            post.new_empty((0, 28, 8)),
            post.new_empty((0, 28)),
        )

    h = hidden.float()
    if shared is not None:
        h = (shared.float() + float(alpha) * h).to(torch.bfloat16).float()
    r = residual.view(rows, 4, 7168).float()
    val = (r + post.unsqueeze(-1) * h.unsqueeze(1)).to(torch.bfloat16)
    if soft_clamp_limit is not None:
        lim = float(soft_clamp_limit)
        val = (lim * torch.tanh(val.float() / lim)).to(torch.bfloat16)
    updated = val.reshape(rows, 4 * 7168)

    # Reshape into [rows, 28 splits, 4 warps, 4 virtual rows, 16 lanes, 4 elems].
    x = updated.float().view(rows, 28, 4, 4, 16, 4)
    w = weight[:8].view(8, 28, 4, 4, 16, 4)

    def _reduce_tree(z: torch.Tensor) -> torch.Tensor:
        # Per-lane local sum: (z0 + z2) + (z1 + z3)
        s = (z[..., 0] + z[..., 2]) + (z[..., 1] + z[..., 3])
        # Stride 8, 4, 2, 1 (row_shr adds upper onto lower, i.e., hi + lo)
        v = s[..., 8:16] + s[..., 0:8]
        v = v[..., 4:8] + v[..., 0:4]
        v = v[..., 2:4] + v[..., 0:2]
        v = v[..., 1] + v[..., 0]
        # Per-warp 4 virtual rows: (R3 + R2) + (R1 + R0)
        p01 = v[..., 1] + v[..., 0]
        p23 = v[..., 3] + v[..., 2]
        warp_sum = p23 + p01
        # Across 4 virtual warps: ((p0 + p1) + p2) + p3
        return (
            (warp_sum[..., 0] + warp_sum[..., 1]) + warp_sum[..., 2]
        ) + warp_sum[..., 3]

    squares = _reduce_tree(x * x)
    # [rows, 28, 8]
    partial = torch.stack(
        [_reduce_tree(x * w[g].unsqueeze(0)) for g in range(8)], dim=-1
    )
    return updated, partial, squares


def _triton_ref(
    hidden: torch.Tensor,
    residual: torch.Tensor,
    post: torch.Tensor,
    weight: torch.Tensor,
    *,
    soft_clamp_limit=None,
    shared=None,
    alpha: float = 1.0,
):
    import triton
    import triton.language as tl
    from triton.language.extra import libdevice

    @triton.jit
    def _ref_kernel(
        X,
        R,
        Post,
        W,
        Updated,
        Partial,
        Squares,
        WIDTH: tl.constexpr,
        D: tl.constexpr,
        SPLITS: tl.constexpr,
        BLOCK: tl.constexpr,
        LIMIT: tl.constexpr = 0.0,
        Shared=None,
        ALPHA: tl.constexpr = 1.0,
    ):
        token, split = tl.program_id(0), tl.program_id(1)
        col = split * BLOCK + tl.arange(0, BLOCK)
        gates = tl.arange(0, 8)
        res = tl.load(R + token * WIDTH + col).to(tl.float32)
        hid = tl.load(X + token * D + col % D).to(tl.float32)
        if Shared is not None:
            sh = tl.load(Shared + token * D + col % D).to(tl.float32)
            hid = (sh + ALPHA * hid).to(tl.bfloat16).to(tl.float32)
        pk = tl.load(Post + token * 4 + col // D)
        val = (res + pk * hid).to(tl.bfloat16)
        if LIMIT > 0:
            val = (LIMIT * libdevice.tanh(tl.div_rn(val.to(tl.float32), LIMIT))).to(
                tl.bfloat16
            )
        tl.store(Updated + token * WIDTH + col, val)
        x = val.to(tl.float32)
        w = tl.load(W + gates[:, None] * WIDTH + col[None, :])
        dots = tl.sum(w * x[None, :], 1)
        tl.store(Partial + (token * SPLITS + split) * 8 + gates, dots)
        tl.store(Squares + token * SPLITS + split, tl.sum(x * x, 0))

    rows, width = residual.shape
    splits = width // 1024
    updated = torch.empty_like(residual)
    partial = post.new_empty((rows, splits, 8))
    squares = post.new_empty((rows, splits))
    if rows:
        with torch.cuda.device(hidden.device):
            _ref_kernel[(rows, splits)](
                hidden,
                residual,
                post,
                weight,
                updated,
                partial,
                squares,
                width,
                hidden.shape[1],
                splits,
                1024,
                0.0 if soft_clamp_limit is None else float(soft_clamp_limit),
                shared,
                float(alpha),
                num_warps=4,
                enable_fp_fusion=False,
            )
    return updated, partial, squares


def test_public_exports() -> None:
    for name in (
        "can_use_ihc_post_reduce",
        "ihc_post_reduce",
        "is_ihc_post_reduce_prepared",
        "prepare_ihc_post_reduce",
    ):
        assert name in lightop.norm.__all__
        assert hasattr(lightop.norm, name)


def test_ihc_post_reduce_zero_rows() -> None:
    _require_gfx938()
    hidden, residual, shared, post, weight = _make_inputs(0, 100)
    assert can_use_ihc_post_reduce(hidden, residual, post, weight)
    u, p, s = ihc_post_reduce(hidden, residual, post, weight)
    assert u.shape == (0, 28672) and u.dtype == torch.bfloat16
    assert p.shape == (0, 28, 8) and p.dtype == torch.float32
    assert s.shape == (0, 28) and s.dtype == torch.float32


@pytest.mark.parametrize("rows", [1, 3, 7, 16, 47, 48, 127, 128, 511, 512, 1024])
def test_ihc_post_reduce_dispatch_bit_exact_and_deterministic(rows: int) -> None:
    _require_gfx938()
    hidden, residual, shared, post, weight = _make_inputs(rows, 2027 + rows)
    modes = (
        (False, None, 1.0),
        (False, 50000.0, 1.0),
        (True, None, 1.5),
        (True, 50000.0, 2.0),
    )
    for use_shared, limit, alpha in modes:
        sh = shared if use_shared else None
        assert can_use_ihc_post_reduce(
            hidden,
            residual,
            post,
            weight,
            soft_clamp_limit=limit,
            shared=sh,
            alpha=alpha,
        )
        u_tree, p_tree, s_tree = _exact_tree_ref(
            hidden, residual, post, weight, soft_clamp_limit=limit, shared=sh, alpha=alpha
        )
        u_tri, p_tri, s_tri = _triton_ref(
            hidden, residual, post, weight, soft_clamp_limit=limit, shared=sh, alpha=alpha
        )
        for _ in range(5):
            u_hip, p_hip, s_hip = ihc_post_reduce(
                hidden,
                residual,
                post,
                weight,
                soft_clamp_limit=limit,
                shared=sh,
                alpha=alpha,
            )
            torch.testing.assert_close(u_hip, u_tree, rtol=0, atol=0)
            torch.testing.assert_close(p_hip, p_tree, rtol=0, atol=0)
            torch.testing.assert_close(s_hip, s_tree, rtol=0, atol=0)
            torch.testing.assert_close(u_hip, u_tri, rtol=0, atol=0)
            torch.testing.assert_close(p_hip, p_tri, rtol=0, atol=0)
            torch.testing.assert_close(s_hip, s_tri, rtol=0, atol=0)


def test_ihc_post_reduce_distinct_virtual_row_and_warp_groups() -> None:
    """Assign distinct magnitudes per virtual warp (w=0..3) and virtual row
    (r=0..3) within each 1024-column split so any shared-memory race between
    p0/p1 or p2/p3 or any mis-ordered reduction fails immediately."""
    _require_gfx938()
    rows = 128
    hidden = torch.zeros((rows, 7168), device="cuda", dtype=torch.bfloat16)
    shared = torch.zeros((rows, 7168), device="cuda", dtype=torch.bfloat16)
    post = torch.zeros((rows, 4), device="cuda", dtype=torch.float32)

    # Shape [rows, 28 splits, 4 virtual warps, 4 virtual rows, 64 elems]
    res_view = torch.empty((rows, 28, 4, 4, 64), device="cuda", dtype=torch.bfloat16)
    for w_idx in range(4):
        for r_idx in range(4):
            # Distinct power-of-two/non-commuting magnitudes per (w, r) slot.
            val = float((w_idx + 1) * 16 + (1 << r_idx))
            res_view[:, :, w_idx, r_idx, :] = val
    residual = res_view.reshape(rows, 4 * 7168).contiguous()

    w_view = torch.empty((8, 28, 4, 4, 64), device="cuda", dtype=torch.float32)
    for g in range(8):
        for w_idx in range(4):
            for r_idx in range(4):
                w_view[g, :, w_idx, r_idx, :] = (g + 1) * 0.25 + (w_idx * 4 + r_idx) * 0.0625
    weight = w_view.reshape(8, 4 * 7168).contiguous()

    for use_shared, limit in ((False, None), (False, 50000.0), (True, 50000.0)):
        sh = shared if use_shared else None
        u_ref, p_ref, s_ref = _exact_tree_ref(
            hidden, residual, post, weight, soft_clamp_limit=limit, shared=sh, alpha=1.0
        )
        for _ in range(5):
            u_hip, p_hip, s_hip = ihc_post_reduce(
                hidden,
                residual,
                post,
                weight,
                soft_clamp_limit=limit,
                shared=sh,
                alpha=1.0,
            )
            torch.testing.assert_close(u_hip, u_ref, rtol=0, atol=0)
            torch.testing.assert_close(p_hip, p_ref, rtol=0, atol=0)
            torch.testing.assert_close(s_hip, s_ref, rtol=0, atol=0)


def test_ihc_post_reduce_soft_clamp_edges_and_extra_weight_rows() -> None:
    """Exercise |x| > 2048 for limit=50000, custom limits, and weight[8:] = NaN."""
    _require_gfx938()
    hidden, residual, shared, post, weight = _make_inputs(32, 909, weight_rows=24)
    weight[8:] = float("nan")
    residual[0, :64] = 3000.0
    residual[1, :64] = -12000.0
    residual[2, :64] = 60000.0

    for limit in (50000.0, 10.0):
        u_ref, p_ref, s_ref = _exact_tree_ref(
            hidden,
            residual,
            post,
            weight,
            soft_clamp_limit=limit,
            shared=shared,
            alpha=2.0,
        )
        u_hip, p_hip, s_hip = ihc_post_reduce(
            hidden,
            residual,
            post,
            weight,
            soft_clamp_limit=limit,
            shared=shared,
            alpha=2.0,
        )
        torch.testing.assert_close(u_hip, u_ref, rtol=0, atol=0)
        torch.testing.assert_close(p_hip, p_ref, rtol=0, atol=0)
        torch.testing.assert_close(s_hip, s_ref, rtol=0, atol=0)
        assert torch.isfinite(p_hip).all()
        assert torch.isfinite(s_hip).all()


def test_ihc_post_reduce_rejects_invalid_inputs() -> None:
    _require_gfx938()
    h, r, sh, p, w = _make_inputs(8, 333)
    assert can_use_ihc_post_reduce(h, r, p, w, soft_clamp_limit=50000.0, shared=sh, alpha=2.0)

    # Misaligned hidden (2-byte offset, not 8-byte aligned)
    h_buf = torch.randn((8 * 7168 + 4,), device="cuda", dtype=torch.bfloat16)
    h_unaligned = h_buf[1 : 1 + 8 * 7168].view(8, 7168)
    assert h_unaligned.is_contiguous() and h_unaligned.data_ptr() % 8 != 0

    # Misaligned weight (4-byte offset, not 16-byte aligned)
    w_buf = torch.randn((8 * 28672 + 4,), device="cuda", dtype=torch.float32)
    w_unaligned = w_buf[1 : 1 + 8 * 28672].view(8, 28672)
    assert w_unaligned.is_contiguous() and w_unaligned.data_ptr() % 16 != 0

    bad_cases = [
        (h.cpu(), r.cpu(), p.cpu(), w.cpu(), None, None, 1.0),
        (h.float(), r, p, w, None, None, 1.0),
        (h, r.float(), p, w, None, None, 1.0),
        (h, r, p.bfloat16(), w, None, None, 1.0),
        (h, r, p, w.bfloat16(), None, None, 1.0),
        (h[:, :7160].contiguous(), r, p, w, None, None, 1.0),
        (h, r[:, :28600].contiguous(), p, w, None, None, 1.0),
        (h, r, p[:, :3].contiguous(), w, None, None, 1.0),
        (h, r, p, w[:7].contiguous(), None, None, 1.0),
        (h_unaligned, r, p, w, None, None, 1.0),
        (h, r, p, w_unaligned, None, None, 1.0),
        (h, r, p, w, 0.0, None, 1.0),
        (h, r, p, w, 1e-50, None, 1.0),
        (h, r, p, w, -10.0, None, 1.0),
        (h, r, p, w, float("nan"), None, 1.0),
        (h, r, p, w, float("inf"), None, 1.0),
        (h, r, p, w, True, None, 1.0),
        (h, r, p, w, None, None, float("nan")),
        (h, r, p, w, None, None, float("inf")),
        (h, r, p, w, None, None, True),
        (h, r, p, w, None, sh[:4].contiguous(), 1.0),
        (h, r, p, w, None, sh.float(), 1.0),
    ]
    for bh, br, bp, bw, blim, bsh, balpha in bad_cases:
        assert not can_use_ihc_post_reduce(
            bh, br, bp, bw, soft_clamp_limit=blim, shared=bsh, alpha=balpha
        )
        with pytest.raises(ValueError):
            ihc_post_reduce(
                bh, br, bp, bw, soft_clamp_limit=blim, shared=bsh, alpha=balpha
            )


def test_ihc_post_reduce_capture_guard_and_cuda_graph_replay(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _require_gfx938()
    ihc_mod._launch_fn.cache_clear()
    assert not is_ihc_post_reduce_prepared()

    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    with pytest.raises(RuntimeError, match="prepare_ihc_post_reduce"):
        ihc_mod._launch_fn()
    monkeypatch.undo()

    prepare_ihc_post_reduce()
    assert is_ihc_post_reduce_prepared()

    h_buf, r_buf, sh_buf, p_buf, w_buf = _make_inputs(160, 777)
    torch.cuda.synchronize()

    for use_shared, limit in ((False, None), (False, 50000.0), (True, 50000.0)):
        sh = sh_buf if use_shared else None
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            u_g, p_g, s_g = ihc_post_reduce(
                h_buf,
                r_buf,
                p_buf,
                w_buf,
                soft_clamp_limit=limit,
                shared=sh,
                alpha=2.0 if use_shared else 1.0,
            )

        nh, nr, nsh, np_, _ = _make_inputs(160, 888)
        h_buf.copy_(nh)
        r_buf.copy_(nr)
        sh_buf.copy_(nsh)
        p_buf.copy_(np_)
        graph.replay()
        u_e, p_e, s_e = ihc_post_reduce(
            nh,
            nr,
            np_,
            w_buf,
            soft_clamp_limit=limit,
            shared=nsh if use_shared else None,
            alpha=2.0 if use_shared else 1.0,
        )
        torch.cuda.synchronize()

        torch.testing.assert_close(u_g, u_e, rtol=0, atol=0)
        torch.testing.assert_close(p_g, p_e, rtol=0, atol=0)
        torch.testing.assert_close(s_g, s_e, rtol=0, atol=0)


def test_ihc_post_reduce_uses_input_device_context(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Launch must enter with torch.cuda.device(hidden.device) when current_device differs."""
    _require_gfx938()

    seen_devs = []
    active_dev = [1]

    class _SpyDevice:
        def __init__(self, d):
            self._d = d
            self._prev = None

        def __enter__(self):
            self._prev = active_dev[0]
            active_dev[0] = torch.device(self._d).index
            return self

        def __exit__(self, *exc):
            active_dev[0] = self._prev
            return False

    h, r, _, p, w = _make_inputs(16, 42)

    def _spy_launch():
        seen_devs.append(active_dev[0])
        return lambda *args: 0

    monkeypatch.setattr(torch.cuda, "device", _SpyDevice)
    monkeypatch.setattr(ihc_mod, "_launch_fn", _spy_launch)
    ihc_post_reduce(h, r, p, w)
    assert seen_devs == [0]
    monkeypatch.undo()

    if torch.cuda.device_count() >= 2:
        props1 = torch.cuda.get_device_properties(1)
        if getattr(props1, "gcnArchName", "").split(":")[0] == "gfx938":
            with torch.cuda.device(1):
                h1, r1, sh1, p1, w1 = _make_inputs(32, 555)
                u_ref, p_ref, s_ref = ihc_post_reduce(
                    h1, r1, p1, w1, soft_clamp_limit=50000.0, shared=sh1, alpha=2.0
                )
                torch.cuda.synchronize(1)
            with torch.cuda.device(0):
                u_cross, p_cross, s_cross = ihc_post_reduce(
                    h1, r1, p1, w1, soft_clamp_limit=50000.0, shared=sh1, alpha=2.0
                )
            torch.cuda.synchronize(1)
            torch.testing.assert_close(u_cross, u_ref, rtol=0, atol=0)
            torch.testing.assert_close(p_cross, p_ref, rtol=0, atol=0)
            torch.testing.assert_close(s_cross, s_ref, rtol=0, atol=0)


@pytest.mark.parametrize("rows", [0, 1, 7, 47, 48, 128, 255, 256, 512, 1024])
def test_ihc_post_reduce_fast_wave64_accuracy_and_determinism(rows: int) -> None:
    """fast_wave64 must match updated bit-for-bit and partial/squares within FP32 rounding."""
    _require_gfx938()
    hidden, residual, shared, post, weight = _make_inputs(rows, 9001 + rows)
    if rows > 0:
        # Inject extreme values > 2048 to exercise the cold tanhf path on cap=1.
        residual[0, :16] = 4096.0
        residual[0, 16:32] = -8192.0
    modes = (
        (None, None, 1.0),
        (50000.0, None, 1.0),
        (12.5, None, 1.0),
        (None, shared, 1.0),
        (50000.0, shared, 2.0),
        (12.5, shared, -0.5),
    )
    for limit, sh, alpha in modes:
        assert can_use_ihc_post_reduce(
            hidden,
            residual,
            post,
            weight,
            soft_clamp_limit=limit,
            shared=sh,
            alpha=alpha,
            reduction_mode="fast_wave64",
        )
        u_ref, p_ref, s_ref = _exact_tree_ref(
            hidden,
            residual,
            post,
            weight,
            soft_clamp_limit=limit,
            shared=sh,
            alpha=alpha,
        )
        u1, p1, s1 = ihc_post_reduce(
            hidden,
            residual,
            post,
            weight,
            soft_clamp_limit=limit,
            shared=sh,
            alpha=alpha,
            reduction_mode="fast_wave64",
        )
        u2, p2, s2 = ihc_post_reduce(
            hidden,
            residual,
            post,
            weight,
            soft_clamp_limit=limit,
            shared=sh,
            alpha=alpha,
            reduction_mode="fast_wave64",
        )
        torch.cuda.synchronize()
        # Updated BF16 residual must be 0-bit identical and deterministic.
        torch.testing.assert_close(u1, u_ref, rtol=0, atol=0)
        torch.testing.assert_close(u1, u2, rtol=0, atol=0)
        torch.testing.assert_close(p1, p2, rtol=0, atol=0)
        torch.testing.assert_close(s1, s2, rtol=0, atol=0)
        if rows > 0:
            # Row 0 contains +/-8192 cancellation values; check tight FP32 bounds
            # on normal rows and cancellation-safe bounds on row 0.
            torch.testing.assert_close(p1[:1], p_ref[:1], rtol=2e-4, atol=1e-2)
            torch.testing.assert_close(s1[:1], s_ref[:1], rtol=1e-5, atol=1e-1)
            if rows > 1:
                torch.testing.assert_close(p1[1:], p_ref[1:], rtol=1e-5, atol=1e-4)
                torch.testing.assert_close(s1[1:], s_ref[1:], rtol=1e-5, atol=1e-4)


def test_ihc_post_reduce_fast_wave64_validation_and_cuda_graph() -> None:
    _require_gfx938()
    hidden, residual, shared, post, weight = _make_inputs(300, 777)
    assert not can_use_ihc_post_reduce(
        hidden, residual, post, weight, reduction_mode="unknown"
    )
    with pytest.raises(ValueError):
        ihc_post_reduce(hidden, residual, post, weight, reduction_mode="unknown")

    # 8-byte aligned (not 16-byte aligned) tensor must be accepted by exact_tree
    # and rejected by fast_wave64.
    buf = torch.randn((300 * 7168 + 8,), device="cuda", dtype=torch.bfloat16)
    h8 = buf[4 : 4 + 300 * 7168].view(300, 7168)
    assert h8.data_ptr() % 8 == 0 and h8.data_ptr() % 16 != 0
    assert can_use_ihc_post_reduce(h8, residual, post, weight, reduction_mode="exact_tree")
    assert not can_use_ihc_post_reduce(h8, residual, post, weight, reduction_mode="fast_wave64")

    prepare_ihc_post_reduce()
    u_e, p_e, s_e = ihc_post_reduce(
        hidden,
        residual,
        post,
        weight,
        soft_clamp_limit=50000.0,
        shared=shared,
        alpha=2.0,
        reduction_mode="fast_wave64",
    )
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        u_g, p_g, s_g = ihc_post_reduce(
            hidden,
            residual,
            post,
            weight,
            soft_clamp_limit=50000.0,
            shared=shared,
            alpha=2.0,
            reduction_mode="fast_wave64",
        )
    g.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(u_g, u_e, rtol=0, atol=0)
    torch.testing.assert_close(p_g, p_e, rtol=0, atol=0)
    torch.testing.assert_close(s_g, s_e, rtol=0, atol=0)


@pytest.mark.parametrize(
    "hidden_dim,streams,rows",
    [
        (1024, 1, 64),
        (2048, 2, 129),
        (4096, 4, 300),
    ],
)
def test_ihc_post_reduce_fast_wave64_generalized_widths_and_fallback(
    hidden_dim: int, streams: int, rows: int
) -> None:
    """fast_wave64 supports arbitrary stream counts and hidden widths divisible by 1024."""
    _require_gfx938()
    torch.manual_seed(hidden_dim + streams * 17 + rows)
    width = streams * hidden_dim
    splits = width // 1024
    hidden = torch.randn((rows, hidden_dim), device="cuda", dtype=torch.bfloat16)
    residual = torch.randn((rows, width), device="cuda", dtype=torch.bfloat16)
    shared = torch.randn((rows, hidden_dim), device="cuda", dtype=torch.bfloat16)
    post = torch.rand((rows, streams), device="cuda", dtype=torch.float32) * 2.0
    weight = torch.randn((8, width), device="cuda", dtype=torch.float32)

    # exact_tree remains locked to (7168, 4), while fast_wave64 accepts generalized shapes.
    assert not can_use_ihc_post_reduce(
        hidden, residual, post, weight, reduction_mode="exact_tree"
    )
    assert can_use_ihc_post_reduce(
        hidden,
        residual,
        post,
        weight,
        soft_clamp_limit=50000.0,
        shared=shared,
        alpha=1.5,
        reduction_mode="fast_wave64",
    )

    u_got, p_got, s_got = ihc_post_reduce(
        hidden,
        residual,
        post,
        weight,
        soft_clamp_limit=50000.0,
        shared=shared,
        alpha=1.5,
        reduction_mode="fast_wave64",
    )
    torch.cuda.synchronize()
    assert u_got.shape == (rows, width)
    assert p_got.shape == (rows, splits, 8)
    assert s_got.shape == (rows, splits)

    h_f = (shared.float() + 1.5 * hidden.float()).to(torch.bfloat16).float()
    r_f = residual.view(rows, streams, hidden_dim).float()
    val = (r_f + post.unsqueeze(-1) * h_f.unsqueeze(1)).to(torch.bfloat16)
    val = (50000.0 * torch.tanh(val.float() / 50000.0)).to(torch.bfloat16)
    u_ref = val.reshape(rows, width)
    x_sp = u_ref.double().view(rows, splits, 1024)
    w_sp = weight[:8].double().view(8, splits, 1024)
    s_ref = (x_sp * x_sp).sum(dim=-1).float()
    p_ref = torch.einsum("rsn,gsn->rsg", x_sp, w_sp).float()

    torch.testing.assert_close(u_got, u_ref, rtol=0, atol=0)
    torch.testing.assert_close(p_got, p_ref, rtol=1e-4, atol=2e-4)
    torch.testing.assert_close(s_got, s_ref, rtol=1e-5, atol=2e-4)

    # Non-divisible width must be rejected cleanly by fast_wave64.
    bad_d = 1536
    bad_h = torch.randn((16, bad_d), device="cuda", dtype=torch.bfloat16)
    bad_r = torch.randn((16, 4 * bad_d), device="cuda", dtype=torch.bfloat16)
    bad_p = torch.rand((16, 4), device="cuda", dtype=torch.float32)
    bad_w = torch.randn((8, 4 * bad_d), device="cuda", dtype=torch.float32)
    assert not can_use_ihc_post_reduce(
        bad_h, bad_r, bad_p, bad_w, reduction_mode="fast_wave64"
    )
    with pytest.raises(ValueError):
        ihc_post_reduce(bad_h, bad_r, bad_p, bad_w, reduction_mode="fast_wave64")
