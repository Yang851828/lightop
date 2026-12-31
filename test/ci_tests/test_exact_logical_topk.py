# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""GPU CI tests for lightop.attention.exact_logical_topk on gfx938."""

import pytest
import torch

from lightop.attention import (
    can_use_exact_logical_topk,
    exact_logical_topk,
    is_exact_logical_topk_prepared,
    prepare_exact_logical_topk,
)


def _require_gfx938() -> None:
    if not (torch.version.hip and torch.cuda.is_available()):
        pytest.skip("HIP GPU required")
    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    if getattr(props, "gcnArchName", "").split(":")[0] != "gfx938":
        pytest.skip("gfx938 GPU required")


def _ref_exact_logical_topk(logits: torch.Tensor, ends: torch.Tensor, k: int) -> torch.Tensor:
    """Exact CPU reference using IEEE-754 total bit order + smallest-ID tie break."""
    rows, width = logits.shape
    raw = logits.detach().cpu().view(torch.int32).to(torch.int64) & 0xFFFFFFFF
    # Map float32 bits to unsigned monotone order matching kernel's ordered()
    ordered = torch.where((raw & 0x80000000) != 0, (~raw) & 0xFFFFFFFF, raw ^ 0x80000000)
    ends_c = ends.detach().cpu().tolist()
    out = torch.full((rows, k), -1, dtype=torch.int32)
    for r in range(rows):
        n = min(max(0, ends_c[r]), width)
        if n <= k:
            out[r, :n] = torch.arange(n, dtype=torch.int32)
            continue
        # Stable descending sort on monotone keys preserves ascending col order on ties
        picked = torch.sort(ordered[r, :n], descending=True, stable=True).indices[:k]
        out[r] = picked.sort().values.to(torch.int32)
    return out


def _assert_set_exact(
    got: torch.Tensor,
    ref_sorted: torch.Tensor,
    ends: torch.Tensor,
    width: int,
) -> None:
    got_c = got.detach().cpu()
    ref_c = ref_sorted.detach().cpu()
    ends_c = ends.detach().cpu()
    # Strictly reject bogus negative values (e.g. -2); only -1 is valid padding.
    assert not bool((got_c < -1).any()), f"Unexpected negative ID < -1: min={got_c.min().item()}"
    k = got_c.shape[1]
    for r in range(got_c.shape[0]):
        n = min(max(0, int(ends_c[r].item())), width)
        valid_cnt = min(n, k)
        row = got_c[r]
        pad_mask = row == -1
        assert int(pad_mask.sum().item()) == k - valid_cnt
        if valid_cnt > 0:
            valid = row[~pad_mask]
            assert int(valid.min().item()) >= 0 and int(valid.max().item()) < n
    got_sorted = torch.where(got_c >= 0, got_c, 2147483647).sort(dim=-1).values
    got_sorted = torch.where(got_sorted < 2147483647, got_sorted, -1)
    torch.testing.assert_close(got_sorted, ref_c, rtol=0, atol=0)


@pytest.mark.parametrize(
    "rows,width,stride,k",
    [
        (0, 64, 64, 16),
        (10, 128, 128, 32),          # n <= Capacity
        (10, 3584, 3584, 512),       # n == Capacity
        (10, 3800, 3800, 512),       # Capacity < n < Samples -> fallback
        (10, 8192, 8224, 1024),      # padded stride, aligned
        (10, 8193, 8195, 1024),      # unaligned odd stride -> scalar fallback
        (16, 32768, 33280, 1024),    # large N typical prefill
        (10, 131072, 131584, 1024),  # 256K production key width
        (4, 8192, 8192, 4096),       # k > Capacity -> full radix fallback
    ],
)
def test_exact_logical_topk_shapes_and_distributions(
    rows: int, width: int, stride: int, k: int
) -> None:
    _require_gfx938()
    torch.manual_seed(8100 + width + k)
    buf = torch.randn((rows, stride), device="cuda", dtype=torch.float32)
    if rows >= 10:
        buf[0].zero_()                              # non-empty all +0.0 long row!
        buf[1] = torch.relu(buf[1] - 2.3)           # ~99% zero plateau (Fast Path 2!)
        buf[2] = torch.relu(buf[2])                 # ~50% zero
        buf[3].fill_(-0.0)                          # -0.0 vs +0.0
        buf[3, 17] = 0.0
        buf[4, 5] = float("inf")
        buf[4, 9] = float("-inf")
        buf[4, 11] = float("nan")
        buf[5].fill_(1.5)                           # all equal non-zero
        buf[6, : min(2000, width)] = 10.0           # skewed sink/local ties
    logits = buf[:, :width]
    ends = torch.full((rows,), width, device="cuda", dtype=torch.int32)
    if rows >= 10:
        # Row 0 stays full width (ends[0] == width) so all-zero long row is tested!
        ends[7] = min(k // 2, width)  # n < k -> -1 padding
        ends[8] = 0                   # empty row -> all -1 padding
        ends[9] = -5                  # negative end clamped to 0 -> all -1 padding

    assert can_use_exact_logical_topk(logits, ends, k)
    got = exact_logical_topk(logits, ends, k)
    torch.cuda.synchronize()
    assert got.shape == (rows, k) and got.dtype == torch.int32
    if rows > 0:
        ref = _ref_exact_logical_topk(logits, ends, k)
        _assert_set_exact(got, ref, ends, width)

def test_exact_logical_topk_validation_and_graph() -> None:
    _require_gfx938()
    prepare_exact_logical_topk()
    assert is_exact_logical_topk_prepared()

    logits = torch.randn((16, 8192), device="cuda", dtype=torch.float32)
    ends = torch.full((16,), 8192, device="cuda", dtype=torch.int32)
    out = torch.empty((16, 1024), device="cuda", dtype=torch.int32)
    assert can_use_exact_logical_topk(logits, ends, 1024, out=out)
    # Invalid dtypes, shapes, overlap, requires_grad
    assert not can_use_exact_logical_topk(logits.bfloat16(), ends, 1024)
    assert not can_use_exact_logical_topk(logits, ends.long(), 1024)
    assert not can_use_exact_logical_topk(logits, ends, 0)
    assert not can_use_exact_logical_topk(logits, ends, True)
    assert not can_use_exact_logical_topk(logits.clone().requires_grad_(True), ends, 1024)
    assert not can_use_exact_logical_topk(logits, ends, 1024, out=logits[:, :1024].view(torch.int32))

    # Strided overlap detection: logits = buf[:, :512] has numel = 8192 floats,
    # while physical span covers [0, 15 * 1024 + 512) = [0, 15872) floats.
    # Placing out at buf[10:11, :] (offset 10240..11264) sits past numel*4 yet overlaps physically!
    strided_buf = torch.randn((16, 1024), device="cuda", dtype=torch.float32)
    strided_logits = strided_buf[:, :512]
    strided_out = strided_buf[10:11, :].view(torch.int32).reshape(16, 64)
    assert not can_use_exact_logical_topk(strided_logits, ends, 64, out=strided_out)

    # CUDA Graph capture, replay #1, then in-place mutate logits + ends and replay #2
    ref1 = exact_logical_topk(logits, ends, 1024)
    out_g = torch.full((16, 1024), -2, device="cuda", dtype=torch.int32)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        exact_logical_topk(logits, ends, 1024, out=out_g)
    g.replay()
    torch.cuda.synchronize()
    ref1_sorted = torch.where(ref1 >= 0, ref1, 2147483647).sort(dim=-1).values
    ref1_sorted = torch.where(ref1_sorted < 2147483647, ref1_sorted, -1)
    _assert_set_exact(out_g, ref1_sorted, ends, 8192)

    # Mutate logits & ends in-place (include ReLU 99% zero plateau and ends < k)
    new_logits = torch.randn_like(logits)
    new_logits[0].zero_()
    new_logits[1] = torch.relu(new_logits[1] - 2.3)
    logits.copy_(new_logits)
    ends.copy_(torch.tensor([8192, 8192, 500, 0] + [8192] * 12, device="cuda", dtype=torch.int32))
    out_g.fill_(-2)
    g.replay()
    ref2 = _ref_exact_logical_topk(logits, ends, 1024)
    torch.cuda.synchronize()
    _assert_set_exact(out_g, ref2, ends, 8192)
    assert not torch.equal(ref1_sorted.cpu(), ref2.cpu())


def test_exact_logical_topk_coarse_fallback_adversarial() -> None:
    """Exercise all 3 levels of the 11-bit/11-bit/10-bit coarse histogram fallback."""
    _require_gfx938()
    torch.manual_seed(9200)
    rows, width, k = 8, 65536, 1024
    buf = torch.randn((rows, width + 32), device="cuda", dtype=torch.float32)

    # Hide > kCapacity (3584) high values inside gaps between propose's 128x32 sample blocks
    # so propose under-estimates pivot and forces gt > kCapacity -> coarse_fallback_prep.
    gap_idx = []
    for g in range(127):
        base = ((g * (width - 32) // 128) & ~3) + 64
        gap_idx.extend(range(base, min(base + 48, width)))
    gap_t = torch.tensor(gap_idx, device="cuda", dtype=torch.long)

    # Row 0: Level-0 (2-pass 11-bit) fallback on Gaussian spike
    buf[0, gap_t] = torch.randn(gap_t.numel(), device="cuda", dtype=torch.float32) + 8.0
    # Row 1: Level-1 (3-pass 22-bit) narrow cluster > kCapacity in same 11-bit bin
    buf[1, gap_t] = 10.0 + torch.rand(gap_t.numel(), device="cuda", dtype=torch.float32) * 0.01
    # Row 2: Level-2 (4-pass 32-bit exact tie) > kCapacity identical values hidden in gaps
    buf[2].zero_()
    buf[2, gap_t] = 5.0
    # Row 3: Level-2 with mixed strictly-greater + massive tie plateau
    buf[3].zero_()
    buf[3, gap_t[:250]] = 9.0
    buf[3, gap_t[250:]] = 5.0
    # Row 4: All-negative values hidden in gaps (negative IEEE-754 bit-order fallback)
    buf[4] = -torch.abs(buf[4]) - 20.0
    buf[4, gap_t] = -1.0 - torch.rand(gap_t.numel(), device="cuda", dtype=torch.float32) * 0.5
    # Row 5: Extreme narrow 22-bit cluster forcing Level-2 with distinct mantissa bits
    buf[5, gap_t] = 1.0 + torch.rand(gap_t.numel(), device="cuda", dtype=torch.float32) * 1e-6
    # Row 6: Mixed -0.0 / +0.0 / -Inf / +Inf / NaN in fallback gap
    buf[6].fill_(-0.0)
    buf[6, gap_t] = 0.0
    buf[6, gap_t[3]] = float("inf")
    buf[6, gap_t[7]] = float("nan")
    buf[6, gap_t[11]] = float("-inf")
    # Row 7: Plain Gaussian control

    ends = torch.full((rows,), width, device="cuda", dtype=torch.int32)
    for logits in (buf[:, :width], buf[:, 1 : width + 1]):  # aligned + unaligned
        got = exact_logical_topk(logits, ends, k)
        torch.cuda.synchronize()
        ref = _ref_exact_logical_topk(logits, ends, k)
        _assert_set_exact(got, ref, ends, width)


def test_exact_logical_topk_unique_early_exit_and_pad_boundaries() -> None:
    """Stress finish_cached s.tied == 1 early-exit (key & ID) and multi-iter n <= k pad."""
    _require_gfx938()
    # 1. Key unique early-exit & ID unique early-exit inside finish_cached (n <= kCapacity):
    #    Place candidates across distinct waves (indices 0..3071) so cross-wave ordering
    #    exercises s.unique_val synchronization cleanly.
    rows, width, k = 4, 3072, 1024
    logits = torch.full((rows, width), -100.0, device="cuda", dtype=torch.float32)
    # Row 0: 1023 large values (> 1000) + 1 unique boundary value (1.2345) in high wave
    logits[0, :1023] = 2000.0
    logits[0, 2999] = 1.2345
    # Row 1: 1023 large values + 2 sparse tied values (1255, 2310) in different
    #        shift=8 ID buckets so the ID radix pass hits s.tied == 1 (hit_unique_id)
    #        at shift=8 and must select 1255 while excluding 2310.
    logits[1, :1023] = 2000.0
    logits[1, 1255] = 5.0
    logits[1, 2310] = 5.0
    # Row 2: Exact single unique key in mid wave, all others smaller with same top byte
    logits[2, :1023] = 1024.0 + torch.arange(1023, device="cuda", dtype=torch.float32)
    logits[2, 1537] = 0.000123
    # Row 3: Exact boundary tie across >1024 slots with unique winning ID in byte 1
    logits[3, :] = 3.0
    logits[3, 0:512] = 10.0

    ends = torch.full((rows,), width, device="cuda", dtype=torch.int32)
    got = exact_logical_topk(logits, ends, k)
    torch.cuda.synchronize()
    ref = _ref_exact_logical_topk(logits, ends, k)
    _assert_set_exact(got, ref, ends, width)

    # 2. Multi-iteration n <= k padding loop (k > kThreads=1024) + unaligned fallback
    k_pad = 2500
    pad_logits = torch.randn((5, 2600), device="cuda", dtype=torch.float32)
    pad_ends = torch.tensor([0, 1, 1024, 1025, 2500], device="cuda", dtype=torch.int32)
    got_pad = exact_logical_topk(pad_logits[:, 1:2501], pad_ends, k_pad)
    torch.cuda.synchronize()
    ref_pad = _ref_exact_logical_topk(pad_logits[:, 1:2501], pad_ends, k_pad)
    _assert_set_exact(got_pad, ref_pad, pad_ends, 2500)


def test_exact_logical_topk_diff_overflow_ties_and_repeat_stability() -> None:
    """Regression for cross-wave sync in diff-bucket overflow, tie ID cut, and graph replay."""
    _require_gfx938()
    prepare_exact_logical_topk()

    # 1. Positive differential 16-bit bucket overflow (pivot=1.0, candidates at 8.0/16.0/32.0
    #    give diff bucket >= 384 -> clamped to 255 -> overflow branch in finish_cached_common).
    rows, width, k = 24, 131072, 1024
    ov_logits = torch.full((rows, width), 1.0, device="cuda", dtype=torch.float32)
    # Rows 0..7: exact review repro (first 1024 elems = 8.0, rest = 1.0)
    ov_logits[0:8, :1024] = 8.0
    # Rows 8..15: 1536 elems = 8.0 across low & high IDs -> overflow + tie-break inside finish_cached
    ov_logits[8:16, :768] = 8.0
    ov_logits[8:16, 65000:65768] = 8.0
    # Rows 16..23: mixed overflow values (32.0 / 16.0 / 8.0) -> overflow + full 32-bit radix pass
    ov_logits[16:24, :512] = 32.0
    ov_logits[16:24, 10000:10512] = 16.0
    ov_logits[16:24, 70000:70512] = 8.0
    ov_ends = torch.full((rows,), width, device="cuda", dtype=torch.int32)
    ov_ref = _ref_exact_logical_topk(ov_logits, ov_ends, k)

    # Repeat execution to catch any cross-wave scheduling nondeterminism
    ov_out = torch.empty((rows, k), device="cuda", dtype=torch.int32)
    for _ in range(16):
        ov_out.fill_(-2)
        exact_logical_topk(ov_logits, ov_ends, k, out=ov_out)
        torch.cuda.synchronize()
        _assert_set_exact(ov_out, ov_ref, ov_ends, width)

    # CUDA Graph replay on the overflow inputs
    g_ov = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g_ov):
        exact_logical_topk(ov_logits, ov_ends, k, out=ov_out)
    for _ in range(8):
        ov_out.fill_(-2)
        g_ov.replay()
        torch.cuda.synchronize()
        _assert_set_exact(ov_out, ov_ref, ov_ends, width)

    # 2. All-tie and boundary-tie inputs across every row_len ID radix boundary:
    #    <=256, <=65536 (2048 & 65536), <=131072 (65537 & 131072), >131072 (131073).
    for w, kw in (
        (256, 128),
        (2048, 1024),
        (65536, 1024),
        (65537, 1024),
        (131072, 1024),
        (131073, 1024),
    ):
        tie_logits = torch.full((5, w), 1.0, device="cuda", dtype=torch.float32)
        # Row 0: all equal 1.0 -> must strictly select 0..kw-1
        # Row 1: gt = kw + 64 (inside finish_cached_common) with diff-overflow + ties near tail
        tie_logits[1, : kw - 32] = 20.0
        tie_logits[1, w - 96 : w] = 10.0
        # Row 2: ties straddling 65536 boundary (when w > 65536), total_lo >= rank
        tie_logits[2, : kw - 32] = 20.0
        mid = min(65536, w)
        tie_logits[2, max(kw - 32, mid - 64) : min(w, mid + 32)] = 10.0
        # Row 3: all ties at >= 65536 (when w > 65536) to exercise total_lo < rank
        tie_logits[3, : kw - 32] = 20.0
        hi_start = max(kw - 32, w - 128)
        tie_logits[3, hi_start:w] = 10.0
        # Row 4: non-overflow differential path (1.25 / 1.0625 over 1.0) + boundary tie
        tie_logits[4, : kw - 32] = 1.25
        tie_logits[4, w - 96 : w] = 1.0625

        tie_ends = torch.full((5,), w, device="cuda", dtype=torch.int32)
        tie_ref = _ref_exact_logical_topk(tie_logits, tie_ends, kw)
        tie_out = torch.empty((5, kw), device="cuda", dtype=torch.int32)
        for _ in range(8):
            tie_out.fill_(-2)
            exact_logical_topk(tie_logits, tie_ends, kw, out=tie_out)
            torch.cuda.synchronize()
            _assert_set_exact(tie_out, tie_ref, tie_ends, w)

        if w in (2048, 131073):
            g_tie = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g_tie):
                exact_logical_topk(tie_logits, tie_ends, kw, out=tie_out)
            for _ in range(8):
                tie_out.fill_(-2)
                g_tie.replay()
                torch.cuda.synchronize()
                _assert_set_exact(tie_out, tie_ref, tie_ends, w)
