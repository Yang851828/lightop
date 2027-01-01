# SPDX-License-Identifier: Apache-2.0
"""Merge eight 512-wide attention splits and up to sixteen additional keys.

Launch one wave per (row, head). Partial values and log normalizers use
[row, split, head] order. The first 1024 indices belong to the splits.
"""

import triton
import triton.language as tl


@triton.jit
def _weighted_sum(values, weights, N: tl.constexpr):
    # Reproduce the four-wave reduction in one wave without exchanging
    # 512-wide partials in LDS. Each original wave owned every fourth key.
    lo, hi = tl.split(tl.permute(tl.reshape(values, (N // 8, 2, 4, 512)), (0, 2, 3, 1)))
    w0, w1 = tl.split(tl.permute(tl.reshape(weights, (N // 8, 2, 4)), (0, 2, 1)))
    pairs = tl.fma(
        lo, tl.broadcast_to(w0[:, :, None], N // 8, 4, 512), hi * w1[:, :, None]
    )
    partial = tl.sum(pairs, 0)
    even_odd = tl.sum(tl.reshape(partial, (2, 2, 512)), 0)
    return tl.sum(even_odd, 0)


@triton.jit
def _tail_sum(weights):
    # The tail denominator combines lanes 8 then 4 apart, followed by
    # four sequential wave sums. A flat tl.sum changes BF16 tie cases.
    low, high = tl.split(tl.trans(tl.reshape(weights, (2, 8))))
    a, b = tl.split(tl.trans(tl.reshape(low + high, (2, 4))))
    even, odd = tl.split(tl.reshape(a + b, (2, 2)))
    w0, w2 = tl.split(tl.reshape(even, (1, 2)))
    w1, w3 = tl.split(tl.reshape(odd, (1, 2)))
    return tl.sum(w0 + w1 + w2 + w3, 0)


@triton.jit
def merge_splits(
    Q,
    KV,
    ids,
    counts,
    V,
    LSE,
    sink,
    out,
    scale,
    HEADS: tl.constexpr,
    SINK_HEADS: tl.constexpr = 0,
    INDEX_STRIDE: tl.constexpr = 1024 + 16,
):
    r = tl.program_id(0).to(tl.int64)
    row, head = r // HEADS, r % HEADS
    d = tl.arange(0, 512)
    p = tl.arange(0, 8)
    j = 1024 + tl.arange(0, 16)
    q = tl.load(Q + r * 512 + d).to(tl.float32)
    idx = tl.load(
        ids + row * INDEX_STRIDE + j, mask=j < tl.load(counts + row), other=-1
    )
    tail = tl.load(
        KV + idx[:, None].to(tl.int64) * 512 + d[None, :],
        mask=idx[:, None] >= 0,
        other=0.0,
    ).to(tl.float32)
    z = tl.where(idx >= 0, tl.sum(tail * q[None, :], 1) * scale, -float("inf"))
    loc = (row * 8 + p) * HEADS + head
    lse = tl.load(LSE + loc)
    # Empty splits can return an infinite LSE and undefined output.
    valid = tl.abs(lse) < float("inf")
    lse = tl.where(valid, lse, -float("inf"))
    if SINK_HEADS:
        s = tl.load(sink + head % SINK_HEADS)
    else:
        s = tl.load(sink + head)
    m = tl.maximum(tl.maximum(tl.max(z, 0), tl.max(lse, 0)), s)
    m = tl.where(m == -float("inf"), 0.0, m)
    a, b = tl.exp(z - m), tl.exp(lse - m)
    v = tl.load(V + loc[:, None] * 512 + d[None, :], mask=valid[:, None], other=0.0)
    # The sink contributes once per head, only to the denominator.
    denom = _tail_sum(a) + tl.sum(b, 0) + tl.exp(s - m)
    numerator = _weighted_sum(tail, a, 16) + _weighted_sum(v.to(tl.float32), b, 8)
    tl.store(out + r * 512 + d, tl.where(denom > 0, numerator / denom, 0.0))
