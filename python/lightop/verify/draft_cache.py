# SPDX-License-Identifier: Apache-2.0
"""Pack paged E4M3 keys without dequantizing the selected history."""

import torch
import triton
import triton.language as tl


@triton.jit
def _locate(keys, pages, length, capacity, width, PAGE: tl.constexpr):
    page = tl.maximum(keys, 0) // (PAGE // 2) * PAGE
    live = (keys >= 0) & (keys < length // 2) & (page < width)
    addr = tl.load(pages + page, live, other=-1).to(tl.int64)
    address = addr // PAGE * (PAGE // 2) + keys % (PAGE // 2)
    return address, live & (addr >= 0) & (address < capacity)


@triton.jit
def _pack(
    cache,
    ring,
    table,
    weight,
    lengths,
    picks,
    slots,
    requests,
    bank,
    raw,
    count,
    ids,
    totals,
    eps,
    rows,
    states,
    requests_limit,
    width,
    table_stride,
    ring_stride,
    time_stride,
    PAGE: tl.constexpr,
    TOP: tl.constexpr,
    STEPS: tl.constexpr,
    DIM: tl.constexpr,
    PITCH: tl.constexpr,
    TILE: tl.constexpr,
):
    b = tl.program_id(0).to(tl.int64)
    tile = tl.program_id(1)
    length = tl.maximum(tl.load(lengths + b).to(tl.int64), 0)
    req = tl.load(requests + b).to(tl.int64)
    req = tl.where(req < 0, req + requests_limit, req)
    active = (req >= 0) & (req < requests_limit)
    pages = table + tl.where(active, req, 0) * table_stride
    j = tl.arange(0, TOP)
    key = tl.load(picks + b * TOP + j).to(tl.int64)
    _, valid = _locate(key, pages, length, rows, width, PAGE)
    start = tile * TILE
    prefix = tl.sum((active & valid & (j < start)).to(tl.int32), 0)
    col = tl.arange(0, DIM)
    if start < TOP:
        x = tl.load(picks + b * TOP + start + tl.arange(0, TILE)).to(tl.int64)
        where, keep = _locate(x, pages, length, rows, width, PAGE)
        keep = keep & active
        pos = prefix + tl.cumsum(keep.to(tl.int32), 0) - 1
        data = tl.load(cache + where[:, None] * DIM + col[None, :], keep[:, None], 0)
        out = b * (TOP + STEPS) + pos
        tl.store(bank + out[:, None] * DIM + col[None, :], data, keep[:, None])
    else:
        # Each pair closes one compressed key. The remaining window has
        # at most three rows. Normalize those rows once and share the result.
        r = tile - TOP // TILE
        first = 2 * tl.maximum(length // 2 - 1, 0)
        window = length - first
        slot = tl.load(slots + b).to(tl.int64)
        ok = (slot > 0) & (slot < states) & (r < window)
        offset = slot * ring_stride + ((first + r) % 3) * time_stride
        a = tl.load(ring + offset + col, ok, other=0).to(tl.float32)
        inv = tl.rsqrt(tl.sum(a * a, 0) / DIM + eps)
        a = a * inv * tl.load(weight + col).to(tl.float32)
        rounded = tl.clamp(a, -448.0, 448.0).to(tl.float8e4nv).to(tl.float32)
        for step in tl.static_range(STEPS):
            row = b * STEPS + step
            tl.store(raw + (row * 3 + r) * DIM + col, tl.where(ok, rounded, 0.0))
        if r == 0:
            tl.store(count + b, prefix)
            size = prefix + window + STEPS
            # Compressed IDs address bank. Raw IDs address a disjoint range
            # after bank. Preserve the order of the input selection.
            base = tl.num_programs(0) * (TOP + STEPS)
            for step in tl.static_range(STEPS):
                row = b * STEPS + step
                tl.store(totals + row, size)
                for part in tl.static_range(2):
                    if part == 0:
                        i = tl.arange(0, TOP)
                    else:
                        i = TOP + tl.arange(0, PITCH - TOP)
                    relative = i - prefix
                    index = tl.where(
                        (relative >= 0) & (relative < window),
                        base + row * 3 + relative,
                        b * (TOP + STEPS) + tl.where(relative < 0, i, i - window),
                    )
                    tl.store(ids + row * PITCH + i, tl.where(i < size, index, -1))


def pack_fp8(
    cache,
    ring,
    table,
    weight,
    lengths,
    picks,
    slots,
    requests,
    *,
    eps,
    page_size,
    steps,
):
    """Compact selected page entries and reserve space for a block of new keys.

    The uint8 cache contains unit-scale E4M3FN bytes. Ring layout is
    [state, 3, dim], with slot zero reserved. Page entries hold token
    addresses and every pair of tokens represents one compressed row.
    Returns bank, raw rows, insertion offsets, physical IDs and live lengths.
    """
    if picks.ndim != 2 or cache.ndim != 2 or table.ndim != 2 or ring.ndim != 3:
        return None
    b, top = picks.shape
    rows, dim = cache.shape
    if not (
        cache.is_cuda
        and cache.dtype == torch.uint8
        and 0 < rows
        and dim == 512
        and 16 <= top <= 4096
        and top & (top - 1) == 0
        and 0 < steps <= 32
        and 0 < b * steps <= 65535
        and page_size >= 2
        and page_size % 2 == 0
        and min(table.shape) > 0
        and table.stride(1) == 1
        and ring.shape[1:] == (3, dim)
        and ring.stride(-1) == 1
        and weight.shape == (dim,)
        and weight.dtype in (torch.bfloat16, torch.float32)
        and ring.dtype == torch.bfloat16
        and 0 < eps
        and lengths.shape == slots.shape == requests.shape == (b,)
        and all(
            t.device == cache.device and not t.is_neg()
            for t in (cache, ring, weight, lengths, slots, requests, picks, table)
        )
        and all(
            t.is_contiguous() for t in (cache, weight, lengths, slots, requests, picks)
        )
        and all(
            t.dtype in (torch.int32, torch.int64)
            for t in (table, lengths, slots, requests, picks)
        )
    ):
        return None
    bank = cache.new_empty((b, top + steps, dim))
    raw = ring.new_empty((b * steps, 3, dim))
    counts = picks.new_empty(b, dtype=torch.int32)
    ids = counts.new_empty((b * steps, top + 128))
    totals = counts.new_empty(b * steps)
    tile = 16
    _pack[(b, top // tile + 3)](
        cache,
        ring,
        table,
        weight,
        lengths,
        picks,
        slots,
        requests,
        bank,
        raw,
        counts,
        ids,
        totals,
        eps,
        rows,
        len(ring),
        len(table),
        table.size(1),
        table.stride(0),
        ring.stride(0),
        ring.stride(1),
        page_size,
        top,
        steps,
        dim,
        ids.size(1),
        tile,
        num_warps=4,
    )
    return bank.view(torch.float8_e4m3fn), raw, counts, ids, totals
