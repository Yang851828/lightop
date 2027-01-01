# SPDX-License-Identifier: Apache-2.0
"""Tensor staging, padding and masked row selection for block decoding."""

import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=["batch", "tokens", "valid"])
def extend_inputs(
    sources,
    destinations,
    batch,
    tokens,
    valid,
    counter,
    totals,
    mapping,
    slots,
    MAPPING_SIZE: tl.constexpr,
    DP: tl.constexpr,
    BLOCK: tl.constexpr,
    TOKEN_FIELDS: tl.constexpr,
    MAP_FIELD: tl.constexpr,
):
    """Copy token and batch vectors with optional index remapping and totals."""
    field = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    for i in tl.static_range(len(sources)):
        if field == i:
            if i < TOKEN_FIELDS:
                mask = col < tokens
            else:
                mask = col < batch
            values = tl.load(sources[i] + col, mask, other=0)
            tl.store(destinations[i] + col, values, mask)
            if i == MAP_FIELD and mapping is not None:
                # Resolve the request IDs as stored, including int32 narrowing
                # and PyTorch's negative indices, without a separate gather.
                idx = values.to(destinations[i].dtype.element_ty).to(tl.int64)
                idx = tl.where(idx < 0, idx + MAPPING_SIZE, idx)
                live = mask & (idx >= 0) & (idx < MAPPING_SIZE)
                state = tl.load(mapping + idx, live, other=0)
                tl.store(slots + col, state, mask)
    if field == len(sources):
        if counter is not None:
            tl.store(counter, valid)
        if DP:
            tl.store(totals[0] + col, tokens, col < DP)
            tl.store(totals[1] + col, batch, col < DP)


@triton.jit(do_not_specialize=["batch", "bucket"])
def block_inputs(
    bonus,
    first,
    hidden,
    lengths,
    route,
    requests,
    mapping,
    out_prefix,
    out_hidden,
    out_lengths,
    out_route,
    out_states,
    out_requests,
    batch,
    bucket,
    H: tl.constexpr,
    K: tl.constexpr,
    SLOTS: tl.constexpr,
    TILE: tl.constexpr,
):
    pid = tl.program_id(0)
    if pid < bucket * tl.cdiv(H, TILE):
        h_row = pid // tl.cdiv(H, TILE)
        h_col = (pid % tl.cdiv(H, TILE)) * TILE + tl.arange(0, TILE)
        h_off = h_row * H + h_col
        h_val = tl.load(hidden + h_off, (h_row < batch) & (h_col < H), other=0)
        tl.store(out_hidden + h_off, h_val, h_col < H)
    elif pid < bucket * (tl.cdiv(H, TILE) + tl.cdiv(K, TILE)):
        k_pid = pid - bucket * tl.cdiv(H, TILE)
        k_row = k_pid // tl.cdiv(K, TILE)
        k_col = (k_pid % tl.cdiv(K, TILE)) * TILE + tl.arange(0, TILE)
        k_off = k_row * K + k_col
        k_val = tl.load(route + k_off, (k_row < batch) & (k_col < K), other=0)
        tl.store(out_route + k_off, k_val, k_col < K)
    else:
        row = tl.arange(0, TILE)
        valid = row < batch
        root = tl.load(bonus + row, valid, other=0)
        token = tl.load(first + row, valid, other=0)
        length = tl.load(lengths + row, valid, other=0)
        req = tl.load(requests + row, valid, other=0).to(tl.int64)
        if mapping is not None:
            idx = tl.where(req < 0, req + SLOTS, req)
            slot = tl.load(mapping + idx, valid & (idx >= 0) & (idx < SLOTS), other=0)
        else:
            slot = req
        write = row < bucket
        tl.store(out_prefix + 2 * row, root, write)
        tl.store(out_prefix + 2 * row + 1, token, write)
        tl.store(out_lengths + row, length, write)
        tl.store(out_requests + row, req, write)
        tl.store(out_states + row, slot, write)


@triton.jit
def masked_tokens(
    tokens,
    lengths,
    out,
    N: tl.constexpr,
    SLOTS: tl.constexpr,
    STRIDE: tl.constexpr,
    TILE: tl.constexpr,
):
    i = tl.program_id(0) * TILE + tl.arange(0, TILE)
    row = i // SLOTS
    keep = tl.load(lengths + row, i < N, other=0) != 0
    ids = tl.load(tokens + row * STRIDE + i % SLOTS, keep & (i < N), other=0)
    tl.store(out + i, ids, i < N)


def _overlaps_token_inputs(tokens, lengths, out):
    # Row slices may have padding. Include the last row even when its
    # address lies beyond the logical byte count of the input.
    start = out.data_ptr()
    end = start + out.nbytes
    ids = tokens.data_ptr()
    span = (tokens.size(0) - 1) * tokens.stride(0) + tokens.size(1)
    lens = lengths.data_ptr()
    return (ids < end and start < ids + span * tokens.element_size()) or (
        lens < end and start < lens + lengths.nbytes
    )


def write_tokens(tokens, lengths, out):
    if (
        tokens.ndim != 2
        or tokens.shape != out.shape
        or tokens.stride(1) != 1
        or tokens.dtype != out.dtype
        or not out.is_contiguous()
        or lengths.shape != (tokens.size(0),)
        or not lengths.is_contiguous()
        or not tokens.is_cuda
        or tokens.device != out.device
        or lengths.device != out.device
        or not tokens.numel()
        or tokens.is_neg()
        or lengths.is_neg()
        or out.is_neg()
        or _overlaps_token_inputs(tokens, lengths, out)
    ):
        out.copy_(tokens.masked_fill(lengths[:, None] == 0, 0))
        return
    masked_tokens[(triton.cdiv(out.numel(), 256),)](
        tokens,
        lengths,
        out,
        out.numel(),
        out.size(1),
        tokens.stride(0),
        256,
        num_warps=1,
    )


# The graph can return a different view offset on each replay. Make the
# launcher independent of pointer alignment, including sliced Top-1 outputs.
@triton.jit(
    do_not_specialize_on_alignment=[
        "capture",
        "select",
        "first",
        "route",
        "tokens",
        "probs",
    ]
)
def _next_seed(
    capture,
    select,
    first,
    route,
    tokens,
    probs,
    ROWS: tl.constexpr,
    WIDTH: tl.constexpr,
    TILE: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.program_id(1) * TILE + tl.arange(0, TILE)
    index = tl.load(select + row).to(tl.int64)
    index = tl.where(index < 0, index + ROWS, index)
    live = (index >= 0) & (index < ROWS)
    value = tl.load(capture + index * WIDTH + col, live & (col < WIDTH), other=-1)
    tl.store(route + row * WIDTH + col, value, col < WIDTH)
    if tl.program_id(1) == 0:
        tl.store(tokens + row, tl.load(first + row))
        tl.store(probs + row, 1.0)


# Cache only Triton's compiled entry point. Its public runner resolves the
# current stream (also during graph capture) and preserves profiling hooks.
_seed_launches = {}


def next_seed(capture, select, first):
    """Detach the accepted routes and direct Top-1 from the replay buffers."""
    batch = select.numel()
    device = capture.device
    if not (
        batch > 0
        and capture.is_cuda
        and capture.ndim == 2
        and capture.size(1) > 0
        and capture.dtype == torch.int32
        and first.shape == (batch, 1)
        and first.dtype in (torch.int32, torch.int64)
        and select.ndim == 1
        and select.dtype in (torch.int32, torch.int64)
        and first.device == select.device == device
        and capture.is_contiguous()
        and select.is_contiguous()
        and first.is_contiguous()
        and not (capture.is_neg() or select.is_neg() or first.is_neg())
    ):
        return (
            capture[select],
            first.clone(),
            torch.ones_like(first, dtype=torch.float32),
        )
    rows, width = capture.shape
    route = capture.new_empty((batch, width))
    ids = torch.empty_like(first)
    p = torch.empty_like(first, dtype=torch.float32)
    # Capture/route are int32 and p is float32. The remaining dtypes, grid
    # and constexprs fully determine this kernel's specialization.
    key = (device, batch, rows, width, first.dtype, select.dtype)
    launch = _seed_launches.get(key)
    if launch is None or getattr(_next_seed, "pre_run_hooks", None):
        grid = (batch, triton.cdiv(width, 1024), 1)
        compiled = _next_seed[grid](
            capture, select, first, route, ids, p, rows, width, 1024, num_warps=4
        )
        if hasattr(compiled, "__getitem__") and len(_seed_launches) < 128:
            _seed_launches[key] = compiled[grid]
    else:
        launch(capture, select, first, route, ids, p, rows, width, 1024)
    return route, ids, p


@triton.jit
def _draft_previous_kernel(
    H,
    Index,
    Length,
    Out,
    rows,
    cols: tl.constexpr,
    TILE: tl.constexpr,
    Stage=None,
    batch=0,
):
    row = tl.program_id(0)
    off = tl.program_id(1) * TILE + tl.arange(0, TILE)
    if Stage is not None:
        # Copy all target rows directly to the private graph input. The
        # accepted-state gather below reads the same immutable source.
        if row >= batch:
            loc = (row - batch).to(tl.int64) * cols + off
            tl.store(Stage + loc, tl.load(H + loc, off < cols, other=0), off < cols)
            return
    idx = tl.load(Index + row).to(tl.int64)
    idx = tl.where(idx < 0, idx + rows, idx)
    live = (tl.load(Length + row) > 0) & (idx >= 0) & (idx < rows)
    values = tl.load(H + idx * cols + off, mask=live & (off < cols), other=0)
    tl.store(Out + row * cols + off, values, mask=off < cols)


def draft_previous(hidden, index, lengths, *, stage=None):
    """Gather accepted states and optionally stage the full target for subsequent use.

    With a staging destination, return None before any write if it cannot be
    filled by the gather. The caller then takes its normal private snapshot.
    """
    if (
        hidden.is_cuda
        and hidden.ndim == 2
        and hidden.dtype == torch.bfloat16
        and index.ndim == lengths.ndim == 1
        and index.numel() == lengths.numel() > 0
        and hidden.numel() > 0
        and index.dtype in (torch.int32, torch.int64)
        and lengths.dtype in (torch.int32, torch.int64)
        and all(
            x.is_contiguous() and x.device == hidden.device and not x.is_neg()
            for x in (hidden, index, lengths)
        )
    ):
        rows, cols = hidden.shape
        batch = index.numel()
        if stage is not None:
            if not (
                stage.shape == hidden.shape
                and stage.device == hidden.device
                and stage.dtype == hidden.dtype
                and stage.is_contiguous()
                and not stage.is_neg()
            ):
                return None
            start = stage.data_ptr()
            end = start + stage.nbytes
            if any(
                t.data_ptr() < end and start < t.data_ptr() + t.nbytes
                for t in (hidden, index, lengths)
            ):
                return None
        output = hidden.new_empty((batch, cols))
        grid = (batch + (rows if stage is not None else 0), triton.cdiv(cols, 1024))
        _draft_previous_kernel[grid](
            hidden, index, lengths, output, rows, cols, 1024, stage, batch, num_warps=4
        )
        return output
    if stage is not None:
        return None
    return hidden[index].masked_fill_(lengths[:, None] <= 0, 0)
