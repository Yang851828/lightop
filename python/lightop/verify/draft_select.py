# SPDX-License-Identifier: Apache-2.0
"""Greedy tile and rank selection on packed score and token pairs."""

import ctypes as ct
from functools import cache

import torch
import triton
import triton.language as tl

from ._aiter import ipc_library
from ._jit import INT, PTR, bind


@cache
def prepare(*, local_test=False):
    flags = ("-DLIGHTOP_DRAFT_LOCAL_TEST",) if local_test else ()
    lib = ipc_library("draft_select.hip", flags=flags)
    fn = bind(lib, "draft_select", [PTR] * 7 + [INT] * 7 + [ct.c_int64])
    return fn, lib.draft_select_slots()


def gather_select(
    fn,
    ptr,
    pairs,
    ranks,
    embedding,
    projected,
    code,
    draft,
    step,
    *,
    blocks=0,
    lengths=None,
):
    """Read registered pairs or a local [ranks, rows, 2] test tensor."""
    rows, steps, width = projected.shape
    device = projected.device
    if not (
        projected.is_cuda
        and projected.dtype == embedding.dtype == code.dtype == torch.bfloat16
        and embedding.ndim == 2
        and embedding.size(1) == width
        and projected.stride(2) == 1
        and projected.stride(0) == steps * projected.stride(1)
        and code.shape == (rows, width)
        and draft.dtype == torch.int64
        and draft.shape == (rows, steps + 1)
        and pairs.dtype in (torch.int32, torch.float32)
        and (pairs.shape == (rows, 2) or (not ptr and pairs.shape == (ranks, rows, 2)))
        and (
            ptr
            or pairs.untyped_storage().nbytes()
            >= (pairs.storage_offset() + ranks * rows * 2) * pairs.element_size()
        )
        and pairs.data_ptr() % 8 == 0
        and all(
            t.device == device and t.is_contiguous() and not t.is_neg()
            for t in (code, draft, pairs, embedding)
        )
        and not projected.is_neg()
        and (
            lengths is None
            or (
                lengths.dtype == torch.int32
                and lengths.shape == (rows,)
                and lengths.device == device
                and lengths.is_contiguous()
                and not lengths.is_neg()
            )
        )
    ):
        raise ValueError("Invalid tensors for packed draft selection")
    status = fn(
        ptr,
        pairs.data_ptr(),
        embedding.data_ptr(),
        projected.data_ptr(),
        code.data_ptr(),
        draft.data_ptr(),
        lengths.data_ptr() if lengths is not None else None,
        ranks,
        rows,
        steps,
        step,
        width,
        embedding.size(0),
        blocks or rows,
        projected.stride(1),
        torch.cuda.current_stream(projected.device).cuda_stream,
    )
    if status:
        raise RuntimeError(f"Draft gather-select failed with HIP status {status}")


@triton.jit
def select_final(
    pairs,
    values,
    indices,
    lengths,
    output,
    rows,
    start,
    STEPS: tl.constexpr,
    RANKS: tl.constexpr,
    TILES: tl.constexpr,
    TILE_BLOCK: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Finish a row from local tile winners or rank-major (score, id bits) pairs."""
    row = tl.program_id(0)
    dest = output + row * (STEPS + 1)
    if tl.load(lengths + row) == 0:
        col = tl.arange(0, BLOCK)
        tl.store(dest + col, 0, col <= STEPS)
    else:
        if RANKS == 1:
            offsets = tl.arange(0, TILE_BLOCK)
            scores = tl.load(
                values + row * TILES + offsets, offsets < TILES, -float("inf")
            )
            winner = tl.argmax(scores, 0, tie_break_left=True)
            token = tl.load(indices + row * TILES + winner) + start
        else:
            ranks = tl.arange(0, RANKS)
            scores = tl.load(pairs + 2 * (ranks * rows + row))
            winner = tl.argmax(scores, 0, tie_break_left=True)
            bits = tl.load(pairs + 2 * (winner * rows + row) + 1)
            token = bits.to(tl.int32, bitcast=True)
        tl.store(dest + STEPS, token.to(tl.int64))
