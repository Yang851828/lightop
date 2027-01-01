# SPDX-License-Identifier: Apache-2.0
"""Fused BF16 normalization for grouped convolution and block decoding."""

import ctypes as ct
import logging
from functools import cache

import torch

from ._jit import INT, PTR, SRC, bind, library

logger = logging.getLogger(__name__)


@cache
def prepare():
    lib = library(SRC / "draft_norm.hip", (SRC / "draft_reduce.cuh",))
    for name, ptrs, ints, floats in (
        ("launch_draft_head_norm", 3, 2, 2),
        ("launch_draft_norm_append", 8, 5, 2),
        ("launch_draft_initial_state", 9, 4, 2),
        ("launch_draft_post_add_rms", 6, 4, 1),
        ("launch_draft_rms_pair", 5, 2, 1),
    ):
        bind(lib, name, [PTR] * ptrs + [INT] * ints + [ct.c_float] * floats)
    return lib


def prepare_draft_norm(device):
    """Warm up outside capture. Unsupported devices use the caller's fallback."""
    if not torch.version.hip or device.type != "cuda" or not torch.cuda.is_available():
        return None
    with torch.cuda.device(device):
        props = torch.cuda.get_device_properties(device)
        if getattr(props, "gcnArchName", "").split(":")[0] != "gfx938":
            return None
        if (
            torch.cuda.is_current_stream_capturing()
            and not prepare.cache_info().currsize
        ):
            return None
        return _load(device)


@cache
def _load(device):
    try:
        return prepare()
    except (ImportError, OSError, RuntimeError, AttributeError) as exc:
        logger.warning("Draft normalization unavailable on %s (%s)", device, exc)
        return None


def _run(op, device, *args):
    with torch.cuda.device(device):
        status = op(
            *(x.data_ptr() if isinstance(x, torch.Tensor) else x for x in args),
            torch.cuda.current_stream().cuda_stream,
        )
    if status:
        raise RuntimeError(f"{op.__name__} failed with HIP status {status}")


def _valid(x, device, dtype=torch.bfloat16):
    return (
        x.is_cuda
        and x.device == device
        and x.dtype == dtype
        and not x.is_neg()
        and x.is_contiguous()
        and x.data_ptr() % 16 == 0
    )


def _overlaps(out, *inputs):
    lo = out.data_ptr()
    hi = lo + out.nbytes
    return any(t.data_ptr() < hi and t.data_ptr() + t.nbytes > lo for t in inputs)


def try_draft_rms_pair(embedding, hidden, ew, hw, eps):
    """Normalize independently and emit the K32 panel layout for a paired projection."""
    if embedding.ndim != 2:
        return None
    m, h = embedding.shape
    device = embedding.device
    if not (
        0 < m <= 128
        and m % 16 == 0
        and 4096 < h <= 8192
        and h % 32 == 0
        and hidden.shape == embedding.shape
        and ew.shape == hw.shape == (h,)
        and all(_valid(x, device) for x in (embedding, hidden, ew, hw))
        and 0 < eps <= torch.finfo(torch.float32).max
    ):
        return None
    lib = prepare_draft_norm(device)
    if lib is None:
        return None
    ordered = embedding.new_empty((m, h * 2))
    _run(
        lib.launch_draft_rms_pair, device, embedding, hidden, ew, hw, ordered, m, h, eps
    )
    return ordered


def try_head_norm_(q, kv, weight, qeps, keps):
    """Normalize the two fresh projection outputs in place. Q has unit weight."""
    if (
        q.ndim != 2
        or kv.ndim != 2
        or kv.size(1) != 512
        or weight.shape != (512,)
        or not 0 < len(q) == len(kv) <= 128
        or not 0 < q.size(1) <= 131072
        or q.size(1) % 512
        or not all(_valid(t, q.device) for t in (q, kv, weight))
        or _overlaps(q, kv, weight)
        or _overlaps(kv, weight)
    ):
        return False
    lib = prepare_draft_norm(q.device)
    if lib is None:
        return False
    _run(
        lib.launch_draft_head_norm,
        q.device,
        q,
        kv,
        weight,
        q.numel() // 512,
        len(kv),
        qeps,
        keps,
    )
    return True


def try_norm_append(q, kv, bank, counts, scale, split, weight, qeps, keps):
    """Normalize and append to a BF16 or unit-scale E4M3FN bank.

    Only BF16 banks use the device scale and optional split copies.
    """
    if q.ndim != 4 or bank.ndim != 3:
        return None
    fp8 = bank.dtype == torch.float8_e4m3fn
    b, slots, heads, d = q.shape
    rows = b * slots
    if not (
        0 < rows <= 128
        and 0 < heads <= 128
        and d == 512
        and kv.shape == (b, slots, d)
        and weight.shape == (d,)
        and bank.shape == (b, bank.size(1), d)
        and slots <= bank.size(1) < (1 << 25) // b
        and all(_valid(t, q.device) for t in (q, kv, weight))
        and (not fp8 or not split)
        and _valid(bank, q.device, torch.float8_e4m3fn if fp8 else torch.bfloat16)
        and counts.shape == (b,)
        and _valid(counts, q.device, torch.int32)
        and scale.numel() == 1
        and _valid(scale, q.device, torch.float32)
        and not _overlaps(bank, q, kv, weight, counts, scale)
    ):
        return None
    lib = prepare_draft_norm(q.device)
    if lib is None:
        return None
    rounded = torch.empty_like(q)
    copies = q.new_empty((rows * 8, heads, d)) if split else None
    _run(
        lib.launch_draft_norm_append,
        q.device,
        q,
        kv,
        weight,
        rounded,
        bank,
        copies,
        counts,
        scale,
        rows * heads,
        rows,
        slots,
        bank.size(1),
        int(fp8),
        qeps,
        keps,
    )
    return rounded, copies


def try_initial_state(
    combined, visible, mask, slots, lengths, gain, gamma, delta_eps, eps
):
    """Add slot offsets and normalized deltas, then return RMS output and residual."""
    if combined.ndim != 3:
        return None
    b, s, h = combined.shape
    if not (
        0 < b <= 16
        and (s + 1) * b <= 128
        and 4096 < h <= 8192
        and h % 8 == 0
        and s > 0
        and visible.shape == (b, 2, h)
        and mask.shape == gamma.shape == (h,)
        and slots.shape == (s + 1, h)
        and gain.shape == (s,)
        and lengths.shape == (b,)
        and all(
            _valid(t, combined.device) for t in (combined, visible, mask, slots, gamma)
        )
        and _valid(gain, combined.device, torch.float32)
        and lengths.device == combined.device
        and lengths.is_contiguous()
        and not lengths.is_neg()
        and lengths.dtype in (torch.int32, torch.int64)
    ):
        return None
    lib = prepare_draft_norm(combined.device)
    if lib is None:
        return None
    skip = combined.new_empty((b * (s + 1), h))
    out = torch.empty_like(skip)
    _run(
        lib.launch_draft_initial_state,
        combined.device,
        combined,
        visible,
        mask,
        slots,
        lengths,
        gain,
        gamma,
        skip,
        out,
        b,
        s,
        h,
        int(lengths.dtype == torch.int64),
        delta_eps,
        eps,
    )
    return out, skip


def try_post_add_rms(x, coeff, base, skip, weight, eps):
    """Consume the post-tap view, preserving x and updating only skip in place."""
    if x.ndim != 2 or coeff.ndim != 4:
        return None
    rows, h = x.shape
    batch, slots, taps, groups = coeff.shape
    if not (
        x.is_cuda
        and 0 < rows == batch * slots <= 128
        # LightOp changes its reduction order at both width boundaries.
        and 4096 < h < 8192
        and groups > 0
        and h % (groups * 8) == 0
        and taps == 2
        and coeff.stride() == (slots * 4 * groups, 4 * groups, groups, 1)
        and base.shape == (2, h)
        and skip.shape == x.shape
        and weight.shape == (h,)
        and all(
            t.device == x.device and t.dtype == torch.bfloat16 and not t.is_neg()
            for t in (x, coeff, base, skip, weight)
        )
        and all(
            t.is_contiguous() and t.data_ptr() % 16 == 0
            for t in (x, base, skip, weight)
        )
    ):
        return None
    start = skip.data_ptr()
    end = start + skip.nbytes
    for t in (x, coeff, base, weight):
        # Include the skipped pre taps between consecutive post-tap rows.
        size = (rows * 4 - 2) * groups * t.element_size() if t is coeff else t.nbytes
        if start < t.data_ptr() + size and t.data_ptr() < end:
            return None

    lib = prepare_draft_norm(x.device)
    if lib is None:
        return None
    out = torch.empty_like(x)
    _run(
        lib.launch_draft_post_add_rms,
        x.device,
        x,
        coeff,
        base,
        skip,
        weight,
        out,
        rows,
        slots,
        h,
        h // groups,
        eps,
    )
    return out, skip
