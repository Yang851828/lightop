# SPDX-License-Identifier: Apache-2.0
"""IPC and row selection kernels for four-way attention groups."""

import ctypes as ct
from functools import cache

import torch

from ._aiter import ipc_library
from ._jit import INT, PTR, SRC, bind


class Ring(ct.Structure):
    _fields_ = [("input", PTR), ("state", PTR), ("width", INT), ("stride", INT)]


class ChainUpdate(ct.Structure):
    _fields_ = [
        ("attn", Ring),
        ("index", Ring),
        ("slots", PTR),
        ("prefix", PTR),
        ("accepted", PTR),
        ("counts", PTR),
        ("slot_bytes", INT),
        ("capacity", INT),
        ("window", INT),
        ("steps", INT),
    ]


@cache
def prepare(*, local_test=False):
    lib = ipc_library(
        "draft_extend.hip",
        headers=(SRC / "draft_gather.cuh", SRC / "draft_reduce.cuh"),
        flags=("-DLIGHTOP_DRAFT_LOCAL_TEST",) if local_test else (),
    )
    picks = [PTR] * 10 + [INT] * 11
    bind(lib, "draft_pick_gather", picks)
    bind(lib, "draft_pick_commit", picks + [ct.POINTER(ChainUpdate)])
    bind(lib, "draft_scatter_add_rms", [PTR] * 6 + [INT] * 3 + [ct.c_float])
    bind(lib, "draft_last_norm", [PTR] * 4 + [INT] * 3 + [ct.c_float] * 3)
    bind(lib, "draft_add_gather", [PTR] * 5 + [INT] * 2)
    bind(lib, "draft_vote", [PTR] * 4 + [INT] * 2)
    if local_test:
        bind(lib, "test_map", [PTR] * 8 + [INT] * 6)
        bind(lib, "test_scatter", [PTR] * 5 + [INT, INT, ct.c_float])
        bind(lib, "test_gather", [PTR] * 4 + [INT])
        bind(lib, "test_publish", [PTR] * 3 + [INT, INT])
        bind(lib, "test_vote", [PTR] * 3 + [INT, INT])
    return lib


def last_norm(lib, x, index, weight, eps, *, softcap):
    """Gather selected rows, soft-clamp to BF16 and apply weighted RMSNorm."""
    if (
        x.ndim != 2
        or index.ndim != 1
        or not 0 < index.numel() < x.size(0) <= 64
        or not 4096 < x.size(1) < 8192
        or x.size(1) % 8
        or not 0 < softcap <= torch.finfo(torch.float32).max
        or x.dtype != torch.bfloat16
        or index.dtype != torch.int64
        or weight.dtype != torch.bfloat16
        or weight.shape != (x.size(1),)
        or x.data_ptr() % 16
        or weight.data_ptr() % 16
        or not eps > 0.0
        or not x.is_cuda
        or not all(
            t.device == x.device and t.is_contiguous() and not t.is_neg()
            for t in (x, index, weight)
        )
    ):
        return None
    out = x.new_empty((index.numel(), x.size(1)))
    status = lib.draft_last_norm(
        x.data_ptr(),
        index.data_ptr(),
        weight.data_ptr(),
        out.data_ptr(),
        *x.shape,
        index.numel(),
        eps,
        softcap,
        1.0 / softcap,
        torch.cuda.current_stream(x.device).cuda_stream,
    )
    if status:
        raise RuntimeError(f"draft LAST normalization failed with HIP status {status}")
    return out
