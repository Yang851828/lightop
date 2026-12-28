# SPDX-License-Identifier: Apache-2.0
"""Local attention to FFN readout. No AITER communicator or registered input."""

import ctypes as ct
import math
from functools import cache, partial

import torch

from ._jit import INT, PTR, SRC, bind, gfx938, launch, library, tensor


@cache
def _kernel():
    lib = library(
        SRC / "ihc_local.hip",
        (SRC / "ihc_math.cuh", SRC / "ipc_post_finish.cuh"),
        ("-std=c++20",),
    )
    return bind(
        lib, "lightop_ihc_local_post_finish", [PTR] * 15 + [INT, INT] + [ct.c_float] * 4
    )


def _groups(rows, cus):
    """Use the smallest block that keeps all 28 splits in one grid wave."""
    if not 0 < rows <= min(cus // 7, 10) or cus < 64:
        return None
    return 1 + 27 // (cus // rows)


def _local_post_finish(
    hidden,
    residual,
    post,
    weight,
    scale,
    base,
    rms,
    rms_eps,
    hc_eps,
    magnitude,
    norm_eps,
    *,
    attn_tp_size,
    counts,
    cus,
):
    """Consume complete local O rows. A TP partial must never enter this path."""
    if type(attn_tp_size) is not int or attn_tp_size != 1 or not gfx938(hidden):
        return None
    d = hidden.device
    if hidden.ndim != 2 or counts.device != d:
        return None
    rows = hidden.size(0)
    groups = _groups(rows, cus)
    if not (
        groups is not None
        and tensor(hidden, d, torch.bfloat16, (rows, 7168), 8)
        and tensor(residual, d, torch.bfloat16, (rows, 28672), 8)
        and tensor(post, d, torch.float32, (rows, 4))
        and isinstance(weight, torch.Tensor)
        and weight.ndim == 2
        and weight.size(0) >= 8
        and tensor(weight, d, torch.float32, (weight.size(0), 28672), 16)
        and isinstance(scale, torch.Tensor)
        and scale.numel() >= 2
        and tensor(scale, d, torch.float32, (scale.numel(),))
        and isinstance(base, torch.Tensor)
        and base.numel() >= 8
        and tensor(base, d, torch.float32, (base.numel(),))
        and tensor(rms, d, torch.bfloat16, (7168,), 16)
        and all(
            type(x) in (float, int)
            and math.isfinite(x)
            and 0 <= x <= torch.finfo(torch.float32).max
            for x in (rms_eps, hc_eps, magnitude, norm_eps)
        )
        and rms_eps > 0
        and norm_eps > 0
    ):
        return None
    with torch.cuda.device(d):
        updated = torch.empty_like(residual)
        output = torch.empty_like(hidden)
        quant = hidden.new_empty((rows, 7168), dtype=torch.int8)
        factors = post.new_empty((rows, 1))
        gate = torch.empty_like(post)
        partial = post.new_empty((rows, 28, 8))
        squares = post.new_empty((rows, 28))
        args = (
            hidden,
            residual,
            post,
            weight,
            updated,
            scale,
            base,
            rms,
            output,
            quant,
            factors,
            gate,
            partial,
            squares,
            counts,
        )
        launch(
            _kernel(),
            *(t.data_ptr() for t in args),
            rows,
            groups,
            rms_eps,
            hc_eps,
            magnitude,
            norm_eps,
        )
    return updated, output, gate, quant, factors


def bind_local(device):
    """Own one counter set per ordered layer. Keep it alive across graph replays.

    Concurrent forward streams must use distinct bindings. Finish each binding
    before the next call on that layer, just like the layer's saved post gate.
    """
    with torch.cuda.device(device):
        if torch.cuda.is_current_stream_capturing():
            return None
        cus = torch.cuda.get_device_properties(device).multi_processor_count
        if cus < 64:
            return None
        counts = torch.zeros(10, device=device, dtype=torch.int32)
        torch.cuda.current_stream().synchronize()
    fn = partial(_local_post_finish, counts=counts, cus=cus)
    fn.max_rows = min(cus // 7, 10)
    return fn


def prepare():
    _kernel()
    return bind_local
