# SPDX-License-Identifier: Apache-2.0
"""TP4 ReduceScatter from the registered O projection buffer, followed by iHC."""

import ctypes as ct
import math
from functools import cache, partial

import torch

from ._aiter import ipc_library
from ._jit import INT, PTR, bind, gfx938, launch, tensor

_NARROW, _WIDE, _MEDIUM = range(3)  # launch ABI in ipc_post.hip
_REQUIRED_CUS = (0, 72, 64)


@cache
def _module():
    return bind(
        ipc_library("ipc_post.hip"), "lightop_ihc_ipc_post_rows", [PTR] * 8 + [INT, INT]
    )


@cache
def _max_blocks():
    # Compiled against the same AITER headers as the actual launch.
    return ipc_library("ipc_post.hip").lightop_ihc_ipc_post_max_blocks()


def _grid_support(device, enabled=True):
    # Each grid uses the same logical signal slots, even with fewer CTAs.
    slots = _max_blocks()
    cus = 0
    if enabled and slots >= 63:
        cus = torch.cuda.get_device_properties(device).multi_processor_count
    # Keep the legacy (slots, wide) prefix for mixed-version groups.
    return slots, cus >= _REQUIRED_CUS[_WIDE], cus >= _REQUIRED_CUS[_MEDIUM]


def _select_grid(peers):
    if None in peers or len({p[0] for p in peers}) != 1:
        raise RuntimeError(
            "Incompatible TP4 IPC communicators or AITER signal capacities"
        )
    if all(p[_WIDE] for p in peers):
        return ipc_post.wide_grid
    if all(len(p) > _MEDIUM and p[_MEDIUM] for p in peers):
        return ipc_post.medium_grid
    return ipc_post


def negotiate(comm, *, wide=True):
    """Select a TP4 binding on the AITER CPU group once, before graph capture."""
    import torch.distributed as dist

    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("Negotiate IPC post before graph capture")
    if dist.get_world_size(comm.group) != 4:
        raise ValueError("IPC post requires the communicator's TP4 group")
    peers = [None] * 4
    usable = not comm.disabled and comm.transport == "ipc" and bool(comm._ptr)
    local = _grid_support(comm.device, wide) if usable else None
    dist.all_gather_object(peers, local, group=comm.group)
    return _select_grid(peers)


def ipc_post(comm_ptr, hidden, residual, post, weight, *, wide=False):
    """Collectively consume a registered [TP * M,7168] BF16 buffer on all four ranks.

    comm_ptr must be a live AITER IPC communicator. All ranks must use the
    same stream order and matching metadata, including the pool registration.
    """
    mode = _WIDE if wide else _NARROW
    return _ipc_post(comm_ptr, hidden, residual, post, weight, mode=mode)


def _validate(comm_ptr, hidden, residual, post, weight):
    if not comm_ptr or not gfx938(hidden):
        raise ValueError("Expected a live AITER IPC communicator and gfx938 tensor")
    if hidden.ndim != 2 or hidden.size(0) % 4 or not 0 < hidden.numel() < 2**31:
        raise ValueError("Expected equal, nonempty TP4 shards")
    rows = hidden.size(0) // 4
    d = hidden.device
    if not (
        tensor(hidden, d, torch.bfloat16, (4 * rows, 7168), 16)
        and tensor(residual, d, torch.bfloat16, (rows, 28672), 8)
        and tensor(post, d, torch.float32, (rows, 4))
        and isinstance(weight, torch.Tensor)
        and weight.ndim == 2
        and weight.size(0) >= 8
        and tensor(weight, d, torch.float32, (weight.size(0), 28672), 16)
    ):
        raise ValueError("Invalid TP4 iHC projection or residual layout")
    return rows, d


def _ipc_post(comm_ptr, hidden, residual, post, weight, *, mode):
    rows, d = _validate(comm_ptr, hidden, residual, post, weight)
    with torch.cuda.device(d):
        updated = torch.empty_like(residual)
        partial = post.new_empty((rows, 28, 8))
        squares = post.new_empty((rows, 28))
        args = hidden, residual, post, weight, updated, partial, squares
        # Also guard explicit entry points on smaller devices.
        if mode != _NARROW and not _grid_support(d)[mode]:
            mode = _NARROW
        launch(_module(), comm_ptr, *(t.data_ptr() for t in args), rows, mode)
    return updated, partial, squares


def _finish_grid(rows, mode, balance):
    # Seven column tiles share a row lane. Growing from eight lanes to
    # nine is useful only if it shortens the longest lane. Keep overflow
    # on the separately qualified tail path.
    if balance and mode == _MEDIUM and rows <= 56:
        if (rows + 8) // 9 < (rows + 7) // 8:
            return _WIDE
    return mode


def _prepare_finish(device, *, mode, enable_tail=None):
    """Prepare once per communicator and retain through its last graph replay.

    enable_tail allows extra local readout blocks up to 64 rows. Defaults
    to the qualified 64-CU grid. Other grids retain their previous limit.
    Requires the same exclusive, ordered stream as ipc_post. The counters
    are reset by the kernel. Do not share this binding between communicators.
    """
    with torch.cuda.device(device):
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Prepare the IPC finish before graph capture")
        if not _grid_support(device)[mode]:
            return None
        lib = ipc_library("ipc_post.hip", finish=True)
        max_rows = 63 if mode == _WIDE else 56
        # Wide-grid tails need a separate hardware qualification.
        if enable_tail is None:
            enable_tail = (
                mode == _MEDIUM
                and torch.cuda.get_device_properties(device).multi_processor_count == 64
            )
        if enable_tail:
            max_rows = lib.lightop_ihc_ipc_finish_capacity(mode)
        balance = (
            mode == _MEDIUM
            and max_rows == 64
            and torch.cuda.get_device_properties(device).multi_processor_count == 64
            and lib.lightop_ihc_ipc_full_row_residency() > 0
        )
        kernel = bind(
            lib,
            "lightop_ihc_ipc_post_finish",
            [PTR] * 16 + [INT, INT] + [ct.c_float] * 4,
        )
        # At most nine lanes, each with a ticket and an optional ready flag.
        counts = torch.zeros(18, device=device, dtype=torch.int32)
        # Initialization can run on a different stream from graph capture.
        torch.cuda.current_stream().synchronize()
    finish = partial(
        _post_finish,
        mode=mode,
        counts=counts,
        kernel=kernel,
        max_rows=max_rows,
        balance=balance,
    )
    finish.max_rows = max_rows
    return finish


def _post_finish(
    comm,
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
    mode,
    counts,
    kernel,
    max_rows,
    balance,
):
    """Consume a direct O projection, then emit the local BF16 and INT8 FFN inputs."""
    rows, d = _validate(comm._ptr, hidden, residual, post, weight)
    if not (
        rows <= max_rows
        and d == counts.device == comm.device
        and comm.world_size == 4
        and comm.transport == "ipc"
        and not comm.disabled
        and hidden.data_ptr() == comm._pool["input"].data_ptr
        and hidden.nbytes <= comm._pool["input"].max_size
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
        raise ValueError("Invalid TP4 IPC finish inputs")
    with torch.cuda.device(d):
        updated = torch.empty_like(residual)
        partials = post.new_empty((rows, 28, 8))
        squares = post.new_empty((rows, 28))
        output = hidden.new_empty((rows, 7168))
        gate = torch.empty_like(post)
        quant = hidden.new_empty((rows, 7168), dtype=torch.int8)
        factors = post.new_empty((rows, 1))
        args = (
            hidden,
            residual,
            post,
            weight,
            updated,
            partials,
            squares,
            scale,
            base,
            rms,
            output,
            quant,
            factors,
            gate,
            counts,
        )
        launch(
            kernel,
            comm._ptr,
            *(t.data_ptr() for t in args),
            rows,
            _finish_grid(rows, mode, balance),
            rms_eps,
            hc_eps,
            magnitude,
            norm_eps,
        )
    return updated, output, gate, quant, factors


def prepare():
    _module()
    _max_blocks()
    return ipc_post


def _grid_binding(mode):
    fn = partial(_ipc_post, mode=mode)
    fn.prepare_finish = partial(_prepare_finish, mode=mode)
    fn.supports_variable_rows = True
    fn.required_cus = _REQUIRED_CUS[mode]
    return fn


ipc_post.supports_variable_rows = True
ipc_post.negotiate = negotiate
ipc_post.wide_grid = _grid_binding(_WIDE)
ipc_post.medium_grid = _grid_binding(_MEDIUM)
