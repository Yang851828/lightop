# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Fused channel-last varlen BF16 causal_conv1d (width=4) and KDA CP/state
HIP helpers for gfx938.

Operates directly on channel-last ``[T, C]`` BF16 input (in either token order
or CP rank-major layout), BF16 or FP32 conv weights/bias, and the native
``[num_slots, 3, C]`` BF16 conv state pool (including slot-strided views),
with optional direct 3-way split outputs ``(out_q, out_k, out_v)`` so FlashKDA
receives contiguous tensors in a single pass without extra transposes or copies.

Companion helpers in the same HIP library:
- ``cp_reorder_kda_gates_bf16``: 1-launch fused rank-major -> sequence-order
  reorder for small KDA gates ``(fa, ga, beta)``.
- ``copy_conv_track_states_bf16``: 128-bit contiguous copy from ``[T, C]``
  (token-order or rank-major) into ``conv_pool[dst_slots, :, :]``.
- ``copy_ssm_slots_inplace``: 128-bit single-pass in-place copy between
  disjoint ``ssm_states`` slots with zero temporary allocation.
"""

import ctypes as ct
import functools
import hashlib
from pathlib import Path
from typing import Optional, Sequence, Tuple, Union

import torch

CAUSAL_CONV1D_WIDTH = 4
CAUSAL_CONV1D_ACTIVATIONS = (None, "none", "silu", "swish")
_MAX_INT32 = 2**31 - 1
_MAX_GRID_YZ = 65535
_CONV_T_TILE = 32

_LAUNCH_REORDER_GATES_FN = None
_LAUNCH_COPY_CONV_TRACK_FN = None
_LAUNCH_COPY_SSM_SLOTS_FN = None


@functools.cache
def _is_gfx938_device(device_index: int) -> bool:
    if not torch.version.hip:
        return False
    props = torch.cuda.get_device_properties(device_index)
    return getattr(props, "gcnArchName", "").split(":")[0] == "gfx938"


def _resolve_device_index(device=None) -> int:
    if device is None:
        return torch.cuda.current_device()
    if isinstance(device, int):
        return device
    dev = torch.device(device)
    if dev.type != "cuda":
        raise ValueError(f"Expected a CUDA/HIP device, got {device!r}")
    return torch.cuda.current_device() if dev.index is None else dev.index


def _cp_shift(cp_size: int) -> int:
    if cp_size > 1 and (cp_size & (cp_size - 1)) == 0:
        return cp_size.bit_length() - 1
    return -1


def _pow2_shift(value: int) -> int:
    if value > 0 and (value & (value - 1)) == 0:
        return value.bit_length() - 1
    return -1


def _valid_tensor(
    t,
    device: torch.device,
    dtype,
    align: int = 1,
    *,
    require_contiguous: bool = True,
) -> bool:
    if not (
        isinstance(t, torch.Tensor)
        and t.layout == torch.strided
        and not t.is_nested
        and not t.is_neg()
        and t.is_cuda
        and t.device == device
    ):
        return False
    if require_contiguous and not t.is_contiguous():
        return False
    if isinstance(dtype, tuple):
        if t.dtype not in dtype:
            return False
    elif dtype is not None and t.dtype != dtype:
        return False
    return align <= 1 or (t.data_ptr() % align == 0)


def _valid_index_tensor(t, device: torch.device) -> bool:
    if not _valid_tensor(t, device, (torch.int32, torch.int64), 4):
        return False
    return t.dtype != torch.int64 or (t.data_ptr() % 8 == 0)


def _tensor_byte_span(t: torch.Tensor):
    if t.numel() == 0:
        return None
    elem = t.element_size()
    base = t.data_ptr()
    min_off = 0
    max_off = 0
    for size, stride in zip(t.shape, t.stride()):
        span = (size - 1) * stride
        if span < 0:
            min_off += span
        else:
            max_off += span
    return base + min_off * elem, base + (max_off + 1) * elem


def _byte_ranges_overlap(a: torch.Tensor, b: torch.Tensor) -> bool:
    span_a = _tensor_byte_span(a)
    span_b = _tensor_byte_span(b)
    if span_a is None or span_b is None:
        return False
    return span_a[0] < span_b[1] and span_b[0] < span_a[1]


@functools.cache
def _launch_fn():
    global _LAUNCH_REORDER_GATES_FN, _LAUNCH_COPY_CONV_TRACK_FN, _LAUNCH_COPY_SSM_SLOTS_FN
    source = Path(__file__).with_name("_causal_conv1d_qkv_hip.hip")
    if not torch.version.hip or not torch.cuda.is_available():
        raise RuntimeError("causal_conv1d_varlen_bf16 requires a HIP device")
    if not _is_gfx938_device(torch.cuda.current_device()):
        raise RuntimeError("causal_conv1d_varlen_bf16 requires gfx938")
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError(
            f"Warm up {source.name} via prepare_causal_conv1d_varlen_bf16() "
            "before CUDA graph capture"
        )

    from torch.utils.cpp_extension import load

    options = [
        "-O3",
        "--offload-arch=gfx938",
    ]
    digest = hashlib.sha256(repr((options, torch.version.hip)).encode())
    digest.update(source.read_bytes())
    binary = load(
        name=f"lightop_causal_conv1d_varlen_bf16_{digest.hexdigest()[:16]}",
        sources=[str(source)],
        extra_include_paths=[str(source.parent)],
        extra_cuda_cflags=options,
        with_cuda=True,
        is_python_module=False,
    )
    lib = ct.CDLL(binary)

    fn = lib.launch_causal_conv1d_varlen_bf16_w4
    fn.argtypes = [
        ct.c_void_p,  # x
        ct.c_void_p,  # w
        ct.c_void_p,  # bias
        ct.c_void_p,  # conv_pool
        ct.c_void_p,  # qsl
        ct.c_void_p,  # cidx
        ct.c_void_p,  # has_init
        ct.c_void_p,  # out_q
        ct.c_void_p,  # out_k
        ct.c_void_p,  # out_v
        ct.c_int,     # C_u4
        ct.c_int,     # q_u4
        ct.c_int,     # k_u4
        ct.c_int,     # v_u4
        ct.c_int,     # out_tokens
        ct.c_int64,   # in_rows
        ct.c_int64,   # pool_num_slots
        ct.c_int64,   # x_row_u4
        ct.c_int,     # w_row_stride
        ct.c_int64,   # pool_slot_u4
        ct.c_int64,   # pool_tap_u4
        ct.c_int,     # max_seq_len
        ct.c_int,     # num_seqs
        ct.c_int,     # cp_size
        ct.c_int,     # cp_shift
        ct.c_int,     # cp_rows_per_rank
        ct.c_int,     # cp_chunks
        ct.c_int,     # cp_block_shift
        ct.c_int,     # weight_is_f32
        ct.c_int,     # apply_silu
        ct.c_int,     # split_qkv
        ct.c_int,     # cidx_is_int64
        ct.c_void_p,  # stream
    ]
    fn.restype = ct.c_int

    fn_reorder = lib.launch_cp_reorder_kda_gates_bf16
    fn_reorder.argtypes = [
        ct.c_void_p,  # fa_in
        ct.c_void_p,  # ga_in
        ct.c_void_p,  # beta_in
        ct.c_void_p,  # fa_out
        ct.c_void_p,  # ga_out
        ct.c_void_p,  # beta_out
        ct.c_int,     # total_tokens
        ct.c_int,     # fa_u4
        ct.c_int,     # ga_u4
        ct.c_int,     # beta_elems
        ct.c_int64,   # fa_in_row_u4
        ct.c_int64,   # ga_in_row_u4
        ct.c_int64,   # beta_in_row
        ct.c_int,     # cp_size
        ct.c_int,     # cp_shift
        ct.c_int,     # cp_rows_per_rank
        ct.c_void_p,  # stream
    ]
    fn_reorder.restype = ct.c_int

    fn_conv_track = lib.launch_copy_conv_track_states_bf16
    fn_conv_track.argtypes = [
        ct.c_void_p,  # x
        ct.c_void_p,  # conv_pool
        ct.c_void_p,  # track_idx
        ct.c_void_p,  # dst_slots
        ct.c_int,     # C_u4
        ct.c_int64,   # in_rows
        ct.c_int64,   # pool_num_slots
        ct.c_int64,   # x_row_u4
        ct.c_int64,   # pool_slot_u4
        ct.c_int64,   # pool_tap_u4
        ct.c_int,     # num_tracked
        ct.c_int,     # conv_len
        ct.c_int,     # cp_size
        ct.c_int,     # cp_shift
        ct.c_int,     # cp_rows_per_rank
        ct.c_int,     # cp_chunks
        ct.c_int,     # cp_block_shift
        ct.c_int,     # track_is_int64
        ct.c_int,     # slot_is_int64
        ct.c_void_p,  # stream
    ]
    fn_conv_track.restype = ct.c_int

    fn_ssm = lib.launch_copy_ssm_slots_inplace
    fn_ssm.argtypes = [
        ct.c_void_p,  # ssm_states
        ct.c_void_p,  # src_idx
        ct.c_void_p,  # dst_idx
        ct.c_int64,   # pool_num_slots
        ct.c_int64,   # slot_u4
        ct.c_int64,   # slot_stride_u4
        ct.c_int,     # num_pairs
        ct.c_int,     # src_is_int64
        ct.c_int,     # dst_is_int64
        ct.c_void_p,  # stream
    ]
    fn_ssm.restype = ct.c_int

    _LAUNCH_REORDER_GATES_FN = fn_reorder
    _LAUNCH_COPY_CONV_TRACK_FN = fn_conv_track
    _LAUNCH_COPY_SSM_SLOTS_FN = fn_ssm
    return fn


def is_causal_conv1d_varlen_bf16_prepared() -> bool:
    return _launch_fn.cache_info().currsize > 0


def prepare_causal_conv1d_varlen_bf16(device=None) -> None:
    if not torch.version.hip or not torch.cuda.is_available():
        raise RuntimeError("causal_conv1d_varlen_bf16 requires a HIP device")
    dev_idx = _resolve_device_index(device)
    with torch.cuda.device(dev_idx):
        _launch_fn()


def _parse_splits(
    splits: Optional[Sequence[int]], channels: int
) -> Optional[Tuple[int, int, int]]:
    if splits is None:
        return None
    if len(splits) != 3:
        return None
    q_dim, k_dim, v_dim = int(splits[0]), int(splits[1]), int(splits[2])
    if (
        q_dim <= 0
        or k_dim <= 0
        or v_dim <= 0
        or (q_dim % 8) != 0
        or (k_dim % 8) != 0
        or (v_dim % 8) != 0
        or q_dim + k_dim + v_dim != channels
    ):
        return None
    return q_dim, k_dim, v_dim


def _validate_cp_layout(
    in_rows: int,
    cp_size: int,
    cp_rows_per_rank: int,
    total_tokens: Optional[int],
    cp_chunks: int = 1,
) -> Optional[int]:
    if isinstance(cp_size, bool) or not isinstance(cp_size, int) or cp_size < 1:
        return None
    if (
        isinstance(cp_rows_per_rank, bool)
        or not isinstance(cp_rows_per_rank, int)
        or cp_rows_per_rank < 0
    ):
        return None
    if (
        isinstance(cp_chunks, bool)
        or not isinstance(cp_chunks, int)
        or cp_chunks < 1
    ):
        return None
    if cp_size == 1:
        if cp_chunks != 1:
            return None
    else:
        if (
            cp_rows_per_rank <= 0
            or cp_chunks * cp_size * cp_rows_per_rank != in_rows
        ):
            return None
    out_tokens = in_rows if total_tokens is None else total_tokens
    if (
        isinstance(out_tokens, bool)
        or not isinstance(out_tokens, int)
        or out_tokens < 0
        or out_tokens > in_rows
    ):
        return None
    return out_tokens


def can_use_causal_conv1d_varlen_bf16(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor],
    conv_pool: Optional[torch.Tensor],
    query_start_loc: torch.Tensor,
    cache_indices: Optional[torch.Tensor],
    has_initial_state: Optional[torch.Tensor],
    max_seq_len: int,
    *,
    activation: Optional[str] = "silu",
    splits: Optional[Sequence[int]] = None,
    cp_size: int = 1,
    cp_rows_per_rank: int = 0,
    total_tokens: Optional[int] = None,
    cp_chunks: int = 1,
) -> bool:
    if activation not in CAUSAL_CONV1D_ACTIVATIONS:
        return False
    if (
        isinstance(max_seq_len, bool)
        or not isinstance(max_seq_len, int)
        or max_seq_len < 0
        or (max_seq_len + _CONV_T_TILE - 1) // _CONV_T_TILE > _MAX_GRID_YZ
    ):
        return False
    if not (
        isinstance(x, torch.Tensor)
        and x.is_cuda
        and _is_gfx938_device(x.device.index)
    ):
        return False
    dev = x.device
    if not (
        _valid_tensor(x, dev, torch.bfloat16, 16, require_contiguous=False)
        and x.ndim == 2
        and x.shape[0] <= _MAX_INT32
        and 0 < x.shape[1] <= _MAX_INT32
        and (x.shape[1] % 8) == 0
        and x.stride(1) == 1
        and (x.stride(0) % 8) == 0
        and x.stride(0) >= x.shape[1]
    ):
        return False
    out_tokens = _validate_cp_layout(
        x.shape[0], cp_size, cp_rows_per_rank, total_tokens, cp_chunks=cp_chunks
    )
    if out_tokens is None:
        return False
    if max_seq_len > out_tokens:
        return False
    channels = x.shape[1]
    if splits is not None and _parse_splits(splits, channels) is None:
        return False
    if not (
        _valid_tensor(
            weight,
            dev,
            (torch.bfloat16, torch.float32),
            4,
            require_contiguous=False,
        )
        and weight.ndim == 2
        and weight.shape == (channels, CAUSAL_CONV1D_WIDTH)
        and weight.stride(1) == 1
        and CAUSAL_CONV1D_WIDTH <= weight.stride(0) <= _MAX_INT32
    ):
        return False
    bias_align = 4 if weight.dtype == torch.float32 else 2
    if bias is not None and not (
        _valid_tensor(bias, dev, weight.dtype, bias_align) and bias.shape == (channels,)
    ):
        return False
    if not (
        _valid_tensor(query_start_loc, dev, torch.int32, 4)
        and query_start_loc.ndim == 1
        and query_start_loc.shape[0] >= 1
    ):
        return False
    num_seqs = query_start_loc.shape[0] - 1
    if num_seqs > _MAX_GRID_YZ:
        return False
    if out_tokens > 0 and (
        num_seqs == 0 or max_seq_len == 0 or num_seqs * max_seq_len < out_tokens
    ):
        return False
    if conv_pool is not None:
        if not (
            _valid_tensor(
                conv_pool, dev, torch.bfloat16, 16, require_contiguous=False
            )
            and conv_pool.ndim == 3
            and conv_pool.shape[1] == CAUSAL_CONV1D_WIDTH - 1
            and conv_pool.shape[2] == channels
            and conv_pool.stride(2) == 1
            and (conv_pool.stride(1) % 8) == 0
            and (conv_pool.stride(0) % 8) == 0
            and conv_pool.stride(1) >= channels
            and conv_pool.stride(0) >= (CAUSAL_CONV1D_WIDTH - 1) * conv_pool.stride(1)
            and not _byte_ranges_overlap(x, conv_pool)
        ):
            return False
    if cache_indices is not None:
        if not (
            _valid_index_tensor(cache_indices, dev)
            and cache_indices.ndim == 1
            and cache_indices.shape[0] >= num_seqs
        ):
            return False
    if has_initial_state is not None:
        if not (
            _valid_tensor(has_initial_state, dev, torch.bool, 1)
            and has_initial_state.ndim == 1
            and has_initial_state.shape[0] >= num_seqs
        ):
            return False
    if torch.is_grad_enabled():
        tensors = [x, weight]
        if bias is not None:
            tensors.append(bias)
        if conv_pool is not None:
            tensors.append(conv_pool)
        if any(t.requires_grad for t in tensors):
            return False
    return True


def causal_conv1d_varlen_bf16(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor],
    conv_pool: Optional[torch.Tensor],
    query_start_loc: torch.Tensor,
    cache_indices: Optional[torch.Tensor],
    has_initial_state: Optional[torch.Tensor],
    max_seq_len: int,
    *,
    activation: Optional[str] = "silu",
    splits: Optional[Sequence[int]] = None,
    cp_size: int = 1,
    cp_rows_per_rank: int = 0,
    total_tokens: Optional[int] = None,
    cp_chunks: int = 1,
) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Run fused channel-last varlen BF16 causal_conv1d (width=4) on gfx938.

    Caller contract (verified without GPU sync on the hot path):
    - ``query_start_loc`` is a monotonically non-decreasing int32 prefix sum
      from ``0`` to ``out_tokens`` (``x.shape[0]`` or ``total_tokens``),
      covering all ``out_tokens`` output rows;
    - ``max_seq_len`` covers ``max(query_start_loc[1:] - query_start_loc[:-1])``
      and satisfies ``0 <= max_seq_len <= out_tokens``.
    - Device kernels additionally clamp/guard all reads and writes against
      ``out_tokens``, ``x.shape[0]``, and ``conv_pool.shape[0]``.

    Supports BF16 and FP32 conv weights/bias, token-order or CP rank-major
    input (``cp_size > 1``), updates ``conv_pool`` in-place at
    ``cache_indices[:num_seqs]`` (skipping negative or out-of-range slots),
    and returns either a contiguous ``[out_tokens, C]`` tensor (when
    ``splits is None``) or a 3-tuple of contiguous ``([out_tokens, q_dim],
    [out_tokens, k_dim], [out_tokens, v_dim])`` tensors.
    """
    if not can_use_causal_conv1d_varlen_bf16(
        x,
        weight,
        bias,
        conv_pool,
        query_start_loc,
        cache_indices,
        has_initial_state,
        max_seq_len,
        activation=activation,
        splits=splits,
        cp_size=cp_size,
        cp_rows_per_rank=cp_rows_per_rank,
        total_tokens=total_tokens,
        cp_chunks=cp_chunks,
    ):
        raise ValueError(
            "causal_conv1d_varlen_bf16 requires aligned BF16 input x [T, C] "
            "(C % 8 == 0, stride(1) == 1), BF16/FP32 weight [C, 4], optional "
            "matching bias, optional conv_pool [slots, 3, C] (stride(2) == 1), "
            "int32 query_start_loc [num_seqs+1], optional int32/int64 "
            "cache_indices, optional bool has_initial_state, non-negative int "
            "max_seq_len, optional valid CP layout, and optional 3-way splits "
            "divisible by 8 on gfx938"
        )

    out_tokens = x.shape[0] if total_tokens is None else int(total_tokens)
    channels = x.shape[1]
    num_seqs = query_start_loc.shape[0] - 1
    parsed_splits = _parse_splits(splits, channels)
    if parsed_splits is not None:
        q_dim, k_dim, v_dim = parsed_splits
        out_q = x.new_empty((out_tokens, q_dim))
        out_k = x.new_empty((out_tokens, k_dim))
        out_v = x.new_empty((out_tokens, v_dim))
        split_qkv = 1
        q_u4, k_u4, v_u4 = q_dim // 8, k_dim // 8, v_dim // 8
    else:
        out_q = x.new_empty((out_tokens, channels))
        out_k = None
        out_v = None
        split_qkv = 0
        q_u4 = k_u4 = v_u4 = 0

    if out_tokens > 0 and num_seqs > 0 and max_seq_len > 0:
        weight_is_f32 = 1 if weight.dtype == torch.float32 else 0
        apply_silu = 1 if activation in ("silu", "swish") else 0
        cidx_is_int64 = (
            1 if (cache_indices is not None and cache_indices.dtype == torch.int64) else 0
        )
        x_row_u4 = x.stride(0) // 8
        w_row_stride = weight.stride(0)
        pool_slot_u4 = (conv_pool.stride(0) // 8) if conv_pool is not None else 0
        pool_tap_u4 = (conv_pool.stride(1) // 8) if conv_pool is not None else 0
        pool_num_slots = conv_pool.shape[0] if conv_pool is not None else 0
        cp_s = int(cp_size)
        cp_sh = _cp_shift(cp_s)
        cp_rpr = int(cp_rows_per_rank) if cp_s > 1 else 0
        cp_ch = int(cp_chunks) if cp_s > 1 else 1
        cp_bsh = _pow2_shift(cp_s * cp_rpr) if cp_ch > 1 else -1
        with torch.cuda.device(x.device):
            fn = _launch_fn()
            stream = torch.cuda.current_stream(x.device).cuda_stream
            status = fn(
                x.data_ptr(),
                weight.data_ptr(),
                0 if bias is None else bias.data_ptr(),
                0 if conv_pool is None else conv_pool.data_ptr(),
                query_start_loc.data_ptr(),
                0 if cache_indices is None else cache_indices.data_ptr(),
                0 if has_initial_state is None else has_initial_state.data_ptr(),
                out_q.data_ptr(),
                0 if out_k is None else out_k.data_ptr(),
                0 if out_v is None else out_v.data_ptr(),
                channels // 8,
                q_u4,
                k_u4,
                v_u4,
                int(out_tokens),
                int(x.shape[0]),
                int(pool_num_slots),
                x_row_u4,
                w_row_stride,
                pool_slot_u4,
                pool_tap_u4,
                int(max_seq_len),
                int(num_seqs),
                cp_s,
                cp_sh,
                cp_rpr,
                cp_ch,
                cp_bsh,
                weight_is_f32,
                apply_silu,
                split_qkv,
                cidx_is_int64,
                stream,
            )
            if status != 0:
                raise RuntimeError(
                    f"launch_causal_conv1d_varlen_bf16_w4 failed with HIP status {status}"
                )

    if split_qkv:
        return out_q, out_k, out_v
    return out_q


def can_use_cp_reorder_kda_gates_bf16(
    fa: torch.Tensor,
    ga: torch.Tensor,
    beta: torch.Tensor,
    cp_size: int,
    total_tokens: int,
) -> bool:
    if (
        isinstance(cp_size, bool)
        or not isinstance(cp_size, int)
        or cp_size < 1
        or isinstance(total_tokens, bool)
        or not isinstance(total_tokens, int)
        or total_tokens < 0
    ):
        return False
    if not (
        isinstance(fa, torch.Tensor)
        and fa.is_cuda
        and _is_gfx938_device(fa.device.index)
    ):
        return False
    dev = fa.device
    if not (
        _valid_tensor(fa, dev, torch.bfloat16, 16, require_contiguous=False)
        and _valid_tensor(ga, dev, torch.bfloat16, 16, require_contiguous=False)
        and _valid_tensor(beta, dev, torch.bfloat16, 2, require_contiguous=False)
        and fa.ndim == 2
        and ga.ndim == 2
        and beta.ndim == 2
        and fa.shape[0] == ga.shape[0] == beta.shape[0]
        and fa.shape[1] > 0
        and ga.shape[1] > 0
        and beta.shape[1] > 0
        and (fa.shape[1] % 8) == 0
        and (ga.shape[1] % 8) == 0
        and fa.stride(1) == 1
        and ga.stride(1) == 1
        and beta.stride(1) == 1
        and (fa.stride(0) % 8) == 0
        and (ga.stride(0) % 8) == 0
        and fa.stride(0) >= fa.shape[1]
        and ga.stride(0) >= ga.shape[1]
        and beta.stride(0) >= beta.shape[1]
    ):
        return False
    padded_rows = fa.shape[0]
    if (
        padded_rows > _MAX_INT32
        or total_tokens > _MAX_INT32 - 15
        or total_tokens > padded_rows
        or (padded_rows % cp_size) != 0
    ):
        return False
    if torch.is_grad_enabled() and any(t.requires_grad for t in (fa, ga, beta)):
        return False
    return True


def cp_reorder_kda_gates_bf16(
    fa: torch.Tensor,
    ga: torch.Tensor,
    beta: torch.Tensor,
    cp_size: int,
    total_tokens: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Reorder rank-major BF16 ``(fa, ga, beta)`` to token order in one launch."""
    if not can_use_cp_reorder_kda_gates_bf16(fa, ga, beta, cp_size, total_tokens):
        raise ValueError(
            "cp_reorder_kda_gates_bf16 requires aligned 2D BF16 (fa, ga, beta) "
            "on gfx938 with matching padded rows divisible by cp_size"
        )
    fa_out = fa.new_empty((total_tokens, fa.shape[1]))
    ga_out = ga.new_empty((total_tokens, ga.shape[1]))
    beta_out = beta.new_empty((total_tokens, beta.shape[1]))
    if total_tokens > 0:
        cp_s = int(cp_size)
        cp_rpr = fa.shape[0] // cp_s
        with torch.cuda.device(fa.device):
            _launch_fn()
            stream = torch.cuda.current_stream(fa.device).cuda_stream
            status = _LAUNCH_REORDER_GATES_FN(
                fa.data_ptr(),
                ga.data_ptr(),
                beta.data_ptr(),
                fa_out.data_ptr(),
                ga_out.data_ptr(),
                beta_out.data_ptr(),
                int(total_tokens),
                fa.shape[1] // 8,
                ga.shape[1] // 8,
                beta.shape[1],
                fa.stride(0) // 8,
                ga.stride(0) // 8,
                beta.stride(0),
                cp_s,
                _cp_shift(cp_s),
                cp_rpr,
                stream,
            )
            if status != 0:
                raise RuntimeError(
                    f"launch_cp_reorder_kda_gates_bf16 failed with HIP status {status}"
                )
    return fa_out, ga_out, beta_out


def can_use_copy_conv_track_states_bf16(
    x: torch.Tensor,
    conv_pool: torch.Tensor,
    track_conv_indices: torch.Tensor,
    conv_states_mask_indices: torch.Tensor,
    *,
    cp_size: int = 1,
    cp_rows_per_rank: int = 0,
    cp_chunks: int = 1,
) -> bool:
    if not (
        isinstance(x, torch.Tensor)
        and x.is_cuda
        and _is_gfx938_device(x.device.index)
    ):
        return False
    dev = x.device
    if not (
        _valid_tensor(x, dev, torch.bfloat16, 16, require_contiguous=False)
        and x.ndim == 2
        and x.shape[0] <= _MAX_INT32
        and 0 < x.shape[1] <= _MAX_INT32
        and (x.shape[1] % 8) == 0
        and x.stride(1) == 1
        and (x.stride(0) % 8) == 0
        and x.stride(0) >= x.shape[1]
    ):
        return False
    if (
        _validate_cp_layout(
            x.shape[0], cp_size, cp_rows_per_rank, None, cp_chunks=cp_chunks
        )
        is None
    ):
        return False
    channels = x.shape[1]
    if not (
        _valid_tensor(conv_pool, dev, torch.bfloat16, 16, require_contiguous=False)
        and conv_pool.ndim == 3
        and conv_pool.shape[1] > 0
        and conv_pool.shape[2] == channels
        and conv_pool.stride(2) == 1
        and (conv_pool.stride(1) % 8) == 0
        and (conv_pool.stride(0) % 8) == 0
        and conv_pool.stride(1) >= channels
        and conv_pool.stride(0) >= conv_pool.shape[1] * conv_pool.stride(1)
        and not _byte_ranges_overlap(x, conv_pool)
    ):
        return False
    if not (
        _valid_index_tensor(track_conv_indices, dev)
        and track_conv_indices.ndim == 2
        and track_conv_indices.shape[1] == conv_pool.shape[1]
        and track_conv_indices.shape[0] * track_conv_indices.shape[1] <= _MAX_GRID_YZ
        and _valid_index_tensor(conv_states_mask_indices, dev)
        and conv_states_mask_indices.ndim == 1
        and conv_states_mask_indices.shape[0] == track_conv_indices.shape[0]
    ):
        return False
    if torch.is_grad_enabled() and (x.requires_grad or conv_pool.requires_grad):
        return False
    return True


def copy_conv_track_states_bf16(
    x: torch.Tensor,
    conv_pool: torch.Tensor,
    track_conv_indices: torch.Tensor,
    conv_states_mask_indices: torch.Tensor,
    *,
    cp_size: int = 1,
    cp_rows_per_rank: int = 0,
    cp_chunks: int = 1,
) -> None:
    """Copy tracked conv states directly from channel-last ``x`` into ``conv_pool``."""
    if not can_use_copy_conv_track_states_bf16(
        x,
        conv_pool,
        track_conv_indices,
        conv_states_mask_indices,
        cp_size=cp_size,
        cp_rows_per_rank=cp_rows_per_rank,
        cp_chunks=cp_chunks,
    ):
        raise ValueError(
            "copy_conv_track_states_bf16 requires aligned BF16 x [T, C] and "
            "conv_pool [slots, W-1, C] with matching index tensors on gfx938"
        )
    num_tracked = track_conv_indices.shape[0]
    conv_len = track_conv_indices.shape[1]
    if num_tracked == 0 or conv_len == 0:
        return
    cp_s = int(cp_size)
    cp_rpr = int(cp_rows_per_rank) if cp_s > 1 else 0
    cp_ch = int(cp_chunks) if cp_s > 1 else 1
    cp_bsh = _pow2_shift(cp_s * cp_rpr) if cp_ch > 1 else -1
    with torch.cuda.device(x.device):
        _launch_fn()
        stream = torch.cuda.current_stream(x.device).cuda_stream
        status = _LAUNCH_COPY_CONV_TRACK_FN(
            x.data_ptr(),
            conv_pool.data_ptr(),
            track_conv_indices.data_ptr(),
            conv_states_mask_indices.data_ptr(),
            x.shape[1] // 8,
            int(x.shape[0]),
            int(conv_pool.shape[0]),
            x.stride(0) // 8,
            conv_pool.stride(0) // 8,
            conv_pool.stride(1) // 8,
            int(num_tracked),
            int(conv_len),
            cp_s,
            _cp_shift(cp_s),
            cp_rpr,
            cp_ch,
            cp_bsh,
            1 if track_conv_indices.dtype == torch.int64 else 0,
            1 if conv_states_mask_indices.dtype == torch.int64 else 0,
            stream,
        )
        if status != 0:
            raise RuntimeError(
                f"launch_copy_conv_track_states_bf16 failed with HIP status {status}"
            )


def can_use_copy_ssm_slots_inplace(
    ssm_states: torch.Tensor,
    src_indices: torch.Tensor,
    dst_indices: torch.Tensor,
    *,
    disjoint_verified: bool = False,
) -> bool:
    if not isinstance(disjoint_verified, bool):
        return False
    if not (
        isinstance(ssm_states, torch.Tensor)
        and ssm_states.is_cuda
        and _is_gfx938_device(ssm_states.device.index)
    ):
        return False
    dev = ssm_states.device
    if not (
        _valid_tensor(ssm_states, dev, None, 16, require_contiguous=False)
        and ssm_states.ndim >= 2
        and ssm_states.shape[0] > 0
        and _valid_index_tensor(src_indices, dev)
        and _valid_index_tensor(dst_indices, dev)
        and src_indices.ndim == 1
        and dst_indices.ndim == 1
        and src_indices.shape[0] == dst_indices.shape[0]
        and src_indices.shape[0] <= _MAX_GRID_YZ
    ):
        return False
    # Single-pass in-place slot copies are safe for <= 1 pair unconditionally,
    # and for > 1 pairs only when the caller certifies on host that all active
    # destinations are unique and disjoint from active sources.
    if src_indices.shape[0] > 1 and not disjoint_verified:
        return False
    # Inner slice ssm_states[0] must be contiguous and 16-byte aligned.
    shape = ssm_states.shape
    strides = ssm_states.stride()
    expected = 1
    for dim in range(len(shape) - 1, 0, -1):
        sz = shape[dim]
        if sz > 1 and strides[dim] != expected:
            return False
        expected *= sz
    elem_bytes = ssm_states.element_size()
    slot_bytes = expected * elem_bytes
    slot_stride_bytes = strides[0] * elem_bytes
    if (
        slot_bytes <= 0
        or (slot_bytes % 16) != 0
        or (slot_stride_bytes % 16) != 0
        or slot_stride_bytes < slot_bytes
    ):
        return False
    if torch.is_grad_enabled() and ssm_states.requires_grad:
        return False
    return True


def copy_ssm_slots_inplace(
    ssm_states: torch.Tensor,
    src_indices: torch.Tensor,
    dst_indices: torch.Tensor,
    *,
    disjoint_verified: bool = False,
) -> None:
    """Copy disjoint slots ``ssm_states[dst] = ssm_states[src]`` in one 128-bit pass.

    When copying more than one pair, callers must certify ``disjoint_verified=True``
    (unique active destinations disjoint from active sources) at index-generation
    time so no per-layer GPU synchronization is needed.
    """
    if not can_use_copy_ssm_slots_inplace(
        ssm_states, src_indices, dst_indices, disjoint_verified=disjoint_verified
    ):
        raise ValueError(
            "copy_ssm_slots_inplace requires 16B-aligned contiguous-slot "
            "ssm_states, matching 1D int32/int64 src/dst indices, and "
            "disjoint_verified=True for >1 pair on gfx938"
        )
    num_pairs = src_indices.shape[0]
    if num_pairs == 0:
        return
    elem_bytes = ssm_states.element_size()
    slot_elems = ssm_states.numel() // ssm_states.shape[0]
    slot_u4 = (slot_elems * elem_bytes) // 16
    slot_stride_u4 = (ssm_states.stride(0) * elem_bytes) // 16
    with torch.cuda.device(ssm_states.device):
        _launch_fn()
        stream = torch.cuda.current_stream(ssm_states.device).cuda_stream
        status = _LAUNCH_COPY_SSM_SLOTS_FN(
            ssm_states.data_ptr(),
            src_indices.data_ptr(),
            dst_indices.data_ptr(),
            int(ssm_states.shape[0]),
            slot_u4,
            slot_stride_u4,
            int(num_pairs),
            1 if src_indices.dtype == torch.int64 else 0,
            1 if dst_indices.dtype == torch.int64 else 0,
            stream,
        )
        if status != 0:
            raise RuntimeError(
                f"launch_copy_ssm_slots_inplace failed with HIP status {status}"
            )
