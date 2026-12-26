# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Fused channel-last varlen BF16 causal_conv1d (width=4) HIP kernel for gfx938.

Operates directly on channel-last ``[T, C]`` BF16 input, BF16 or FP32 conv
weights/bias, and the native ``[num_slots, 3, C]`` BF16 conv state pool
(including slot-strided views), with optional direct 3-way split outputs
``(out_q, out_k, out_v)`` so FlashKDA receives contiguous tensors in a single
pass without extra transposes or copies.
"""

import ctypes as ct
import functools
import hashlib
from pathlib import Path
from typing import Optional, Sequence, Tuple, Union

import torch

CAUSAL_CONV1D_WIDTH = 4
CAUSAL_CONV1D_ACTIVATIONS = (None, "none", "silu", "swish")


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
    elif t.dtype != dtype:
        return False
    return align <= 1 or (t.data_ptr() % align == 0)


@functools.cache
def _launch_fn():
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
    fn = ct.CDLL(binary).launch_causal_conv1d_varlen_bf16_w4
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
        ct.c_int64,   # x_row_u4
        ct.c_int,     # w_row_stride
        ct.c_int64,   # pool_slot_u4
        ct.c_int64,   # pool_tap_u4
        ct.c_int,     # max_seq_len
        ct.c_int,     # num_seqs
        ct.c_int,     # weight_is_f32
        ct.c_int,     # apply_silu
        ct.c_int,     # split_qkv
        ct.c_int,     # cidx_is_int64
        ct.c_void_p,  # stream
    ]
    fn.restype = ct.c_int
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
) -> bool:
    if activation not in CAUSAL_CONV1D_ACTIVATIONS:
        return False
    if isinstance(max_seq_len, bool) or not isinstance(max_seq_len, int) or max_seq_len < 0:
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
        and x.shape[1] > 0
        and (x.shape[1] % 8) == 0
        and x.stride(1) == 1
        and (x.stride(0) % 8) == 0
        and x.stride(0) >= x.shape[1]
    ):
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
        and weight.stride(0) >= CAUSAL_CONV1D_WIDTH
    ):
        return False
    if bias is not None and not (
        _valid_tensor(bias, dev, weight.dtype, 2) and bias.shape == (channels,)
    ):
        return False
    if not (
        _valid_tensor(query_start_loc, dev, torch.int32, 4)
        and query_start_loc.ndim == 1
        and query_start_loc.shape[0] >= 1
    ):
        return False
    num_seqs = query_start_loc.shape[0] - 1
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
        ):
            return False
    if cache_indices is not None:
        if not (
            _valid_tensor(cache_indices, dev, (torch.int32, torch.int64), 4)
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
) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Run fused channel-last varlen BF16 causal_conv1d (width=4) on gfx938.

    Supports BF16 and FP32 conv weights/bias, updates ``conv_pool`` in-place at
    ``cache_indices[:num_seqs]`` (skipping negative slots), and returns either
    a contiguous ``[T, C]`` tensor (when ``splits is None``) or a 3-tuple of
    contiguous ``([T, q_dim], [T, k_dim], [T, v_dim])`` tensors.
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
    ):
        raise ValueError(
            "causal_conv1d_varlen_bf16 requires aligned BF16 input x [T, C] "
            "(C % 8 == 0, stride(1) == 1), BF16/FP32 weight [C, 4], optional "
            "matching bias, optional conv_pool [slots, 3, C] (stride(2) == 1), "
            "int32 query_start_loc [num_seqs+1], optional int32/int64 "
            "cache_indices, optional bool has_initial_state, non-negative int "
            "max_seq_len, and optional 3-way splits divisible by 8 on gfx938"
        )

    tokens, channels = x.shape
    num_seqs = query_start_loc.shape[0] - 1
    parsed_splits = _parse_splits(splits, channels)
    if parsed_splits is not None:
        q_dim, k_dim, v_dim = parsed_splits
        out_q = x.new_empty((tokens, q_dim))
        out_k = x.new_empty((tokens, k_dim))
        out_v = x.new_empty((tokens, v_dim))
        split_qkv = 1
        q_u4, k_u4, v_u4 = q_dim // 8, k_dim // 8, v_dim // 8
    else:
        out_q = x.new_empty((tokens, channels))
        out_k = None
        out_v = None
        split_qkv = 0
        q_u4 = k_u4 = v_u4 = 0

    if tokens > 0 and num_seqs > 0 and max_seq_len > 0:
        weight_is_f32 = 1 if weight.dtype == torch.float32 else 0
        apply_silu = 1 if activation in ("silu", "swish") else 0
        cidx_is_int64 = (
            1 if (cache_indices is not None and cache_indices.dtype == torch.int64) else 0
        )
        x_row_u4 = x.stride(0) // 8
        w_row_stride = weight.stride(0)
        pool_slot_u4 = (conv_pool.stride(0) // 8) if conv_pool is not None else 0
        pool_tap_u4 = (conv_pool.stride(1) // 8) if conv_pool is not None else 0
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
                x_row_u4,
                w_row_stride,
                pool_slot_u4,
                pool_tap_u4,
                int(max_seq_len),
                int(num_seqs),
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
