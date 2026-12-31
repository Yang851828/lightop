// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
//
// Fused channel-last varlen BF16 causal_conv1d (width=4, optional SiLU) HIP
// kernels plus KDA CP gate reorder and Mamba conv/SSM tracking state copy
// helpers for gfx938.
//
// - BF16 weights: 64 threads/block x 8 channels/thread (128-bit U4), weights
//   preloaded once in packed BF16 (16 VGPRs, 0 spill, 0 LDS).
// - FP32 weights: 64 threads/block x 4 channels/thread (64-bit U2), weights
//   preloaded once in FP32 registers (16 VGPRs, ~36 VGPRs total, 7 waves/SIMD,
//   0 spill, 0 LDS).
//
// Supports strided [T, C] input (both token-order and CP rank-major layout via
// zero-table modular arithmetic) and native [slots, 3, C] (possibly
// slot-strided) conv_pool views, with optional direct 3-way contiguous split
// outputs (out_q, out_k, out_v) for FlashKDA. State updates run in a dedicated
// epilogue kernel after the main pass so concurrent T-tiles never race.

#include <cmath>
#include <cstdint>
#include <cstring>
#include <type_traits>
#include <hip/hip_runtime.h>

namespace {

using U2 = uint32_t __attribute__((ext_vector_type(2)));
using U4 = uint32_t __attribute__((ext_vector_type(4)));
using F2 = float __attribute__((ext_vector_type(2)));

__device__ __forceinline__ F2 pk_mul(F2 a, F2 b) {
  F2 c;
  asm("v_pk_mul_f32 %0, %1, %2" : "=v"(c) : "v"(a), "v"(b));
  return c;
}

__device__ __forceinline__ F2 pk_fma(F2 a, F2 b, F2 c) {
  F2 d;
  asm("v_pk_fma_f32 %0, %1, %2, %3" : "=v"(d) : "v"(a), "v"(b), "v"(c));
  return d;
}

__device__ __forceinline__ float fp(uint16_t v) {
  return __uint_as_float(static_cast<uint32_t>(v) << 16);
}

__device__ __forceinline__ float fp_lo(uint32_t u) {
  return __uint_as_float((u & 0xffffu) << 16);
}

__device__ __forceinline__ float fp_hi(uint32_t u) {
  return __uint_as_float(u & 0xffff0000u);
}

__device__ __forceinline__ uint32_t pack_u32(float a, float b) {
  unsigned v;
  asm("v_cvt_pk_bf16_f32 %0, %1, %2" : "=v"(v) : "v"(a), "v"(b));
  return v;
}

__device__ __forceinline__ float fast_silu(float v) {
  constexpr float kLog2E = 1.44269504088896340736f;
  return v * __builtin_amdgcn_rcpf(1.0f + __builtin_amdgcn_exp2f(-v * kLog2E));
}

template <typename IdxT>
__device__ __forceinline__ int64_t load_idx(const IdxT *p, int i) {
  return static_cast<int64_t>(p[i]);
}

__device__ __forceinline__ int64_t map_cp_row(int64_t tok, int cp_size,
                                              int cp_shift,
                                              int cp_rows_per_rank,
                                              int cp_chunks = 1,
                                              int cp_block_shift = -1) {
  if (tok < 0) {
    return -1;
  }
  if (cp_size <= 1) {
    return tok;
  }
  int64_t base = 0;
  int64_t local_tok = tok;
  if (cp_chunks > 1) {
    if (cp_block_shift >= 0) {
      const int64_t chunk_id = local_tok >> cp_block_shift;
      base = chunk_id << cp_block_shift;
      local_tok = local_tok & ((int64_t{1} << cp_block_shift) - 1);
    } else {
      const int64_t block =
          static_cast<int64_t>(cp_size) * static_cast<int64_t>(cp_rows_per_rank);
      const int64_t chunk_id = local_tok / block;
      base = chunk_id * block;
      local_tok = local_tok - base;
    }
  }
  if (cp_shift >= 0) {
    const int64_t r = local_tok & ((int64_t{1} << cp_shift) - 1);
    const int64_t q = local_tok >> cp_shift;
    return base + r * cp_rows_per_rank + q;
  }
  return base + (local_tok % cp_size) * cp_rows_per_rank +
         (local_tok / cp_size);
}

template <typename VecT>
__device__ __forceinline__ VecT load_row_safe(const VecT *__restrict__ base,
                                              int64_t row, int64_t num_rows,
                                              int64_t row_stride, int col) {
  if (row < 0 || row >= num_rows) {
    return VecT{};
  }
  return base[row * row_stride + col];
}

// BF16-weight path: 8 channels/thread (128-bit U4), weights preloaded once.
template <typename IdxT, bool ApplySilu, bool SplitQKV, int TTile>
__global__ __launch_bounds__(64, 4) void causal_conv1d_varlen_w4_bf16w_kernel(
    const U4 *__restrict__ x, const uint16_t *__restrict__ w,
    const uint16_t *__restrict__ bias, const U4 *__restrict__ conv_pool,
    const int32_t *__restrict__ qsl, const IdxT *__restrict__ cidx,
    const bool *__restrict__ has_init, U4 *__restrict__ out_q,
    U4 *__restrict__ out_k, U4 *__restrict__ out_v, int C_u4, int q_u4,
    int k_u4, int v_u4, int out_tokens, int64_t in_rows, int64_t pool_num_slots,
    int64_t x_row_u4, int w_row_stride, int64_t pool_slot_u4,
    int64_t pool_tap_u4, int cp_size, int cp_shift, int cp_rows_per_rank,
    int cp_chunks, int cp_block_shift) {
  const int c_u4 = blockIdx.x * 64 + threadIdx.x;
  if (c_u4 >= C_u4) {
    return;
  }
  const int seq = blockIdx.z;
  const int seq_start = qsl[seq];
  const int seq_end = qsl[seq + 1];
  if (seq_start < 0 || seq_start >= out_tokens || seq_end <= seq_start) {
    return;
  }
  const int eff_end = seq_end < out_tokens ? seq_end : out_tokens;
  const int seq_len = eff_end - seq_start;
  const int t0 = blockIdx.y * TTile;
  if (t0 >= seq_len) {
    return;
  }
  const int t1 = min(t0 + TTile, seq_len);

  U4 *out_base = out_q;
  int out_stride_u4 = C_u4;
  int out_c_u4 = c_u4;
  if constexpr (SplitQKV) {
    if (c_u4 < q_u4) {
      out_base = out_q;
      out_stride_u4 = q_u4;
      out_c_u4 = c_u4;
    } else if (c_u4 < q_u4 + k_u4) {
      out_base = out_k;
      out_stride_u4 = k_u4;
      out_c_u4 = c_u4 - q_u4;
    } else {
      out_base = out_v;
      out_stride_u4 = v_u4;
      out_c_u4 = c_u4 - q_u4 - k_u4;
    }
  }

  const int c0 = c_u4 * 8;
  U2 w_bf[8];
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const uint16_t *wp = w + static_cast<int64_t>(c0 + j) * w_row_stride;
    w_bf[j] = U2{static_cast<uint32_t>(wp[0]) |
                     (static_cast<uint32_t>(wp[1]) << 16),
                 static_cast<uint32_t>(wp[2]) |
                     (static_cast<uint32_t>(wp[3]) << 16)};
  }

  const int64_t slot = (cidx != nullptr) ? load_idx(cidx, seq) : -1;
  const bool hi = (has_init != nullptr) ? has_init[seq] : false;

  U4 xm3 = {0, 0, 0, 0};
  U4 xm2 = {0, 0, 0, 0};
  U4 xm1 = {0, 0, 0, 0};
  if (t0 == 0) {
    if (hi && slot >= 0 && slot < pool_num_slots && conv_pool != nullptr) {
      const int64_t sb = slot * pool_slot_u4 + c_u4;
      xm3 = conv_pool[sb];
      xm2 = conv_pool[sb + pool_tap_u4];
      xm1 = conv_pool[sb + 2 * pool_tap_u4];
    }
  } else {
    const int64_t base_t = static_cast<int64_t>(seq_start) + t0;
    const int64_t r3 = map_cp_row(base_t - 3, cp_size, cp_shift,
                                  cp_rows_per_rank, cp_chunks, cp_block_shift);
    const int64_t r2 = map_cp_row(base_t - 2, cp_size, cp_shift,
                                  cp_rows_per_rank, cp_chunks, cp_block_shift);
    const int64_t r1 = map_cp_row(base_t - 1, cp_size, cp_shift,
                                  cp_rows_per_rank, cp_chunks, cp_block_shift);
    xm3 = load_row_safe(x, r3, in_rows, x_row_u4, c_u4);
    xm2 = load_row_safe(x, r2, in_rows, x_row_u4, c_u4);
    xm1 = load_row_safe(x, r1, in_rows, x_row_u4, c_u4);
  }

  for (int t = t0; t < t1; ++t) {
    const int tok_i = seq_start + t;
    const int64_t src_row =
        map_cp_row(static_cast<int64_t>(tok_i), cp_size, cp_shift,
                   cp_rows_per_rank, cp_chunks, cp_block_shift);
    const U4 x0 = load_row_safe(x, src_row, in_rows, x_row_u4, c_u4);
    U4 ov;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const int j0 = 2 * k;
      const int j1 = 2 * k + 1;
      float v0 = (bias != nullptr) ? fp(bias[c0 + j0]) : 0.0f;
      v0 = fmaf(fp_lo(w_bf[j0][0]), fp_lo(xm3[k]), v0);
      v0 = fmaf(fp_hi(w_bf[j0][0]), fp_lo(xm2[k]), v0);
      v0 = fmaf(fp_lo(w_bf[j0][1]), fp_lo(xm1[k]), v0);
      v0 = fmaf(fp_hi(w_bf[j0][1]), fp_lo(x0[k]), v0);
      float v1 = (bias != nullptr) ? fp(bias[c0 + j1]) : 0.0f;
      v1 = fmaf(fp_lo(w_bf[j1][0]), fp_hi(xm3[k]), v1);
      v1 = fmaf(fp_hi(w_bf[j1][0]), fp_hi(xm2[k]), v1);
      v1 = fmaf(fp_lo(w_bf[j1][1]), fp_hi(xm1[k]), v1);
      v1 = fmaf(fp_hi(w_bf[j1][1]), fp_hi(x0[k]), v1);
      if constexpr (ApplySilu) {
        v0 = fast_silu(v0);
        v1 = fast_silu(v1);
      }
      ov[k] = pack_u32(v0, v1);
    }
    out_base[static_cast<int64_t>(tok_i) * out_stride_u4 + out_c_u4] = ov;
    xm3 = xm2;
    xm2 = xm1;
    xm1 = x0;
  }
}

// FP32-weight path: 4 channels/thread (64-bit U2), all 16 FP32 weights
// preloaded once in registers (~36 VGPRs total, 7 waves/SIMD, 0 spill!).
template <typename IdxT, bool ApplySilu, bool SplitQKV, int TTile>
__global__ __launch_bounds__(64, 6) void causal_conv1d_varlen_w4_f32w_kernel(
    const U2 *__restrict__ x, const float *__restrict__ w,
    const float *__restrict__ bias, const U2 *__restrict__ conv_pool,
    const int32_t *__restrict__ qsl, const IdxT *__restrict__ cidx,
    const bool *__restrict__ has_init, U2 *__restrict__ out_q,
    U2 *__restrict__ out_k, U2 *__restrict__ out_v, int C_u2, int q_u2,
    int k_u2, int v_u2, int out_tokens, int64_t in_rows, int64_t pool_num_slots,
    int64_t x_row_u2, int w_row_stride, int64_t pool_slot_u2,
    int64_t pool_tap_u2, int cp_size, int cp_shift, int cp_rows_per_rank,
    int cp_chunks, int cp_block_shift) {
  const int c_u2 = blockIdx.x * 64 + threadIdx.x;
  if (c_u2 >= C_u2) {
    return;
  }
  const int seq = blockIdx.z;
  const int seq_start = qsl[seq];
  const int seq_end = qsl[seq + 1];
  if (seq_start < 0 || seq_start >= out_tokens || seq_end <= seq_start) {
    return;
  }
  const int eff_end = seq_end < out_tokens ? seq_end : out_tokens;
  const int seq_len = eff_end - seq_start;
  const int t0 = blockIdx.y * TTile;
  if (t0 >= seq_len) {
    return;
  }
  const int t1 = min(t0 + TTile, seq_len);

  U2 *out_base = out_q;
  int out_stride_u2 = C_u2;
  int out_c_u2 = c_u2;
  if constexpr (SplitQKV) {
    if (c_u2 < q_u2) {
      out_base = out_q;
      out_stride_u2 = q_u2;
      out_c_u2 = c_u2;
    } else if (c_u2 < q_u2 + k_u2) {
      out_base = out_k;
      out_stride_u2 = k_u2;
      out_c_u2 = c_u2 - q_u2;
    } else {
      out_base = out_v;
      out_stride_u2 = v_u2;
      out_c_u2 = c_u2 - q_u2 - k_u2;
    }
  }

  const int c0 = c_u2 * 4;
  float w0[4], w1[4], w2[4], w3[4], bs[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float *wp = w + static_cast<int64_t>(c0 + j) * w_row_stride;
    w0[j] = wp[0];
    w1[j] = wp[1];
    w2[j] = wp[2];
    w3[j] = wp[3];
    bs[j] = (bias != nullptr) ? bias[c0 + j] : 0.0f;
  }

  const int64_t slot = (cidx != nullptr) ? load_idx(cidx, seq) : -1;
  const bool hi = (has_init != nullptr) ? has_init[seq] : false;

  U2 xm3 = {0, 0};
  U2 xm2 = {0, 0};
  U2 xm1 = {0, 0};
  if (t0 == 0) {
    if (hi && slot >= 0 && slot < pool_num_slots && conv_pool != nullptr) {
      const int64_t sb = slot * pool_slot_u2 + c_u2;
      xm3 = conv_pool[sb];
      xm2 = conv_pool[sb + pool_tap_u2];
      xm1 = conv_pool[sb + 2 * pool_tap_u2];
    }
  } else {
    const int64_t base_t = static_cast<int64_t>(seq_start) + t0;
    const int64_t r3 = map_cp_row(base_t - 3, cp_size, cp_shift,
                                  cp_rows_per_rank, cp_chunks, cp_block_shift);
    const int64_t r2 = map_cp_row(base_t - 2, cp_size, cp_shift,
                                  cp_rows_per_rank, cp_chunks, cp_block_shift);
    const int64_t r1 = map_cp_row(base_t - 1, cp_size, cp_shift,
                                  cp_rows_per_rank, cp_chunks, cp_block_shift);
    xm3 = load_row_safe(x, r3, in_rows, x_row_u2, c_u2);
    xm2 = load_row_safe(x, r2, in_rows, x_row_u2, c_u2);
    xm1 = load_row_safe(x, r1, in_rows, x_row_u2, c_u2);
  }

  for (int t = t0; t < t1; ++t) {
    const int tok_i = seq_start + t;
    const int64_t src_row =
        map_cp_row(static_cast<int64_t>(tok_i), cp_size, cp_shift,
                   cp_rows_per_rank, cp_chunks, cp_block_shift);
    const U2 x0 = load_row_safe(x, src_row, in_rows, x_row_u2, c_u2);
    U2 ov;
#pragma unroll
    for (int k = 0; k < 2; ++k) {
      const int j0 = 2 * k;
      const int j1 = 2 * k + 1;
      float v0 = fmaf(w0[j0], fp_lo(xm3[k]), bs[j0]);
      v0 = fmaf(w1[j0], fp_lo(xm2[k]), v0);
      v0 = fmaf(w2[j0], fp_lo(xm1[k]), v0);
      v0 = fmaf(w3[j0], fp_lo(x0[k]), v0);
      float v1 = fmaf(w0[j1], fp_hi(xm3[k]), bs[j1]);
      v1 = fmaf(w1[j1], fp_hi(xm2[k]), v1);
      v1 = fmaf(w2[j1], fp_hi(xm1[k]), v1);
      v1 = fmaf(w3[j1], fp_hi(x0[k]), v1);
      if constexpr (ApplySilu) {
        v0 = fast_silu(v0);
        v1 = fast_silu(v1);
      }
      ov[k] = pack_u32(v0, v1);
    }
    out_base[static_cast<int64_t>(tok_i) * out_stride_u2 + out_c_u2] = ov;
    xm3 = xm2;
    xm2 = xm1;
    xm1 = x0;
  }
}

template <typename IdxT>
__global__ __launch_bounds__(256) void causal_conv1d_varlen_w4_state_kernel(
    const U4 *__restrict__ x, U4 *__restrict__ conv_pool,
    const int32_t *__restrict__ qsl, const IdxT *__restrict__ cidx,
    const bool *__restrict__ has_init, int C_u4, int out_tokens,
    int64_t in_rows, int64_t pool_num_slots, int64_t x_row_u4,
    int64_t pool_slot_u4, int64_t pool_tap_u4, int cp_size, int cp_shift,
    int cp_rows_per_rank, int cp_chunks, int cp_block_shift) {
  const int c_u4 = blockIdx.x * 256 + threadIdx.x;
  if (c_u4 >= C_u4) {
    return;
  }
  const int seq = blockIdx.y;
  const int64_t slot = load_idx(cidx, seq);
  if (slot < 0 || slot >= pool_num_slots) {
    return;
  }
  const int seq_start = qsl[seq];
  const int seq_end = qsl[seq + 1];
  if (seq_start < 0 || seq_start >= out_tokens || seq_end <= seq_start) {
    return;
  }
  const int eff_end = seq_end < out_tokens ? seq_end : out_tokens;
  const int seq_len = eff_end - seq_start;
  const bool hi = (has_init != nullptr) ? has_init[seq] : false;
  const int64_t sb = slot * pool_slot_u4 + c_u4;
  U4 s0 = {0, 0, 0, 0};
  U4 s1 = {0, 0, 0, 0};
  U4 s2 = {0, 0, 0, 0};
  if (seq_len >= 3) {
    s0 = load_row_safe(
        x,
        map_cp_row(static_cast<int64_t>(eff_end) - 3, cp_size, cp_shift,
                   cp_rows_per_rank, cp_chunks, cp_block_shift),
        in_rows, x_row_u4, c_u4);
    s1 = load_row_safe(
        x,
        map_cp_row(static_cast<int64_t>(eff_end) - 2, cp_size, cp_shift,
                   cp_rows_per_rank, cp_chunks, cp_block_shift),
        in_rows, x_row_u4, c_u4);
    s2 = load_row_safe(
        x,
        map_cp_row(static_cast<int64_t>(eff_end) - 1, cp_size, cp_shift,
                   cp_rows_per_rank, cp_chunks, cp_block_shift),
        in_rows, x_row_u4, c_u4);
  } else {
    const U4 o1 = hi ? conv_pool[sb + pool_tap_u4] : U4{0, 0, 0, 0};
    const U4 o2 = hi ? conv_pool[sb + 2 * pool_tap_u4] : U4{0, 0, 0, 0};
    if (seq_len == 1) {
      s0 = o1;
      s1 = o2;
      s2 = load_row_safe(
          x,
          map_cp_row(static_cast<int64_t>(seq_start), cp_size, cp_shift,
                     cp_rows_per_rank, cp_chunks, cp_block_shift),
          in_rows, x_row_u4, c_u4);
    } else {
      s0 = o2;
      s1 = load_row_safe(
          x,
          map_cp_row(static_cast<int64_t>(seq_start), cp_size, cp_shift,
                     cp_rows_per_rank, cp_chunks, cp_block_shift),
          in_rows, x_row_u4, c_u4);
      s2 = load_row_safe(
          x,
          map_cp_row(static_cast<int64_t>(seq_start) + 1, cp_size, cp_shift,
                     cp_rows_per_rank, cp_chunks, cp_block_shift),
          in_rows, x_row_u4, c_u4);
    }
  }
  conv_pool[sb] = s0;
  conv_pool[sb + pool_tap_u4] = s1;
  conv_pool[sb + 2 * pool_tap_u4] = s2;
}

// Fused 1-launch rank-major -> sequence-order reorder for small KDA gates
// (fa [P, D_fa], ga [P, D_ga], beta [P, D_b]) in BF16.
// 16 threads per token (16 tokens per 256-thread block) -> 100% lane activity
// for D=128 (16 x U4) and vectorized 128-bit coalesced reads/writes.
__global__ __launch_bounds__(256) void cp_reorder_kda_gates_bf16_kernel(
    const U4 *__restrict__ fa_in, const U4 *__restrict__ ga_in,
    const uint16_t *__restrict__ beta_in, U4 *__restrict__ fa_out,
    U4 *__restrict__ ga_out, uint16_t *__restrict__ beta_out, int total_tokens,
    int fa_u4, int ga_u4, int beta_elems, int64_t fa_in_row_u4,
    int64_t ga_in_row_u4, int64_t beta_in_row, int cp_size, int cp_shift,
    int cp_rows_per_rank) {
  const int sub = threadIdx.x >> 4;
  const int lane = threadIdx.x & 15;
  const int tok = blockIdx.x * 16 + sub;
  if (tok >= total_tokens) {
    return;
  }
  const int64_t src_row = map_cp_row(tok, cp_size, cp_shift, cp_rows_per_rank);
  const int64_t dst_row = static_cast<int64_t>(tok);

  for (int i = lane; i < fa_u4; i += 16) {
    fa_out[dst_row * fa_u4 + i] = fa_in[src_row * fa_in_row_u4 + i];
  }
  for (int i = lane; i < ga_u4; i += 16) {
    ga_out[dst_row * ga_u4 + i] = ga_in[src_row * ga_in_row_u4 + i];
  }
  for (int i = lane; i < beta_elems; i += 16) {
    beta_out[dst_row * beta_elems + i] = beta_in[src_row * beta_in_row + i];
  }
}

// Vectorized 128-bit copy for Mamba prefix-cache conv tracking:
// conv_pool[dst_slots[n], tap, :] = x[map_cp_row(track_idx[n, tap]), :]
// Negative indices are sentinel no-ops; out-of-range positive indices are
// rejected before any memory access to guarantee bounds safety.
template <typename TrackIdxT, typename SlotIdxT>
__global__ __launch_bounds__(256) void copy_conv_track_states_bf16_kernel(
    const U4 *__restrict__ x, U4 *__restrict__ conv_pool,
    const TrackIdxT *__restrict__ track_idx,
    const SlotIdxT *__restrict__ dst_slots, int C_u4, int64_t in_rows,
    int64_t pool_num_slots, int64_t x_row_u4, int64_t pool_slot_u4,
    int64_t pool_tap_u4, int conv_len, int cp_size, int cp_shift,
    int cp_rows_per_rank, int cp_chunks, int cp_block_shift) {
  const int c_u4 = blockIdx.x * 256 + threadIdx.x;
  if (c_u4 >= C_u4) {
    return;
  }
  const int pair = blockIdx.y;
  const int n = pair / conv_len;
  const int tap = pair - n * conv_len;
  const int64_t dst_slot = static_cast<int64_t>(dst_slots[n]);
  const int64_t tok = static_cast<int64_t>(track_idx[pair]);
  if (dst_slot < 0 || dst_slot >= pool_num_slots || tok < 0 || tok >= in_rows) {
    return;
  }
  const int64_t src_row = map_cp_row(tok, cp_size, cp_shift, cp_rows_per_rank,
                                     cp_chunks, cp_block_shift);
  if (src_row < 0 || src_row >= in_rows) {
    return;
  }
  conv_pool[dst_slot * pool_slot_u4 + tap * pool_tap_u4 + c_u4] =
      x[src_row * x_row_u4 + c_u4];
}

// Vectorized 128-bit single-pass in-place copy for disjoint SSM slots:
// ssm_states[dst[n], :] = ssm_states[src[n], :]
// Negative indices are sentinel no-ops; out-of-range positive indices are
// skipped so writes never escape [0, pool_num_slots).
template <typename SrcIdxT, typename DstIdxT>
__global__ __launch_bounds__(256) void copy_ssm_slots_inplace_kernel(
    U4 *__restrict__ ssm_states, const SrcIdxT *__restrict__ src_idx,
    const DstIdxT *__restrict__ dst_idx, int64_t pool_num_slots,
    int64_t slot_u4, int64_t slot_stride_u4) {
  const int n = blockIdx.y;
  const int64_t s = static_cast<int64_t>(src_idx[n]);
  const int64_t d = static_cast<int64_t>(dst_idx[n]);
  if (s < 0 || s >= pool_num_slots || d < 0 || d >= pool_num_slots || s == d) {
    return;
  }
  const U4 *__restrict__ sp = ssm_states + s * slot_stride_u4;
  U4 *__restrict__ dp = ssm_states + d * slot_stride_u4;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * 256;
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
       i < slot_u4; i += stride) {
    dp[i] = sp[i];
  }
}

// Enable 128-bit packed prefill tile path on all gfx938 devices (BW1100, BW1300_LC, 64/72-CU).
bool is_gfx938_prefill_tiles_supported() {
  int device;
  if (hipGetDevice(&device) != hipSuccess)
    return false;
  static thread_local int last_device = -1;
  static thread_local bool supported = false;
  if (device != last_device) {
    hipDeviceProp_t props{};
    if (hipGetDeviceProperties(&props, device) != hipSuccess)
      return false;
    supported = std::strncmp(props.gcnArchName, "gfx938", 6) == 0;
    last_device = device;
  }
  return supported;
}

// Generalized GLM-XT KDA FP32-tap channel-last 128-bit packed prefill kernel.
// Supports arbitrary out_tokens, batch sizes, CP power-of-2 rank-major layouts
// (including padded inputs where out_tokens <= in_rows), and equal-split Q/K/V
// widths (TP8 C=4608, TP4 C=9216, etc.). Keeps the dedicated state kernel for
// race-free updates across concurrent T-tiles.
template <typename IdxT, int T, int P, int Threads, bool CP>
__global__ __launch_bounds__(Threads) void glm_xt_prefill_tiles(
    const uint32_t *__restrict__ x, const float *__restrict__ w,
    const uint32_t *__restrict__ pool, const int32_t *__restrict__ starts,
    const IdxT *__restrict__ ids, const bool *__restrict__ prefix,
    uint32_t *__restrict__ oq, uint32_t *__restrict__ ok,
    uint32_t *__restrict__ ov, int n, int64_t in_rows, int batch,
    int64_t capacity, int64_t stride, int64_t slot_stride, int64_t tap_stride,
    int plane_u2, int cp_size, int cp_shift, int shard, int cp_chunks,
    int cp_block_shift) {
  using Packed = uint32_t __attribute__((ext_vector_type(P)));
  const int tile = static_cast<int>(blockIdx.y);
  int seq = 0;
  if (batch > 1) {
    int bit = 1;
    while ((bit << 1) < batch) bit <<= 1;
    for (; bit; bit >>= 1) {
      const int mid = seq + bit;
      if (mid < batch && starts[mid] / T + mid <= tile)
        seq = mid;
    }
  }
  const int start = starts[seq], end = starts[seq + 1];
  if (start < 0 || end > n || start >= end)
    return;
  const int pos = (tile - start / T - seq) * T;
  if (pos < 0 || pos >= end - start)
    return;
  const int row = start + pos;
  const int c = (static_cast<int>(blockIdx.x) * Threads + threadIdx.x) * P;
  if (c >= plane_u2 * 3)
    return;
  const int plane = c / plane_u2;
  uint32_t *dst = (plane == 0 ? oq : plane == 1 ? ok : ov) +
                  static_cast<int64_t>(row) * plane_u2 + (c - plane * plane_u2);

  auto physical = [=](int r) -> int64_t {
    if constexpr (!CP) {
      return static_cast<int64_t>(r);
    }
    return map_cp_row(static_cast<int64_t>(r), cp_size, cp_shift, shard,
                      cp_chunks, cp_block_shift);
  };

  Packed history[3] = {};
  if (pos != 0) {
#pragma unroll
    for (int j = 0; j < 3; ++j) {
      const int64_t pr = physical(row - 3 + j);
      if (pr >= 0 && pr < in_rows) {
        history[j] = *reinterpret_cast<const Packed *>(x + pr * stride + c);
      }
    }
  } else if (prefix != nullptr && prefix[seq] && pool != nullptr &&
             ids != nullptr && capacity > 0) {
    const int64_t slot = load_idx(ids, seq);
    if (slot >= 0 && slot < capacity) {
#pragma unroll
      for (int j = 0; j < 3; ++j) {
        history[j] = *reinterpret_cast<const Packed *>(
            pool + slot * slot_stride + j * tap_stride + c);
      }
    }
  }

  F2 wpk[P][4];
#pragma unroll
  for (int p = 0; p < P; ++p) {
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      wpk[p][k] = F2{w[(2 * (c + p)) * 4 + k], w[(2 * (c + p) + 1) * 4 + k]};
    }
  }

  auto process = [&](auto full) {
    for (int t = 0; t < T; t += 4) {
      Packed in[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        if (full || row + t + i < end) {
          const int64_t pr = physical(row + t + i);
          if constexpr (!CP) {
            in[i] = *reinterpret_cast<const Packed *>(x + pr * stride + c);
          } else {
            in[i] = (pr >= 0 && pr < in_rows)
                        ? *reinterpret_cast<const Packed *>(x + pr * stride + c)
                        : Packed{};
          }
        }
      }
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        if (full || row + t + i < end) {
          Packed result;
#pragma unroll
          for (int p = 0; p < P; ++p) {
            const F2 h0 = F2{fp_lo(history[0][p]), fp_hi(history[0][p])};
            const F2 h1 = F2{fp_lo(history[1][p]), fp_hi(history[1][p])};
            const F2 h2 = F2{fp_lo(history[2][p]), fp_hi(history[2][p])};
            const F2 h3 = F2{fp_lo(in[i][p]), fp_hi(in[i][p])};
            F2 acc = pk_mul(wpk[p][0], h0);
            acc = pk_fma(wpk[p][1], h1, acc);
            acc = pk_fma(wpk[p][2], h2, acc);
            acc = pk_fma(wpk[p][3], h3, acc);
            result[p] = pack_u32(fast_silu(acc[0]), fast_silu(acc[1]));
            history[0][p] = history[1][p];
            history[1][p] = history[2][p];
            history[2][p] = in[i][p];
          }
          *reinterpret_cast<Packed *>(
              dst + static_cast<int64_t>(t + i) * plane_u2) = result;
        }
      }
    }
  };
  if (row + T <= end)
    process(std::true_type{});
  else
    process(std::false_type{});
}

template <typename IdxT, bool WeightF32, bool ApplySilu, bool SplitQKV>
int launch_impl(const void *x, const void *w, const void *bias, void *conv_pool,
                const int32_t *qsl, const IdxT *cidx, const bool *has_init,
                void *out_q, void *out_k, void *out_v, int C_u4, int q_u4,
                int k_u4, int v_u4, int out_tokens, int64_t in_rows,
                int64_t pool_num_slots, int64_t x_row_u4, int w_row_stride,
                int64_t pool_slot_u4, int64_t pool_tap_u4, int max_seq_len,
                int num_seqs, int cp_size, int cp_shift, int cp_rows_per_rank,
                int cp_chunks, int cp_block_shift, hipStream_t stream) {
  constexpr int kTTile = 32;
  bool fast = false;
  if constexpr (WeightF32 && SplitQKV && ApplySilu) {
    const int plane_u2 = q_u4 * 4;
    const uintptr_t ptr_bits =
        uintptr_t(x) | uintptr_t(out_q) | uintptr_t(out_k) | uintptr_t(out_v) |
        (conv_pool ? uintptr_t(conv_pool) : 0);
    if ((ptr_bits & 15) == 0 && !bias && q_u4 > 0 && q_u4 == k_u4 &&
        k_u4 == v_u4 && C_u4 == 3 * q_u4 && (plane_u2 % 4) == 0 &&
        w_row_stride == 4 && num_seqs > 0 && out_tokens >= 1024 &&
        out_tokens <= in_rows &&
        is_gfx938_prefill_tiles_supported()) {
      constexpr int Pairs = 4, Threads = 64;
      const int c_u2 = plane_u2 * 3;
      const int grid_x = (c_u2 + Threads * Pairs - 1) / (Threads * Pairs);
      auto launch_t = [&](auto t_tag) {
        constexpr int Steps = decltype(t_tag)::value;
        const int64_t grid_y = static_cast<int64_t>(out_tokens / Steps) + num_seqs;
        if (grid_y > 0 && grid_y <= 65535) {
          const dim3 blocks(static_cast<unsigned>(grid_x),
                            static_cast<unsigned>(grid_y));
          if (cp_size <= 1) {
            glm_xt_prefill_tiles<IdxT, Steps, Pairs, Threads, false>
                <<<blocks, Threads, 0, stream>>>(
                    static_cast<const uint32_t *>(x),
                    static_cast<const float *>(w),
                    static_cast<const uint32_t *>(conv_pool), qsl, cidx,
                    has_init, static_cast<uint32_t *>(out_q),
                    static_cast<uint32_t *>(out_k),
                    static_cast<uint32_t *>(out_v), out_tokens, in_rows,
                    num_seqs, pool_num_slots, x_row_u4 * 4, pool_slot_u4 * 4,
                    pool_tap_u4 * 4, plane_u2, cp_size, cp_shift,
                    cp_rows_per_rank, cp_chunks, cp_block_shift);
          } else {
            glm_xt_prefill_tiles<IdxT, Steps, Pairs, Threads, true>
                <<<blocks, Threads, 0, stream>>>(
                    static_cast<const uint32_t *>(x),
                    static_cast<const float *>(w),
                    static_cast<const uint32_t *>(conv_pool), qsl, cidx,
                    has_init, static_cast<uint32_t *>(out_q),
                    static_cast<uint32_t *>(out_k),
                    static_cast<uint32_t *>(out_v), out_tokens, in_rows,
                    num_seqs, pool_num_slots, x_row_u4 * 4, pool_slot_u4 * 4,
                    pool_tap_u4 * 4, plane_u2, cp_size, cp_shift,
                    cp_rows_per_rank, cp_chunks, cp_block_shift);
          }
          fast = true;
        }
      };
      if (out_tokens >= 131072) {
        launch_t(std::integral_constant<int, 64>{});
      } else {
        launch_t(std::integral_constant<int, 32>{});
      }
    }
  }

  if (!fast) {
    if constexpr (WeightF32) {
      const int C_u2 = C_u4 * 2;
      const dim3 grid_main((C_u2 + 63) / 64, (max_seq_len + kTTile - 1) / kTTile,
                           num_seqs);
      causal_conv1d_varlen_w4_f32w_kernel<IdxT, ApplySilu, SplitQKV, kTTile>
          <<<grid_main, 64, 0, stream>>>(
              static_cast<const U2 *>(x), static_cast<const float *>(w),
              static_cast<const float *>(bias),
              static_cast<const U2 *>(conv_pool), qsl, cidx, has_init,
              static_cast<U2 *>(out_q), static_cast<U2 *>(out_k),
              static_cast<U2 *>(out_v), C_u2, q_u4 * 2, k_u4 * 2, v_u4 * 2,
              out_tokens, in_rows, pool_num_slots, x_row_u4 * 2, w_row_stride,
              pool_slot_u4 * 2, pool_tap_u4 * 2, cp_size, cp_shift,
              cp_rows_per_rank, cp_chunks, cp_block_shift);
    } else {
      const dim3 grid_main((C_u4 + 63) / 64, (max_seq_len + kTTile - 1) / kTTile,
                           num_seqs);
      causal_conv1d_varlen_w4_bf16w_kernel<IdxT, ApplySilu, SplitQKV, kTTile>
          <<<grid_main, 64, 0, stream>>>(
              static_cast<const U4 *>(x), static_cast<const uint16_t *>(w),
              static_cast<const uint16_t *>(bias),
              static_cast<const U4 *>(conv_pool), qsl, cidx, has_init,
              static_cast<U4 *>(out_q), static_cast<U4 *>(out_k),
              static_cast<U4 *>(out_v), C_u4, q_u4, k_u4, v_u4, out_tokens,
              in_rows, pool_num_slots, x_row_u4, w_row_stride, pool_slot_u4,
              pool_tap_u4, cp_size, cp_shift, cp_rows_per_rank, cp_chunks,
              cp_block_shift);
    }
  }
  hipError_t err = hipGetLastError();
  if (err != hipSuccess) {
    return static_cast<int>(err);
  }
  if (conv_pool != nullptr && cidx != nullptr && pool_num_slots > 0) {
    const dim3 grid_state((C_u4 + 255) / 256, num_seqs);
    causal_conv1d_varlen_w4_state_kernel<IdxT>
        <<<grid_state, 256, 0, stream>>>(
            static_cast<const U4 *>(x), static_cast<U4 *>(conv_pool), qsl, cidx,
            has_init, C_u4, out_tokens, in_rows, pool_num_slots, x_row_u4,
            pool_slot_u4, pool_tap_u4, cp_size, cp_shift, cp_rows_per_rank,
            cp_chunks, cp_block_shift);
    err = hipGetLastError();
    if (err != hipSuccess) {
      return static_cast<int>(err);
    }
  }
  return 0;
}

template <typename IdxT, bool WeightF32>
int dispatch_mode(const void *x, const void *w, const void *bias,
                  void *conv_pool, const int32_t *qsl, const IdxT *cidx,
                  const bool *has_init, void *out_q, void *out_k, void *out_v,
                  int C_u4, int q_u4, int k_u4, int v_u4, int out_tokens,
                  int64_t in_rows, int64_t pool_num_slots, int64_t x_row_u4,
                  int w_row_stride, int64_t pool_slot_u4, int64_t pool_tap_u4,
                  int max_seq_len, int num_seqs, int cp_size, int cp_shift,
                  int cp_rows_per_rank, int cp_chunks, int cp_block_shift,
                  int apply_silu, int split_qkv, hipStream_t stream) {
  if (apply_silu) {
    if (split_qkv) {
      return launch_impl<IdxT, WeightF32, true, true>(
          x, w, bias, conv_pool, qsl, cidx, has_init, out_q, out_k, out_v, C_u4,
          q_u4, k_u4, v_u4, out_tokens, in_rows, pool_num_slots, x_row_u4,
          w_row_stride, pool_slot_u4, pool_tap_u4, max_seq_len, num_seqs,
          cp_size, cp_shift, cp_rows_per_rank, cp_chunks, cp_block_shift,
          stream);
    }
    return launch_impl<IdxT, WeightF32, true, false>(
        x, w, bias, conv_pool, qsl, cidx, has_init, out_q, out_k, out_v, C_u4,
        q_u4, k_u4, v_u4, out_tokens, in_rows, pool_num_slots, x_row_u4,
        w_row_stride, pool_slot_u4, pool_tap_u4, max_seq_len, num_seqs,
        cp_size, cp_shift, cp_rows_per_rank, cp_chunks, cp_block_shift, stream);
  }
  if (split_qkv) {
    return launch_impl<IdxT, WeightF32, false, true>(
        x, w, bias, conv_pool, qsl, cidx, has_init, out_q, out_k, out_v, C_u4,
        q_u4, k_u4, v_u4, out_tokens, in_rows, pool_num_slots, x_row_u4,
        w_row_stride, pool_slot_u4, pool_tap_u4, max_seq_len, num_seqs,
        cp_size, cp_shift, cp_rows_per_rank, cp_chunks, cp_block_shift, stream);
  }
  return launch_impl<IdxT, WeightF32, false, false>(
      x, w, bias, conv_pool, qsl, cidx, has_init, out_q, out_k, out_v, C_u4,
      q_u4, k_u4, v_u4, out_tokens, in_rows, pool_num_slots, x_row_u4,
      w_row_stride, pool_slot_u4, pool_tap_u4, max_seq_len, num_seqs, cp_size,
      cp_shift, cp_rows_per_rank, cp_chunks, cp_block_shift, stream);
}

template <typename IdxT>
int dispatch_weight(const void *x, const void *w, const void *bias,
                    void *conv_pool, const int32_t *qsl, const IdxT *cidx,
                    const bool *has_init, void *out_q, void *out_k, void *out_v,
                    int C_u4, int q_u4, int k_u4, int v_u4, int out_tokens,
                    int64_t in_rows, int64_t pool_num_slots, int64_t x_row_u4,
                    int w_row_stride, int64_t pool_slot_u4, int64_t pool_tap_u4,
                    int max_seq_len, int num_seqs, int cp_size, int cp_shift,
                    int cp_rows_per_rank, int cp_chunks, int cp_block_shift,
                    int weight_is_f32, int apply_silu, int split_qkv,
                    hipStream_t stream) {
  if (weight_is_f32) {
    return dispatch_mode<IdxT, true>(
        x, w, bias, conv_pool, qsl, cidx, has_init, out_q, out_k, out_v, C_u4,
        q_u4, k_u4, v_u4, out_tokens, in_rows, pool_num_slots, x_row_u4,
        w_row_stride, pool_slot_u4, pool_tap_u4, max_seq_len, num_seqs,
        cp_size, cp_shift, cp_rows_per_rank, cp_chunks, cp_block_shift,
        apply_silu, split_qkv, stream);
  }
  return dispatch_mode<IdxT, false>(
      x, w, bias, conv_pool, qsl, cidx, has_init, out_q, out_k, out_v, C_u4,
      q_u4, k_u4, v_u4, out_tokens, in_rows, pool_num_slots, x_row_u4,
      w_row_stride, pool_slot_u4, pool_tap_u4, max_seq_len, num_seqs, cp_size,
      cp_shift, cp_rows_per_rank, cp_chunks, cp_block_shift, apply_silu,
      split_qkv, stream);
}

}  // namespace

extern "C" int launch_causal_conv1d_varlen_bf16_w4(
    const void *x, const void *w, const void *bias, void *conv_pool,
    const void *qsl, const void *cidx, const void *has_init, void *out_q,
    void *out_k, void *out_v, int C_u4, int q_u4, int k_u4, int v_u4,
    int out_tokens, int64_t in_rows, int64_t pool_num_slots, int64_t x_row_u4,
    int w_row_stride, int64_t pool_slot_u4, int64_t pool_tap_u4,
    int max_seq_len, int num_seqs, int cp_size, int cp_shift,
    int cp_rows_per_rank, int cp_chunks, int cp_block_shift, int weight_is_f32,
    int apply_silu, int split_qkv, int cidx_is_int64, hipStream_t stream) {
  if (out_tokens <= 0 || num_seqs <= 0 || max_seq_len <= 0 || C_u4 <= 0) {
    return 0;
  }
  if (cidx_is_int64) {
    return dispatch_weight<int64_t>(
        x, w, bias, conv_pool, static_cast<const int32_t *>(qsl),
        static_cast<const int64_t *>(cidx), static_cast<const bool *>(has_init),
        out_q, out_k, out_v, C_u4, q_u4, k_u4, v_u4, out_tokens, in_rows,
        pool_num_slots, x_row_u4, w_row_stride, pool_slot_u4, pool_tap_u4,
        max_seq_len, num_seqs, cp_size, cp_shift, cp_rows_per_rank, cp_chunks,
        cp_block_shift, weight_is_f32, apply_silu, split_qkv, stream);
  }
  return dispatch_weight<int32_t>(
      x, w, bias, conv_pool, static_cast<const int32_t *>(qsl),
      static_cast<const int32_t *>(cidx), static_cast<const bool *>(has_init),
      out_q, out_k, out_v, C_u4, q_u4, k_u4, v_u4, out_tokens, in_rows,
      pool_num_slots, x_row_u4, w_row_stride, pool_slot_u4, pool_tap_u4,
      max_seq_len, num_seqs, cp_size, cp_shift, cp_rows_per_rank, cp_chunks,
      cp_block_shift, weight_is_f32, apply_silu, split_qkv, stream);
}

extern "C" int launch_cp_reorder_kda_gates_bf16(
    const void *fa_in, const void *ga_in, const void *beta_in, void *fa_out,
    void *ga_out, void *beta_out, int total_tokens, int fa_u4, int ga_u4,
    int beta_elems, int64_t fa_in_row_u4, int64_t ga_in_row_u4,
    int64_t beta_in_row, int cp_size, int cp_shift, int cp_rows_per_rank,
    hipStream_t stream) {
  if (total_tokens <= 0) {
    return 0;
  }
  const int blocks = (total_tokens + 15) / 16;
  cp_reorder_kda_gates_bf16_kernel<<<blocks, 256, 0, stream>>>(
      static_cast<const U4 *>(fa_in), static_cast<const U4 *>(ga_in),
      static_cast<const uint16_t *>(beta_in), static_cast<U4 *>(fa_out),
      static_cast<U4 *>(ga_out), static_cast<uint16_t *>(beta_out),
      total_tokens, fa_u4, ga_u4, beta_elems, fa_in_row_u4, ga_in_row_u4,
      beta_in_row, cp_size, cp_shift, cp_rows_per_rank);
  return static_cast<int>(hipGetLastError());
}

extern "C" int launch_copy_conv_track_states_bf16(
    const void *x, void *conv_pool, const void *track_idx,
    const void *dst_slots, int C_u4, int64_t in_rows, int64_t pool_num_slots,
    int64_t x_row_u4, int64_t pool_slot_u4, int64_t pool_tap_u4,
    int num_tracked, int conv_len, int cp_size, int cp_shift,
    int cp_rows_per_rank, int cp_chunks, int cp_block_shift,
    int track_is_int64, int slot_is_int64, hipStream_t stream) {
  if (num_tracked <= 0 || conv_len <= 0 || C_u4 <= 0 || in_rows <= 0 ||
      pool_num_slots <= 0) {
    return 0;
  }
  const dim3 grid((C_u4 + 255) / 256, num_tracked * conv_len);
  if (track_is_int64) {
    if (slot_is_int64) {
      copy_conv_track_states_bf16_kernel<int64_t, int64_t>
          <<<grid, 256, 0, stream>>>(
              static_cast<const U4 *>(x), static_cast<U4 *>(conv_pool),
              static_cast<const int64_t *>(track_idx),
              static_cast<const int64_t *>(dst_slots), C_u4, in_rows,
              pool_num_slots, x_row_u4, pool_slot_u4, pool_tap_u4, conv_len,
              cp_size, cp_shift, cp_rows_per_rank, cp_chunks, cp_block_shift);
    } else {
      copy_conv_track_states_bf16_kernel<int64_t, int32_t>
          <<<grid, 256, 0, stream>>>(
              static_cast<const U4 *>(x), static_cast<U4 *>(conv_pool),
              static_cast<const int64_t *>(track_idx),
              static_cast<const int32_t *>(dst_slots), C_u4, in_rows,
              pool_num_slots, x_row_u4, pool_slot_u4, pool_tap_u4, conv_len,
              cp_size, cp_shift, cp_rows_per_rank, cp_chunks, cp_block_shift);
    }
  } else {
    if (slot_is_int64) {
      copy_conv_track_states_bf16_kernel<int32_t, int64_t>
          <<<grid, 256, 0, stream>>>(
              static_cast<const U4 *>(x), static_cast<U4 *>(conv_pool),
              static_cast<const int32_t *>(track_idx),
              static_cast<const int64_t *>(dst_slots), C_u4, in_rows,
              pool_num_slots, x_row_u4, pool_slot_u4, pool_tap_u4, conv_len,
              cp_size, cp_shift, cp_rows_per_rank, cp_chunks, cp_block_shift);
    } else {
      copy_conv_track_states_bf16_kernel<int32_t, int32_t>
          <<<grid, 256, 0, stream>>>(
              static_cast<const U4 *>(x), static_cast<U4 *>(conv_pool),
              static_cast<const int32_t *>(track_idx),
              static_cast<const int32_t *>(dst_slots), C_u4, in_rows,
              pool_num_slots, x_row_u4, pool_slot_u4, pool_tap_u4, conv_len,
              cp_size, cp_shift, cp_rows_per_rank, cp_chunks, cp_block_shift);
    }
  }
  return static_cast<int>(hipGetLastError());
}

extern "C" int launch_copy_ssm_slots_inplace(
    void *ssm_states, const void *src_idx, const void *dst_idx,
    int64_t pool_num_slots, int64_t slot_u4, int64_t slot_stride_u4,
    int num_pairs, int src_is_int64, int dst_is_int64, hipStream_t stream) {
  if (num_pairs <= 0 || slot_u4 <= 0 || pool_num_slots <= 0) {
    return 0;
  }
  const int64_t full_blocks = (slot_u4 + 255) / 256;
  const int grid_x =
      static_cast<int>(full_blocks < 256 ? full_blocks : 256);
  const dim3 grid(grid_x, num_pairs);
  if (src_is_int64) {
    if (dst_is_int64) {
      copy_ssm_slots_inplace_kernel<int64_t, int64_t>
          <<<grid, 256, 0, stream>>>(
              static_cast<U4 *>(ssm_states),
              static_cast<const int64_t *>(src_idx),
              static_cast<const int64_t *>(dst_idx), pool_num_slots, slot_u4,
              slot_stride_u4);
    } else {
      copy_ssm_slots_inplace_kernel<int64_t, int32_t>
          <<<grid, 256, 0, stream>>>(
              static_cast<U4 *>(ssm_states),
              static_cast<const int64_t *>(src_idx),
              static_cast<const int32_t *>(dst_idx), pool_num_slots, slot_u4,
              slot_stride_u4);
    }
  } else {
    if (dst_is_int64) {
      copy_ssm_slots_inplace_kernel<int32_t, int64_t>
          <<<grid, 256, 0, stream>>>(
              static_cast<U4 *>(ssm_states),
              static_cast<const int32_t *>(src_idx),
              static_cast<const int64_t *>(dst_idx), pool_num_slots, slot_u4,
              slot_stride_u4);
    } else {
      copy_ssm_slots_inplace_kernel<int32_t, int32_t>
          <<<grid, 256, 0, stream>>>(
              static_cast<U4 *>(ssm_states),
              static_cast<const int32_t *>(src_idx),
              static_cast<const int32_t *>(dst_idx), pool_num_slots, slot_u4,
              slot_stride_u4);
    }
  }
  return static_cast<int>(hipGetLastError());
}
