// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
//
// Fused channel-last varlen BF16 causal_conv1d (width=4, optional SiLU) HIP
// kernel for gfx938.
//
// - BF16 weights: 64 threads/block x 8 channels/thread (128-bit U4), weights
//   preloaded once in packed BF16 (16 VGPRs, 0 spill, 0 LDS).
// - FP32 weights: 64 threads/block x 4 channels/thread (64-bit U2), weights
//   preloaded once in FP32 registers (16 VGPRs, ~36 VGPRs total, 7 waves/SIMD,
//   0 spill, 0 LDS).
//
// Supports strided [T, C] input and native [slots, 3, C] (possibly slot-strided)
// conv_pool views, with optional direct 3-way contiguous split outputs
// (out_q, out_k, out_v) for FlashKDA. State updates run in a dedicated epilogue
// kernel after the main pass so concurrent T-tiles never race on conv_pool.

#include <cmath>
#include <cstdint>
#include <hip/hip_runtime.h>

namespace {

using U2 = uint32_t __attribute__((ext_vector_type(2)));
using U4 = uint32_t __attribute__((ext_vector_type(4)));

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

// BF16-weight path: 8 channels/thread (128-bit U4), weights preloaded once.
template <typename IdxT, bool ApplySilu, bool SplitQKV, int TTile>
__global__ __launch_bounds__(64, 4) void causal_conv1d_varlen_w4_bf16w_kernel(
    const U4 *__restrict__ x, const uint16_t *__restrict__ w,
    const uint16_t *__restrict__ bias, const U4 *__restrict__ conv_pool,
    const int32_t *__restrict__ qsl, const IdxT *__restrict__ cidx,
    const bool *__restrict__ has_init, U4 *__restrict__ out_q,
    U4 *__restrict__ out_k, U4 *__restrict__ out_v, int C_u4, int q_u4,
    int k_u4, int v_u4, int64_t x_row_u4, int w_row_stride,
    int64_t pool_slot_u4, int64_t pool_tap_u4) {
  const int c_u4 = blockIdx.x * 64 + threadIdx.x;
  if (c_u4 >= C_u4) {
    return;
  }
  const int seq = blockIdx.z;
  const int seq_start = qsl[seq];
  const int seq_end = qsl[seq + 1];
  const int seq_len = seq_end - seq_start;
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
    if (hi && slot >= 0 && conv_pool != nullptr) {
      const int64_t sb = slot * pool_slot_u4 + c_u4;
      xm3 = conv_pool[sb];
      xm2 = conv_pool[sb + pool_tap_u4];
      xm1 = conv_pool[sb + 2 * pool_tap_u4];
    }
  } else {
    xm3 = x[static_cast<int64_t>(seq_start + t0 - 3) * x_row_u4 + c_u4];
    xm2 = x[static_cast<int64_t>(seq_start + t0 - 2) * x_row_u4 + c_u4];
    xm1 = x[static_cast<int64_t>(seq_start + t0 - 1) * x_row_u4 + c_u4];
  }

  for (int t = t0; t < t1; ++t) {
    const int64_t tok = static_cast<int64_t>(seq_start + t);
    const U4 x0 = x[tok * x_row_u4 + c_u4];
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
    out_base[tok * out_stride_u4 + out_c_u4] = ov;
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
    int k_u2, int v_u2, int64_t x_row_u2, int w_row_stride,
    int64_t pool_slot_u2, int64_t pool_tap_u2) {
  const int c_u2 = blockIdx.x * 64 + threadIdx.x;
  if (c_u2 >= C_u2) {
    return;
  }
  const int seq = blockIdx.z;
  const int seq_start = qsl[seq];
  const int seq_end = qsl[seq + 1];
  const int seq_len = seq_end - seq_start;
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
    if (hi && slot >= 0 && conv_pool != nullptr) {
      const int64_t sb = slot * pool_slot_u2 + c_u2;
      xm3 = conv_pool[sb];
      xm2 = conv_pool[sb + pool_tap_u2];
      xm1 = conv_pool[sb + 2 * pool_tap_u2];
    }
  } else {
    xm3 = x[static_cast<int64_t>(seq_start + t0 - 3) * x_row_u2 + c_u2];
    xm2 = x[static_cast<int64_t>(seq_start + t0 - 2) * x_row_u2 + c_u2];
    xm1 = x[static_cast<int64_t>(seq_start + t0 - 1) * x_row_u2 + c_u2];
  }

  for (int t = t0; t < t1; ++t) {
    const int64_t tok = static_cast<int64_t>(seq_start + t);
    const U2 x0 = x[tok * x_row_u2 + c_u2];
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
    out_base[tok * out_stride_u2 + out_c_u2] = ov;
    xm3 = xm2;
    xm2 = xm1;
    xm1 = x0;
  }
}

template <typename IdxT>
__global__ __launch_bounds__(256) void causal_conv1d_varlen_w4_state_kernel(
    const U4 *__restrict__ x, U4 *__restrict__ conv_pool,
    const int32_t *__restrict__ qsl, const IdxT *__restrict__ cidx,
    const bool *__restrict__ has_init, int C_u4, int64_t x_row_u4,
    int64_t pool_slot_u4, int64_t pool_tap_u4) {
  const int c_u4 = blockIdx.x * 256 + threadIdx.x;
  if (c_u4 >= C_u4) {
    return;
  }
  const int seq = blockIdx.y;
  const int64_t slot = load_idx(cidx, seq);
  if (slot < 0) {
    return;
  }
  const int seq_start = qsl[seq];
  const int seq_end = qsl[seq + 1];
  const int seq_len = seq_end - seq_start;
  if (seq_len <= 0) {
    return;
  }
  const bool hi = (has_init != nullptr) ? has_init[seq] : false;
  const int64_t sb = slot * pool_slot_u4 + c_u4;
  U4 s0 = {0, 0, 0, 0};
  U4 s1 = {0, 0, 0, 0};
  U4 s2 = {0, 0, 0, 0};
  if (seq_len >= 3) {
    s0 = x[static_cast<int64_t>(seq_end - 3) * x_row_u4 + c_u4];
    s1 = x[static_cast<int64_t>(seq_end - 2) * x_row_u4 + c_u4];
    s2 = x[static_cast<int64_t>(seq_end - 1) * x_row_u4 + c_u4];
  } else {
    const U4 o1 = hi ? conv_pool[sb + pool_tap_u4] : U4{0, 0, 0, 0};
    const U4 o2 = hi ? conv_pool[sb + 2 * pool_tap_u4] : U4{0, 0, 0, 0};
    if (seq_len == 1) {
      s0 = o1;
      s1 = o2;
      s2 = x[static_cast<int64_t>(seq_start) * x_row_u4 + c_u4];
    } else {
      s0 = o2;
      s1 = x[static_cast<int64_t>(seq_start) * x_row_u4 + c_u4];
      s2 = x[static_cast<int64_t>(seq_start + 1) * x_row_u4 + c_u4];
    }
  }
  conv_pool[sb] = s0;
  conv_pool[sb + pool_tap_u4] = s1;
  conv_pool[sb + 2 * pool_tap_u4] = s2;
}

template <typename IdxT, bool WeightF32, bool ApplySilu, bool SplitQKV>
int launch_impl(const void *x, const void *w, const void *bias, void *conv_pool,
                const int32_t *qsl, const IdxT *cidx, const bool *has_init,
                void *out_q, void *out_k, void *out_v, int C_u4, int q_u4,
                int k_u4, int v_u4, int64_t x_row_u4, int w_row_stride,
                int64_t pool_slot_u4, int64_t pool_tap_u4, int max_seq_len,
                int num_seqs, hipStream_t stream) {
  constexpr int kTTile = 32;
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
            x_row_u4 * 2, w_row_stride, pool_slot_u4 * 2, pool_tap_u4 * 2);
  } else {
    const dim3 grid_main((C_u4 + 63) / 64, (max_seq_len + kTTile - 1) / kTTile,
                         num_seqs);
    causal_conv1d_varlen_w4_bf16w_kernel<IdxT, ApplySilu, SplitQKV, kTTile>
        <<<grid_main, 64, 0, stream>>>(
            static_cast<const U4 *>(x), static_cast<const uint16_t *>(w),
            static_cast<const uint16_t *>(bias),
            static_cast<const U4 *>(conv_pool), qsl, cidx, has_init,
            static_cast<U4 *>(out_q), static_cast<U4 *>(out_k),
            static_cast<U4 *>(out_v), C_u4, q_u4, k_u4, v_u4, x_row_u4,
            w_row_stride, pool_slot_u4, pool_tap_u4);
  }
  hipError_t err = hipGetLastError();
  if (err != hipSuccess) {
    return static_cast<int>(err);
  }
  if (conv_pool != nullptr && cidx != nullptr) {
    const dim3 grid_state((C_u4 + 255) / 256, num_seqs);
    causal_conv1d_varlen_w4_state_kernel<IdxT>
        <<<grid_state, 256, 0, stream>>>(
            static_cast<const U4 *>(x), static_cast<U4 *>(conv_pool), qsl, cidx,
            has_init, C_u4, x_row_u4, pool_slot_u4, pool_tap_u4);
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
                  int C_u4, int q_u4, int k_u4, int v_u4, int64_t x_row_u4,
                  int w_row_stride, int64_t pool_slot_u4, int64_t pool_tap_u4,
                  int max_seq_len, int num_seqs, int apply_silu, int split_qkv,
                  hipStream_t stream) {
  if (apply_silu) {
    if (split_qkv) {
      return launch_impl<IdxT, WeightF32, true, true>(
          x, w, bias, conv_pool, qsl, cidx, has_init, out_q, out_k, out_v, C_u4,
          q_u4, k_u4, v_u4, x_row_u4, w_row_stride, pool_slot_u4, pool_tap_u4,
          max_seq_len, num_seqs, stream);
    }
    return launch_impl<IdxT, WeightF32, true, false>(
        x, w, bias, conv_pool, qsl, cidx, has_init, out_q, out_k, out_v, C_u4,
        q_u4, k_u4, v_u4, x_row_u4, w_row_stride, pool_slot_u4, pool_tap_u4,
        max_seq_len, num_seqs, stream);
  }
  if (split_qkv) {
    return launch_impl<IdxT, WeightF32, false, true>(
        x, w, bias, conv_pool, qsl, cidx, has_init, out_q, out_k, out_v, C_u4,
        q_u4, k_u4, v_u4, x_row_u4, w_row_stride, pool_slot_u4, pool_tap_u4,
        max_seq_len, num_seqs, stream);
  }
  return launch_impl<IdxT, WeightF32, false, false>(
      x, w, bias, conv_pool, qsl, cidx, has_init, out_q, out_k, out_v, C_u4,
      q_u4, k_u4, v_u4, x_row_u4, w_row_stride, pool_slot_u4, pool_tap_u4,
      max_seq_len, num_seqs, stream);
}

template <typename IdxT>
int dispatch_weight(const void *x, const void *w, const void *bias,
                    void *conv_pool, const int32_t *qsl, const IdxT *cidx,
                    const bool *has_init, void *out_q, void *out_k, void *out_v,
                    int C_u4, int q_u4, int k_u4, int v_u4, int64_t x_row_u4,
                    int w_row_stride, int64_t pool_slot_u4, int64_t pool_tap_u4,
                    int max_seq_len, int num_seqs, int weight_is_f32,
                    int apply_silu, int split_qkv, hipStream_t stream) {
  if (weight_is_f32) {
    return dispatch_mode<IdxT, true>(
        x, w, bias, conv_pool, qsl, cidx, has_init, out_q, out_k, out_v, C_u4,
        q_u4, k_u4, v_u4, x_row_u4, w_row_stride, pool_slot_u4, pool_tap_u4,
        max_seq_len, num_seqs, apply_silu, split_qkv, stream);
  }
  return dispatch_mode<IdxT, false>(
      x, w, bias, conv_pool, qsl, cidx, has_init, out_q, out_k, out_v, C_u4,
      q_u4, k_u4, v_u4, x_row_u4, w_row_stride, pool_slot_u4, pool_tap_u4,
      max_seq_len, num_seqs, apply_silu, split_qkv, stream);
}

}  // namespace

extern "C" int launch_causal_conv1d_varlen_bf16_w4(
    const void *x, const void *w, const void *bias, void *conv_pool,
    const void *qsl, const void *cidx, const void *has_init, void *out_q,
    void *out_k, void *out_v, int C_u4, int q_u4, int k_u4, int v_u4,
    int64_t x_row_u4, int w_row_stride, int64_t pool_slot_u4,
    int64_t pool_tap_u4, int max_seq_len, int num_seqs, int weight_is_f32,
    int apply_silu, int split_qkv, int cidx_is_int64, hipStream_t stream) {
  if (num_seqs <= 0 || max_seq_len <= 0 || C_u4 <= 0) {
    return 0;
  }
  if (cidx_is_int64) {
    return dispatch_weight<int64_t>(
        x, w, bias, conv_pool, static_cast<const int32_t *>(qsl),
        static_cast<const int64_t *>(cidx), static_cast<const bool *>(has_init),
        out_q, out_k, out_v, C_u4, q_u4, k_u4, v_u4, x_row_u4, w_row_stride,
        pool_slot_u4, pool_tap_u4, max_seq_len, num_seqs, weight_is_f32,
        apply_silu, split_qkv, stream);
  }
  return dispatch_weight<int32_t>(
      x, w, bias, conv_pool, static_cast<const int32_t *>(qsl),
      static_cast<const int32_t *>(cidx), static_cast<const bool *>(has_init),
      out_q, out_k, out_v, C_u4, q_u4, k_u4, v_u4, x_row_u4, w_row_stride,
      pool_slot_u4, pool_tap_u4, max_seq_len, num_seqs, weight_is_f32,
      apply_silu, split_qkv, stream);
}
