// SPDX-License-Identifier: Apache-2.0
// W4A8 gate/up activation on gfx938.
#pragma once
#include <cstdint>
#include <hip/hip_runtime.h>

namespace {
using B8 = uint16_t __attribute__((ext_vector_type(8)));
using Q8 = int8_t __attribute__((ext_vector_type(8)));

__device__ __forceinline__ float sigmoid(float x) {
  // Match Triton's exp2 lowering. Correct the hardware reciprocal with the
  // residual of 1 - d*r. An overflowing exponential gives an exact zero.
  float d = 1.0f + __builtin_amdgcn_exp2f(-0x1.715476p+0f * x);
  float r = __builtin_amdgcn_rcpf(d);
  return r == 0.0f ? 0.0f : fmaf(r, fmaf(-d, r, 1.0f), r);
}

template <bool Masked = false>
__device__ __forceinline__ float soften(uint16_t x) {
  float v = __uint_as_float(unsigned(x) << 16);
  // BF16 inputs: combining the power of two with 0.1 preserves rounding.
  // Where 2*v would overflow, sigmoid already saturates to exactly 0 or 1.
  if constexpr (Masked)
    return 10.0f * fmaf(2.0f, sigmoid(v * 0.2f), -1.0f);
  return 10.0f * (2.0f * sigmoid(2.0f * v * 0.1f) - 1.0f);
}

__device__ __forceinline__ float round_bf16(float x) {
  unsigned u = __float_as_uint(x);
  return __uint_as_float((u + 0x7fff + ((u >> 16) & 1)) & 0xffff0000u);
}

constexpr int Threads = 192;
constexpr int LookupThreads = 3072 / 8; // one BF16 vector pair per thread

template <int Code>
__device__ __forceinline__ float max_dpp(float x) {
  return fmaxf(x, __uint_as_float(__builtin_amdgcn_update_dpp(
                      0, __float_as_uint(x), Code, 15, 15, true)));
}

template <bool Masked = false, bool LookupGate = false>
__device__ __forceinline__ void
swiglu_row(int row, const B8 *__restrict__ input, Q8 *__restrict__ out,
           float *__restrict__ scales, int nan_column = 0,
           const float *__restrict__ gate_values = nullptr) {
  constexpr int Packs = 3072 / 8;
  constexpr int Block = LookupGate ? LookupThreads : Threads;
  constexpr int Items = Packs / Block;
  int t = threadIdx.x;
  __shared__ float maxima[Block / 64];
  int pos = row * Packs;
  float a[Items][8], mx = Masked ? __uint_as_float(0x7fc00000u) : 0.0f;
#pragma unroll
  for (int i = 0; i < Items; ++i) {
    int offset = 2 * pos + i * Block + t;
    B8 gate = input[offset], up = input[offset + Packs];
    if constexpr (LookupGate) {
      static_assert(Masked);
      // Stage four independent LUT reads before consuming any of them.
      // This scheduling barrier emits no wave synchronization.
#pragma unroll
      for (int start = 0; start < 8; start += 4) {
        float values[4];
#pragma unroll
        for (int j = 0; j < 4; ++j)
          values[j] = gate_values[gate[start + j]];
        __builtin_amdgcn_sched_barrier(0);
#pragma unroll
        for (int j = 0; j < 4; j += 2) {
          int col = start + j;
          float lo = values[j] * soften<true>(up[col]);
          float hi = values[j + 1] * soften<true>(up[col + 1]);
          unsigned pair;
          asm("v_cvt_pk_bf16_f32 %0, %1, %2" : "=v"(pair) : "v"(lo), "v"(hi));
          a[i][col] = __uint_as_float(pair << 16);
          a[i][col + 1] = __uint_as_float(pair & 0xffff0000u);
          mx = fmaxf(fmaxf(mx, fabsf(a[i][col])), fabsf(a[i][col + 1]));
        }
      }
    } else {
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        float g = soften<Masked>(gate[j]);
        float v = g * sigmoid(g) * soften<Masked>(up[j]);
        if constexpr (Masked) {
          const unsigned bits = __builtin_hcu_cvt_bf16_f32(v, false, false);
          a[i][j] = __uint_as_float(bits << 16);
        } else {
          a[i][j] = round_bf16(v);
        }
        mx = fmaxf(mx, fabsf(a[i][j]));
      }
    }
  }
  if constexpr (LookupGate) {
    // Reduce within each 16-lane row, then broadcast lanes 15 and 31.
    mx = max_dpp<273>(max_dpp<274>(max_dpp<276>(max_dpp<280>(mx))));
    mx = max_dpp<323>(max_dpp<322>(mx));
    if (t % 64 == 63)
      maxima[t / 64] = mx;
  } else {
    // Only the first two exchanges cross a 16-lane DPP row.
#pragma unroll
    for (int step = 32; step >= 16; step >>= 1)
      mx = fmaxf(mx, __shfl_xor(mx, step, 64));
    mx = fmaxf(mx, __uint_as_float(__builtin_amdgcn_mov_dpp(
                       __float_as_uint(mx), 0x128, 15, 15, true)));
    mx = fmaxf(mx, __uint_as_float(__builtin_amdgcn_mov_dpp(
                       __float_as_uint(mx), 0x124, 15, 15, true)));
    mx = fmaxf(mx, __uint_as_float(__builtin_amdgcn_mov_dpp(__float_as_uint(mx),
                                                            0x4e, 15, 15, true)));
    mx = fmaxf(mx, __uint_as_float(__builtin_amdgcn_mov_dpp(__float_as_uint(mx),
                                                            0xb1, 15, 15, true)));
    if (t % 64 == 0)
      maxima[t / 64] = mx;
  }
  __syncthreads();
  // Only the wave owners have a valid partial after DPP. Inactive lanes
  // can hold zero, which must not override a row containing only NaNs.
  mx = maxima[0];
#pragma unroll
  for (int i = 1; i < Block / 64; ++i)
    mx = fmaxf(mx, maxima[i]);
  if (t == 0) {
    if constexpr (Masked) {
      if (__builtin_isnan(mx)) {
        // The reference reduction propagates one payload on all-NaN rows.
        // Its selected element depends on the compiled Triton layout.
        const auto *v = reinterpret_cast<const uint16_t *>(input) + row * 6144;
        unsigned u = v[nan_column + 3072] & 0x7fff;
        if (u <= 0x7f80)
          u = v[nan_column] & 0x7fff;
        mx = __uint_as_float((u | 0x40u) << 16);
      }
    }
    scales[row] = mx / 127.0f;
  }
  float inv = mx > 0.0f ? 127.0f / mx : 0.0f;
#pragma unroll
  for (int i = 0; i < Items; ++i) {
    Q8 q;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      float v = a[i][j] * inv;
      // Truncate toward zero after the signed half-step, matching Triton.
      float biased = v + copysignf(0.5f, v);
      // Row absmax bounds finite values by 127 before the half-step.
      // Truncation stays in range. Keep min first to map NaN to +127.
      if constexpr (LookupGate)
        q[j] = static_cast<int8_t>(fminf(127.0f, biased));
      else if constexpr (Masked)
        q[j] = static_cast<int8_t>(fmaxf(-128.0f, fminf(127.0f, biased)));
      else
        q[j] = static_cast<int8_t>(fminf(127.0f, fmaxf(-128.0f, biased)));
    }
    out[pos + i * Block + t] = q;
  }
}
} // namespace
