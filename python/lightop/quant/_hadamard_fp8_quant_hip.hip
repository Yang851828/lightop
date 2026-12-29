// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
//
// Fused Walsh-Hadamard transform (D = 128) + per-row OCP FP8 E4M3FN dynamic
// quantization HIP kernel for gfx938.
//
// Geometry: 4 lanes per row (32 elements/lane), 16 rows per wave64, 64 rows per
// 256-thread block. Stages 0..4 run purely in registers using packed dual-FP32
// (v_pk_add_f32 / v_pk_fma_f32 / v_pk_mul_f32), stages 5..6 use single-cycle
// DPP quad_perm (0xb1 / 0x4e), and FP8 conversion uses native gfx938 hardware
// __builtin_hcu_cvt_pk_fp8_f32. Zero LDS, zero __syncthreads(), 16B loads/stores.

#include <cmath>
#include <cstdint>
#include <hip/hip_runtime.h>

namespace {

using F2 = float __attribute__((ext_vector_type(2)));
using B2 = uint16_t __attribute__((ext_vector_type(2)));
using B8 = uint16_t __attribute__((ext_vector_type(8)));
using U32_4 = uint32_t __attribute__((ext_vector_type(4)));

__device__ __forceinline__ float bf16_to_f32(uint16_t v) {
  return __uint_as_float(static_cast<uint32_t>(v) << 16);
}

__device__ __forceinline__ uint16_t f32_to_bf16_bits(float a) {
  unsigned v;
  asm("v_cvt_pk_bf16_f32 %0, %1, %2" : "=v"(v) : "v"(a), "v"(a));
  return static_cast<uint16_t>(v & 0xffffu);
}

__device__ __forceinline__ B2 pack_bf16(float a, float b) {
  unsigned v;
  asm("v_cvt_pk_bf16_f32 %0, %1, %2" : "=v"(v) : "v"(a), "v"(b));
  return __builtin_bit_cast(B2, v);
}

__device__ __forceinline__ F2 pk_add(F2 a, F2 b) {
  F2 c;
  asm("v_pk_add_f32 %0, %1, %2" : "=v"(c) : "v"(a), "v"(b));
  return c;
}

__device__ __forceinline__ F2 pk_sub(F2 a, F2 b) {
  F2 c;
  const F2 neg1 = F2{-1.0f, -1.0f};
  asm("v_pk_fma_f32 %0, %1, %2, %3" : "=v"(c) : "v"(b), "v"(neg1), "v"(a));
  return c;
}

__device__ __forceinline__ F2 pk_mul(F2 a, F2 b) {
  F2 c;
  asm("v_pk_mul_f32 %0, %1, %2" : "=v"(c) : "v"(a), "v"(b));
  return c;
}

template <int Op>
__device__ __forceinline__ float dpp_b32(float v) {
  return __uint_as_float(
      __builtin_amdgcn_mov_dpp(__float_as_uint(v), Op, 15, 15, true));
}

__device__ __forceinline__ uint32_t pack_fp8_e4m3fn_x4(float a, float b,
                                                       float c, float d) {
  int32_t res = 0;
  res = __builtin_hcu_cvt_pk_fp8_f32(a, b, res, false);
  res = __builtin_hcu_cvt_pk_fp8_f32(c, d, res, true);
  return static_cast<uint32_t>(res);
}

template <bool IsQuery, bool WeightIsF32>
__global__ __launch_bounds__(256) void hadamard_fp8_quant_d128_4t_kernel(
    const B8 *__restrict__ x,
    const void *__restrict__ weights,
    U32_4 *__restrict__ out,
    float *__restrict__ scales,
    int64_t rows,
    float score_scale) {
  const int lane4 = threadIdx.x & 3;
  const int row_in_blk = threadIdx.x >> 2;
  const int64_t row = static_cast<int64_t>(blockIdx.x) * 64 + row_in_blk;
  if (row >= rows) return;

  F2 v[16];
  const B8 *xp = x + row * 16 + lane4 * 4;
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const B8 r = xp[k];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      // Stage 0 (step = 1) fused on load
      const float x0 = bf16_to_f32(r[i * 2]);
      const float x1 = bf16_to_f32(r[i * 2 + 1]);
      v[k * 4 + i] = F2{x0 + x1, x0 - x1};
    }
  }

  // Stage 1 (step = 2): packed F2
#pragma unroll
  for (int i = 0; i < 16; i += 2) {
    const F2 a = pk_add(v[i], v[i + 1]);
    const F2 b = pk_sub(v[i], v[i + 1]);
    v[i] = a;
    v[i + 1] = b;
  }
  // Stage 2 (step = 4): packed F2
#pragma unroll
  for (int i = 0; i < 16; i += 4) {
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const F2 a = pk_add(v[i + j], v[i + j + 2]);
      const F2 b = pk_sub(v[i + j], v[i + j + 2]);
      v[i + j] = a;
      v[i + j + 2] = b;
    }
  }
  // Stage 3 (step = 8): packed F2
#pragma unroll
  for (int i = 0; i < 16; i += 8) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const F2 a = pk_add(v[i + j], v[i + j + 4]);
      const F2 b = pk_sub(v[i + j], v[i + j + 4]);
      v[i + j] = a;
      v[i + j + 4] = b;
    }
  }
  // Stage 4 (step = 16): packed F2
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const F2 a = pk_add(v[j], v[j + 8]);
    const F2 b = pk_sub(v[j], v[j + 8]);
    v[j] = a;
    v[j + 8] = b;
  }
  // Stage 5 (step = 32 -> lane4 ^ 1): DPP quad_perm[1,0,3,2] = 0xb1
  {
    const bool lo = (lane4 & 1) == 0;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      const F2 o = F2{dpp_b32<0xb1>(v[i][0]), dpp_b32<0xb1>(v[i][1])};
      v[i] = lo ? pk_add(v[i], o) : pk_sub(o, v[i]);
    }
  }
  // Stage 6 (step = 64 -> lane4 ^ 2): DPP quad_perm[2,3,0,1] = 0x4e
  {
    const bool lo = (lane4 & 2) == 0;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      const F2 o = F2{dpp_b32<0x4e>(v[i][0]), dpp_b32<0x4e>(v[i][1])};
      v[i] = lo ? pk_add(v[i], o) : pk_sub(o, v[i]);
    }
  }

  // Scale by 1 / sqrt(128) and round through BF16 back to FP32.
  // BF16 magnitude bits: 0..0x7f7f finite, 0x7f80 inf, >0x7f80 NaN.
  constexpr F2 kInvSqrt128_2 = F2{0.08838834764831845f, 0.08838834764831845f};
  int peak = 0;
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    const F2 sc = pk_mul(v[i], kInvSqrt128_2);
    const B2 p = pack_bf16(sc[0], sc[1]);
    v[i] = F2{bf16_to_f32(p[0]), bf16_to_f32(p[1])};
    peak = max(peak, static_cast<int>(p[0] & 0x7fffu));
    peak = max(peak, static_cast<int>(p[1] & 0x7fffu));
  }

  peak = max(peak, __builtin_amdgcn_mov_dpp(peak, 0xb1, 15, 15, true));
  peak = max(peak, __builtin_amdgcn_mov_dpp(peak, 0x4e, 15, 15, true));

  const float mx = (peak > 0x7f80)
                       ? __uint_as_float(0x7fc00000u)
                       : fmaxf(bf16_to_f32(static_cast<uint16_t>(peak)), 1.0e-4f);

  float inv_scale;
  if constexpr (IsQuery) {
    const float ratio = mx * (1.0f / 448.0f);
    float scale;
    if (isnan(ratio) || isinf(ratio)) {
      scale = ratio;
      inv_scale = 1.0f / scale;
    } else {
      const uint32_t ru = __float_as_uint(ratio);
      uint32_t exp_bits = ru & 0x7f800000u;
      if ((ru & 0x007fffffu) != 0u) {
        exp_bits += 0x00800000u;
      }
      scale = __uint_as_float(exp_bits);
      inv_scale = __uint_as_float(0x7f000000u - exp_bits);
    }
    if (lane4 == 0) {
      float vote;
      if constexpr (WeightIsF32) {
        vote = static_cast<const float *>(weights)[row] * score_scale;
      } else {
        const float w =
            bf16_to_f32(static_cast<const uint16_t *>(weights)[row]) *
            score_scale;
        vote = bf16_to_f32(f32_to_bf16_bits(w));
      }
      scales[row] = vote * scale;
    }
  } else {
    const float scale = mx / 448.0f;
    inv_scale = 1.0f / scale;
    if (lane4 == 0) {
      scales[row] = scale;
    }
  }

  const F2 inv2 = F2{inv_scale, inv_scale};
  U32_4 q0, q1;
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const F2 a0 = pk_mul(v[k * 2], inv2);
    const F2 a1 = pk_mul(v[k * 2 + 1], inv2);
    q0[k] = pack_fp8_e4m3fn_x4(a0[0], a0[1], a1[0], a1[1]);
    const F2 b0 = pk_mul(v[8 + k * 2], inv2);
    const F2 b1 = pk_mul(v[8 + k * 2 + 1], inv2);
    q1[k] = pack_fp8_e4m3fn_x4(b0[0], b0[1], b1[0], b1[1]);
  }
  out[row * 8 + lane4 * 2] = q0;
  out[row * 8 + lane4 * 2 + 1] = q1;
}

}  // namespace

extern "C" int launch_hadamard_fp8_quant_d128(
    const void *x,
    const void *weights,
    void *out,
    void *scales,
    int64_t rows,
    int is_query,
    int weight_is_f32,
    float score_scale,
    hipStream_t stream) {
  if (rows <= 0) return 0;
  const int64_t blocks64 = (rows + 63) / 64;
  if (blocks64 > 0x7fffffffLL) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  const dim3 grid(static_cast<unsigned int>(blocks64));
  const dim3 block(256);
  if (is_query) {
    if (weight_is_f32) {
      hadamard_fp8_quant_d128_4t_kernel<true, true><<<grid, block, 0, stream>>>(
          static_cast<const B8 *>(x),
          weights,
          static_cast<U32_4 *>(out),
          static_cast<float *>(scales),
          rows,
          score_scale);
    } else {
      hadamard_fp8_quant_d128_4t_kernel<true, false><<<grid, block, 0, stream>>>(
          static_cast<const B8 *>(x),
          weights,
          static_cast<U32_4 *>(out),
          static_cast<float *>(scales),
          rows,
          score_scale);
    }
  } else {
    hadamard_fp8_quant_d128_4t_kernel<false, false><<<grid, block, 0, stream>>>(
        static_cast<const B8 *>(x),
        nullptr,
        static_cast<U32_4 *>(out),
        static_cast<float *>(scales),
        rows,
        score_scale);
  }
  return static_cast<int>(hipGetLastError());
}
