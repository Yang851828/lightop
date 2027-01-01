// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
//
// Fused 4-token gather + softmax pooling + RMSNorm + direct FP8 E4M3FN store
// HIP kernels for gfx938 (compress_ratio = 2, D in {128, 512}).
//
// Optimized for gfx938:
//   - Hardware __builtin_hcu_cvt_pk_fp8_f32 (bit-exact E4M3FN saturation)
//   - Probability-first softmax (D=512 uses exp2f and a refined reciprocal,
//     D=128 keeps expf and per-term division to preserve baseline rounding)
//   - Paired v_cvt_pk_bf16_f32 and packed F2 (v_pk_add/fma/mul) D=128 FWHT
//   - Vectorized F4 loads for ape & FP32 weights, power-of-2 shift for paged
//     D=128 addressing, and contiguous-input fast path for prefill blocks.

#include <cmath>
#include <cstdint>
#include <hip/hip_runtime.h>

namespace {

using F2 = float __attribute__((ext_vector_type(2)));
using F4 = float __attribute__((ext_vector_type(4)));
using B2 = uint16_t __attribute__((ext_vector_type(2)));
using B8 = uint16_t __attribute__((ext_vector_type(8)));
using U32_2 = uint32_t __attribute__((ext_vector_type(2)));

constexpr float kLog2E = 1.4426950408889634f;

__device__ __forceinline__ float bf16_to_f32(uint16_t v) {
  return __uint_as_float(static_cast<uint32_t>(v) << 16);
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

__device__ __forceinline__ float swizzle_xor4(float v) {
  return __uint_as_float(
      __builtin_amdgcn_ds_swizzle(__float_as_uint(v), 0x101f));
}

__device__ __forceinline__ float fast_exp_nonpos(float d) {
  return __builtin_amdgcn_exp2f(d * kLog2E);
}

__device__ __forceinline__ float fast_rcp_nr(float x) {
  const float r = __builtin_amdgcn_rcpf(x);
  return fmaf(r, fmaf(-x, r, 1.0f), r);
}

__device__ __forceinline__ F4 load_f4_safe(const float *ptr, bool aligned16) {
  if (__builtin_expect(aligned16, 1)) {
    return *reinterpret_cast<const F4 *>(ptr);
  }
  return F4{ptr[0], ptr[1], ptr[2], ptr[3]};
}

__device__ __forceinline__ uint32_t pack_fp8_e4m3fn_x4(float a, float b,
                                                       float c, float d) {
  int32_t res = 0;
  res = __builtin_hcu_cvt_pk_fp8_f32(a, b, res, false);
  res = __builtin_hcu_cvt_pk_fp8_f32(c, d, res, true);
  return static_cast<uint32_t>(res);
}

__device__ __forceinline__ int64_t read_idx(const void *ptr, int is_i64,
                                            int64_t i) {
  return is_i64 ? static_cast<const int64_t *>(ptr)[i]
                : static_cast<int64_t>(static_cast<const int32_t *>(ptr)[i]);
}

// =========================================================================
// D = 512: 1 wave64 per block, 4 blocks per 256-thread workgroup
// =========================================================================
template <bool WeightBF16>
__global__ __launch_bounds__(256) void csa_gather_compress_d512_fp8_kernel(
    const void *__restrict__ block_last_pos,
    const void *__restrict__ block_batch_rows,
    const void *__restrict__ pos_starts,
    const void *__restrict__ input_starts,
    const void *__restrict__ req_slots,
    const uint16_t *__restrict__ inputs,
    const uint16_t *__restrict__ ring,
    const float *__restrict__ ape,
    const void *__restrict__ weight,
    uint8_t *__restrict__ out_fp8,
    const void *__restrict__ dest_rows,
    int num_blocks,
    int nseq,
    int ninput,
    int nslot,
    int64_t cache_rows,
    int64_t r0,
    int64_t r1,
    float eps,
    int i64_mask) {
  const int lane = threadIdx.x & 63;
  const int wave = threadIdx.x >> 6;
  const int64_t blk = static_cast<int64_t>(blockIdx.x) * 4 + wave;
  if (blk >= num_blocks) return;

  const int64_t dest = read_idx(dest_rows, (i64_mask >> 5) & 1, blk);
  if (dest < 0 || dest >= cache_rows) return;
  int64_t batch = read_idx(block_batch_rows, (i64_mask >> 1) & 1, blk);
  if (batch < 0) batch += nseq;
  if (batch < 0 || batch >= nseq) return;
  const int64_t blast = read_idx(block_last_pos, (i64_mask >> 0) & 1, blk);
  const int64_t start = read_idx(pos_starts, (i64_mask >> 2) & 1, batch);
  const int64_t istart = read_idx(input_starts, (i64_mask >> 3) & 1, batch);

  B8 rv[4], rs[4];
  const int col0 = lane * 8;
  const int64_t pos0 = blast - 3;
  const int64_t irow0 = istart + pos0 - start;
  const bool all_in_fast =
      (pos0 >= 0) && (pos0 >= start) && (irow0 >= 0) && (irow0 + 3 < ninput);

  float pooled[8];
  float sq = 0.0f;

  // Load 4x8 ape floats via 128-bit F4 when 16B-aligned, else safe 4B scalar fallback.
  const bool ape_aligned16 = (reinterpret_cast<uintptr_t>(ape) & 15u) == 0;
  const F4 a0l = load_f4_safe(ape + 0 * 512 + col0, ape_aligned16);
  const F4 a0h = load_f4_safe(ape + 0 * 512 + col0 + 4, ape_aligned16);
  const F4 a1l = load_f4_safe(ape + 1 * 512 + col0, ape_aligned16);
  const F4 a1h = load_f4_safe(ape + 1 * 512 + col0 + 4, ape_aligned16);
  const F4 a2l = load_f4_safe(ape + 2 * 512 + col0, ape_aligned16);
  const F4 a2h = load_f4_safe(ape + 2 * 512 + col0 + 4, ape_aligned16);
  const F4 a3l = load_f4_safe(ape + 3 * 512 + col0, ape_aligned16);
  const F4 a3h = load_f4_safe(ape + 3 * 512 + col0 + 4, ape_aligned16);
  const float ap[4][8] = {
      {a0l[0], a0l[1], a0l[2], a0l[3], a0h[0], a0h[1], a0h[2], a0h[3]},
      {a1l[0], a1l[1], a1l[2], a1l[3], a1h[0], a1h[1], a1h[2], a1h[3]},
      {a2l[0], a2l[1], a2l[2], a2l[3], a2h[0], a2h[1], a2h[2], a2h[3]},
      {a3l[0], a3l[1], a3l[2], a3l[3], a3h[0], a3h[1], a3h[2], a3h[3]},
  };

  if (__builtin_expect(all_in_fast, 1)) {
    const uint16_t *p0 = inputs + irow0 * 2048 + col0;
    rv[0] = *reinterpret_cast<const B8 *>(p0);
    rs[0] = *reinterpret_cast<const B8 *>(p0 + 1024);
    rv[1] = *reinterpret_cast<const B8 *>(p0 + 2048);
    rs[1] = *reinterpret_cast<const B8 *>(p0 + 2048 + 1024);
    rv[2] = *reinterpret_cast<const B8 *>(p0 + 4096 + 512);
    rs[2] = *reinterpret_cast<const B8 *>(p0 + 4096 + 1536);
    rv[3] = *reinterpret_cast<const B8 *>(p0 + 6144 + 512);
    rs[3] = *reinterpret_cast<const B8 *>(p0 + 6144 + 1536);

#pragma unroll
    for (int j = 0; j < 8; j += 2) {
      float pr[2];
#pragma unroll
      for (int k = 0; k < 2; ++k) {
        const int idx = j + k;
        const float s0 = bf16_to_f32(rs[0][idx]) + ap[0][idx];
        const float s1 = bf16_to_f32(rs[1][idx]) + ap[1][idx];
        const float s2 = bf16_to_f32(rs[2][idx]) + ap[2][idx];
        const float s3 = bf16_to_f32(rs[3][idx]) + ap[3][idx];
        const float mx = fmaxf(fmaxf(s0, s1), fmaxf(s2, s3));
        const float e0 = fast_exp_nonpos(s0 - mx);
        const float e1 = fast_exp_nonpos(s1 - mx);
        const float e2 = fast_exp_nonpos(s2 - mx);
        const float e3 = fast_exp_nonpos(s3 - mx);
        const float inv_e = fast_rcp_nr(e0 + e1 + e2 + e3);
        pr[k] = bf16_to_f32(rv[0][idx]) * (e0 * inv_e) +
                bf16_to_f32(rv[1][idx]) * (e1 * inv_e) +
                bf16_to_f32(rv[2][idx]) * (e2 * inv_e) +
                bf16_to_f32(rv[3][idx]) * (e3 * inv_e);
      }
      const B2 pk = pack_bf16(pr[0], pr[1]);
      const float p0f = bf16_to_f32(pk[0]);
      const float p1f = bf16_to_f32(pk[1]);
      pooled[j] = p0f;
      pooled[j + 1] = p1f;
      sq += p0f * p0f; sq += p1f * p1f;
    }
  } else {
    int64_t slot = read_idx(req_slots, (i64_mask >> 4) & 1, batch);
    if (slot < 0) slot = 0;
    if (slot > nslot) slot = nslot;
    bool vld[4];
#pragma unroll
    for (int t = 0; t < 4; ++t) {
      const int64_t pos = blast - (3 - t);
      vld[t] = (pos >= 0);
      const int64_t safe = pos < 0 ? 0 : pos;
      const bool use_in = (safe >= start);
      const int half = (t < 2) ? 0 : 512;
      const uint16_t *base_ptr;
      if (use_in) {
        int64_t irow = istart + safe - start;
        if (irow < 0) irow = 0;
        if (irow >= ninput) irow = ninput - 1;
        base_ptr = inputs + irow * 2048 + half + col0;
      } else {
        int64_t rrow = slot * 3 + (safe % 3);
        const int64_t max_rrow = static_cast<int64_t>(nslot) * 3 - 1;
        if (rrow > max_rrow) rrow = max_rrow;
        base_ptr = ring + (rrow / 3) * r0 + (rrow % 3) * r1 + half + col0;
      }
      rv[t] = *reinterpret_cast<const B8 *>(base_ptr);
      rs[t] = *reinterpret_cast<const B8 *>(base_ptr + 1024);
    }

#pragma unroll
    for (int j = 0; j < 8; j += 2) {
      float pr[2];
#pragma unroll
      for (int k = 0; k < 2; ++k) {
        const int idx = j + k;
        const float s0 = vld[0] ? (bf16_to_f32(rs[0][idx]) + ap[0][idx]) : -INFINITY;
        const float s1 = vld[1] ? (bf16_to_f32(rs[1][idx]) + ap[1][idx]) : -INFINITY;
        const float s2 = vld[2] ? (bf16_to_f32(rs[2][idx]) + ap[2][idx]) : -INFINITY;
        const float s3 = vld[3] ? (bf16_to_f32(rs[3][idx]) + ap[3][idx]) : -INFINITY;
        const float mx = fmaxf(fmaxf(s0, s1), fmaxf(s2, s3));
        const float e0 = vld[0] ? fast_exp_nonpos(s0 - mx) : 0.0f;
        const float e1 = vld[1] ? fast_exp_nonpos(s1 - mx) : 0.0f;
        const float e2 = vld[2] ? fast_exp_nonpos(s2 - mx) : 0.0f;
        const float e3 = vld[3] ? fast_exp_nonpos(s3 - mx) : 0.0f;
        const float inv_e = fast_rcp_nr(e0 + e1 + e2 + e3);
        const float v0 = bf16_to_f32(rv[0][idx]) * (vld[0] ? 1.0f : 0.0f);
        const float v1 = bf16_to_f32(rv[1][idx]) * (vld[1] ? 1.0f : 0.0f);
        const float v2 = bf16_to_f32(rv[2][idx]) * (vld[2] ? 1.0f : 0.0f);
        const float v3 = bf16_to_f32(rv[3][idx]) * (vld[3] ? 1.0f : 0.0f);
        pr[k] = v0 * (e0 * inv_e) + v1 * (e1 * inv_e) +
                v2 * (e2 * inv_e) + v3 * (e3 * inv_e);
      }
      const B2 pk = pack_bf16(pr[0], pr[1]);
      const float p0f = bf16_to_f32(pk[0]);
      const float p1f = bf16_to_f32(pk[1]);
      pooled[j] = p0f;
      pooled[j + 1] = p1f;
      sq += p0f * p0f; sq += p1f * p1f;
    }
  }

  sq += dpp_b32<0xb1>(sq);
  sq += dpp_b32<0x4e>(sq);
  sq += dpp_b32<0x124>(sq);
  sq += dpp_b32<0x128>(sq);
  sq += __shfl_xor(sq, 16, 64);
  sq += __shfl_xor(sq, 32, 64);
  const float rstd = rsqrtf(sq * (1.0f / 512.0f) + eps);

  float nf[8];
  if constexpr (WeightBF16) {
    const B8 wb = reinterpret_cast<const B8 *>(weight)[lane];
#pragma unroll
    for (int j = 0; j < 8; j += 2) {
      const B2 pk = pack_bf16(pooled[j] * rstd * bf16_to_f32(wb[j]),
                              pooled[j + 1] * rstd * bf16_to_f32(wb[j + 1]));
      nf[j] = bf16_to_f32(pk[0]);
      nf[j + 1] = bf16_to_f32(pk[1]);
    }
  } else {
    const F4 wl = *reinterpret_cast<const F4 *>(static_cast<const float *>(weight) + col0);
    const F4 wh = *reinterpret_cast<const F4 *>(static_cast<const float *>(weight) + col0 + 4);
    const float wv[8] = {wl[0], wl[1], wl[2], wl[3], wh[0], wh[1], wh[2], wh[3]};
#pragma unroll
    for (int j = 0; j < 8; j += 2) {
      const B2 pk = pack_bf16(pooled[j] * rstd * wv[j],
                              pooled[j + 1] * rstd * wv[j + 1]);
      nf[j] = bf16_to_f32(pk[0]);
      nf[j + 1] = bf16_to_f32(pk[1]);
    }
  }
  U32_2 q;
  q[0] = pack_fp8_e4m3fn_x4(nf[0], nf[1], nf[2], nf[3]);
  q[1] = pack_fp8_e4m3fn_x4(nf[4], nf[5], nf[6], nf[7]);
  reinterpret_cast<U32_2 *>(out_fp8 + dest * 512)[lane] = q;
}

// =========================================================================
// D = 128: 16 lanes per block, 16 blocks per 256-thread workgroup
// =========================================================================
template <bool WeightBF16>
__global__ __launch_bounds__(256) void csa_gather_compress_d128_fp8_kernel(
    const void *__restrict__ block_last_pos,
    const void *__restrict__ block_batch_rows,
    const void *__restrict__ pos_starts,
    const void *__restrict__ input_starts,
    const void *__restrict__ req_slots,
    const uint16_t *__restrict__ inputs,
    const uint16_t *__restrict__ ring,
    const float *__restrict__ ape,
    const void *__restrict__ weight,
    uint8_t *__restrict__ out_pages_u8,
    const void *__restrict__ dest_rows,
    int num_blocks,
    int nseq,
    int ninput,
    int nslot,
    int64_t cache_rows,
    int64_t r0,
    int64_t r1,
    int page_shift,
    float eps,
    int i64_mask) {
  const int lane16 = threadIdx.x & 15;
  const int blk_in_wg = threadIdx.x >> 4;
  const int64_t blk = static_cast<int64_t>(blockIdx.x) * 16 + blk_in_wg;
  if (blk >= num_blocks) return;

  const int64_t dest = read_idx(dest_rows, (i64_mask >> 5) & 1, blk);
  if (dest < 0 || dest >= cache_rows) return;
  int64_t batch = read_idx(block_batch_rows, (i64_mask >> 1) & 1, blk);
  if (batch < 0) batch += nseq;
  if (batch < 0 || batch >= nseq) return;
  const int64_t blast = read_idx(block_last_pos, (i64_mask >> 0) & 1, blk);
  const int64_t start = read_idx(pos_starts, (i64_mask >> 2) & 1, batch);
  const int64_t istart = read_idx(input_starts, (i64_mask >> 3) & 1, batch);

  B8 rv[4], rs[4];
  const int col0 = lane16 * 8;
  const int64_t pos0 = blast - 3;
  const int64_t irow0 = istart + pos0 - start;
  const bool all_in_fast =
      (pos0 >= 0) && (pos0 >= start) && (irow0 >= 0) && (irow0 + 3 < ninput);

  const bool ape_aligned16 = (reinterpret_cast<uintptr_t>(ape) & 15u) == 0;
  const F4 a0l = load_f4_safe(ape + 0 * 128 + col0, ape_aligned16);
  const F4 a0h = load_f4_safe(ape + 0 * 128 + col0 + 4, ape_aligned16);
  const F4 a1l = load_f4_safe(ape + 1 * 128 + col0, ape_aligned16);
  const F4 a1h = load_f4_safe(ape + 1 * 128 + col0 + 4, ape_aligned16);
  const F4 a2l = load_f4_safe(ape + 2 * 128 + col0, ape_aligned16);
  const F4 a2h = load_f4_safe(ape + 2 * 128 + col0 + 4, ape_aligned16);
  const F4 a3l = load_f4_safe(ape + 3 * 128 + col0, ape_aligned16);
  const F4 a3h = load_f4_safe(ape + 3 * 128 + col0 + 4, ape_aligned16);
  const float ap[4][8] = {
      {a0l[0], a0l[1], a0l[2], a0l[3], a0h[0], a0h[1], a0h[2], a0h[3]},
      {a1l[0], a1l[1], a1l[2], a1l[3], a1h[0], a1h[1], a1h[2], a1h[3]},
      {a2l[0], a2l[1], a2l[2], a2l[3], a2h[0], a2h[1], a2h[2], a2h[3]},
      {a3l[0], a3l[1], a3l[2], a3l[3], a3h[0], a3h[1], a3h[2], a3h[3]},
  };

  float vf[8];
  float sq = 0.0f;

  if (__builtin_expect(all_in_fast, 1)) {
    const uint16_t *p0 = inputs + irow0 * 512 + col0;
    rv[0] = *reinterpret_cast<const B8 *>(p0);
    rs[0] = *reinterpret_cast<const B8 *>(p0 + 256);
    rv[1] = *reinterpret_cast<const B8 *>(p0 + 512);
    rs[1] = *reinterpret_cast<const B8 *>(p0 + 512 + 256);
    rv[2] = *reinterpret_cast<const B8 *>(p0 + 1024 + 128);
    rs[2] = *reinterpret_cast<const B8 *>(p0 + 1024 + 384);
    rv[3] = *reinterpret_cast<const B8 *>(p0 + 1536 + 128);
    rs[3] = *reinterpret_cast<const B8 *>(p0 + 1536 + 384);

#pragma unroll
    for (int j = 0; j < 8; j += 2) {
      float pr[2];
#pragma unroll
      for (int k = 0; k < 2; ++k) {
        const int idx = j + k;
        const float s0 = bf16_to_f32(rs[0][idx]) + ap[0][idx];
        const float s1 = bf16_to_f32(rs[1][idx]) + ap[1][idx];
        const float s2 = bf16_to_f32(rs[2][idx]) + ap[2][idx];
        const float s3 = bf16_to_f32(rs[3][idx]) + ap[3][idx];
        const float mx = fmaxf(fmaxf(s0, s1), fmaxf(s2, s3));
        const float e0 = expf(s0 - mx);
        const float e1 = expf(s1 - mx);
        const float e2 = expf(s2 - mx);
        const float e3 = expf(s3 - mx);
        const float sum_e = e0 + e1 + e2 + e3;
        pr[k] = bf16_to_f32(rv[0][idx]) * (e0 / sum_e) +
                bf16_to_f32(rv[1][idx]) * (e1 / sum_e) +
                bf16_to_f32(rv[2][idx]) * (e2 / sum_e) +
                bf16_to_f32(rv[3][idx]) * (e3 / sum_e);
      }
      const B2 pk = pack_bf16(pr[0], pr[1]);
      const float p0f = bf16_to_f32(pk[0]);
      const float p1f = bf16_to_f32(pk[1]);
      vf[j] = p0f;
      vf[j + 1] = p1f;
      sq += p0f * p0f; sq += p1f * p1f;
    }
  } else {
    int64_t slot = read_idx(req_slots, (i64_mask >> 4) & 1, batch);
    if (slot < 0) slot = 0;
    if (slot > nslot) slot = nslot;
    bool vld[4];
#pragma unroll
    for (int t = 0; t < 4; ++t) {
      const int64_t pos = blast - (3 - t);
      vld[t] = (pos >= 0);
      const int64_t safe = pos < 0 ? 0 : pos;
      const bool use_in = (safe >= start);
      const int half = (t < 2) ? 0 : 128;
      const uint16_t *base_ptr;
      if (use_in) {
        int64_t irow = istart + safe - start;
        if (irow < 0) irow = 0;
        if (irow >= ninput) irow = ninput - 1;
        base_ptr = inputs + irow * 512 + half + col0;
      } else {
        int64_t rrow = slot * 3 + (safe % 3);
        const int64_t max_rrow = static_cast<int64_t>(nslot) * 3 - 1;
        if (rrow > max_rrow) rrow = max_rrow;
        base_ptr = ring + (rrow / 3) * r0 + (rrow % 3) * r1 + half + col0;
      }
      rv[t] = *reinterpret_cast<const B8 *>(base_ptr);
      rs[t] = *reinterpret_cast<const B8 *>(base_ptr + 256);
    }

#pragma unroll
    for (int j = 0; j < 8; j += 2) {
      float pr[2];
#pragma unroll
      for (int k = 0; k < 2; ++k) {
        const int idx = j + k;
        const float s0 = vld[0] ? (bf16_to_f32(rs[0][idx]) + ap[0][idx]) : -INFINITY;
        const float s1 = vld[1] ? (bf16_to_f32(rs[1][idx]) + ap[1][idx]) : -INFINITY;
        const float s2 = vld[2] ? (bf16_to_f32(rs[2][idx]) + ap[2][idx]) : -INFINITY;
        const float s3 = vld[3] ? (bf16_to_f32(rs[3][idx]) + ap[3][idx]) : -INFINITY;
        const float mx = fmaxf(fmaxf(s0, s1), fmaxf(s2, s3));
        const float e0 = vld[0] ? expf(s0 - mx) : 0.0f;
        const float e1 = vld[1] ? expf(s1 - mx) : 0.0f;
        const float e2 = vld[2] ? expf(s2 - mx) : 0.0f;
        const float e3 = vld[3] ? expf(s3 - mx) : 0.0f;
        const float sum_e = e0 + e1 + e2 + e3;
        const float v0 = bf16_to_f32(rv[0][idx]) * (vld[0] ? 1.0f : 0.0f);
        const float v1 = bf16_to_f32(rv[1][idx]) * (vld[1] ? 1.0f : 0.0f);
        const float v2 = bf16_to_f32(rv[2][idx]) * (vld[2] ? 1.0f : 0.0f);
        const float v3 = bf16_to_f32(rv[3][idx]) * (vld[3] ? 1.0f : 0.0f);
        pr[k] = v0 * (e0 / sum_e) + v1 * (e1 / sum_e) +
                v2 * (e2 / sum_e) + v3 * (e3 / sum_e);
      }
      const B2 pk = pack_bf16(pr[0], pr[1]);
      const float p0f = bf16_to_f32(pk[0]);
      const float p1f = bf16_to_f32(pk[1]);
      vf[j] = p0f;
      vf[j + 1] = p1f;
      sq += p0f * p0f; sq += p1f * p1f;
    }
  }

  sq += dpp_b32<0xb1>(sq);
  sq += dpp_b32<0x4e>(sq);
  sq += dpp_b32<0x124>(sq);
  sq += dpp_b32<0x128>(sq);
  const float rstd = rsqrtf(sq * (1.0f / 128.0f) + eps);

  // RMSNorm -> BF16 -> Stage 0 of FWHT (fused into packed F2[4])
  F2 v[4];
  if constexpr (WeightBF16) {
    const B8 wb = reinterpret_cast<const B8 *>(weight)[lane16];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const B2 p = pack_bf16(vf[j * 2] * rstd * bf16_to_f32(wb[j * 2]),
                             vf[j * 2 + 1] * rstd * bf16_to_f32(wb[j * 2 + 1]));
      const float x0 = bf16_to_f32(p[0]);
      const float x1 = bf16_to_f32(p[1]);
      v[j] = F2{x0 + x1, x0 - x1};
    }
  } else {
    const F4 wl = *reinterpret_cast<const F4 *>(static_cast<const float *>(weight) + col0);
    const F4 wh = *reinterpret_cast<const F4 *>(static_cast<const float *>(weight) + col0 + 4);
    const float wv[8] = {wl[0], wl[1], wl[2], wl[3], wh[0], wh[1], wh[2], wh[3]};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const B2 p = pack_bf16(vf[j * 2] * rstd * wv[j * 2],
                             vf[j * 2 + 1] * rstd * wv[j * 2 + 1]);
      const float x0 = bf16_to_f32(p[0]);
      const float x1 = bf16_to_f32(p[1]);
      v[j] = F2{x0 + x1, x0 - x1};
    }
  }

  // Stage 1 (step = 2)
  {
    const F2 a0 = pk_add(v[0], v[1]), b0 = pk_sub(v[0], v[1]);
    const F2 a1 = pk_add(v[2], v[3]), b1 = pk_sub(v[2], v[3]);
    v[0] = a0; v[1] = b0; v[2] = a1; v[3] = b1;
  }
  // Stage 2 (step = 4)
  {
    const F2 a0 = pk_add(v[0], v[2]), b0 = pk_sub(v[0], v[2]);
    const F2 a1 = pk_add(v[1], v[3]), b1 = pk_sub(v[1], v[3]);
    v[0] = a0; v[2] = b0; v[1] = a1; v[3] = b1;
  }
  // Stage 3..6 across 16 lanes
  {
    const bool lo = (lane16 & 1) == 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const F2 o = F2{dpp_b32<0xb1>(v[i][0]), dpp_b32<0xb1>(v[i][1])};
      v[i] = lo ? pk_add(v[i], o) : pk_sub(o, v[i]);
    }
  }
  {
    const bool lo = (lane16 & 2) == 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const F2 o = F2{dpp_b32<0x4e>(v[i][0]), dpp_b32<0x4e>(v[i][1])};
      v[i] = lo ? pk_add(v[i], o) : pk_sub(o, v[i]);
    }
  }
  {
    const bool lo = (lane16 & 4) == 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const F2 o = F2{swizzle_xor4(v[i][0]), swizzle_xor4(v[i][1])};
      v[i] = lo ? pk_add(v[i], o) : pk_sub(o, v[i]);
    }
  }
  {
    const bool lo = (lane16 & 8) == 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const F2 o = F2{dpp_b32<0x128>(v[i][0]), dpp_b32<0x128>(v[i][1])};
      v[i] = lo ? pk_add(v[i], o) : pk_sub(o, v[i]);
    }
  }

  constexpr F2 kInvSqrt128_2 = F2{0.08838834764831845f, 0.08838834764831845f};
  int peak = 0;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const F2 sc = pk_mul(v[i], kInvSqrt128_2);
    const B2 p = pack_bf16(sc[0], sc[1]);
    v[i] = F2{bf16_to_f32(p[0]), bf16_to_f32(p[1])};
    peak = max(peak, static_cast<int>(p[0] & 0x7fffu));
    peak = max(peak, static_cast<int>(p[1] & 0x7fffu));
  }
  peak = max(peak, __builtin_amdgcn_mov_dpp(peak, 0xb1, 15, 15, true));
  peak = max(peak, __builtin_amdgcn_mov_dpp(peak, 0x4e, 15, 15, true));
  peak = max(peak, __builtin_amdgcn_mov_dpp(peak, 0x124, 15, 15, true));
  peak = max(peak, __builtin_amdgcn_mov_dpp(peak, 0x128, 15, 15, true));

  const float mx = (peak > 0x7f80)
                       ? __uint_as_float(0x7fc00000u)
                       : fmaxf(bf16_to_f32(static_cast<uint16_t>(peak)), 1.0e-4f);
  const float scale = mx / 448.0f;
  const float inv_s = 1.0f / scale;
  const F2 inv2 = F2{inv_s, inv_s};
  const F2 s0 = pk_mul(v[0], inv2);
  const F2 s1 = pk_mul(v[1], inv2);
  const F2 s2 = pk_mul(v[2], inv2);
  const F2 s3 = pk_mul(v[3], inv2);
  U32_2 q;
  q[0] = pack_fp8_e4m3fn_x4(s0[0], s0[1], s1[0], s1[1]);
  q[1] = pack_fp8_e4m3fn_x4(s2[0], s2[1], s3[0], s3[1]);

  const int64_t page = dest >> page_shift;
  const int64_t pslot = dest & ((1LL << page_shift) - 1);
  const int64_t page_size = 1LL << page_shift;
  uint8_t *key_dst =
      out_pages_u8 + page * (132LL * page_size) + pslot * 128;
  reinterpret_cast<U32_2 *>(key_dst)[lane16] = q;
  if (lane16 == 0) {
    float *sc_dst = reinterpret_cast<float *>(out_pages_u8) +
                    page * (33LL * page_size) + (page_size * 32) + pslot;
    *sc_dst = scale;
  }
}

}  // namespace

extern "C" int launch_csa_gather_compress_fp8(
    const void *block_last_pos,
    const void *block_batch_rows,
    const void *pos_starts,
    const void *input_starts,
    const void *req_slots,
    const void *inputs,
    const void *ring,
    const void *ape,
    const void *weight,
    void *cache,
    const void *dest_rows,
    int num_blocks,
    int head_dim,
    int nseq,
    int ninput,
    int nslot,
    int64_t cache_rows,
    int64_t r0,
    int64_t r1,
    int page_size,
    float eps,
    int weight_is_bf16,
    int i64_mask,
    hipStream_t stream) {
  if (num_blocks <= 0) return 0;
  if (cache_rows <= 0 || nseq <= 0 || ninput <= 0 || nslot <= 0) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  if (head_dim == 512) {
    const unsigned blocks =
        static_cast<unsigned>((static_cast<int64_t>(num_blocks) + 3) / 4);
    if (weight_is_bf16) {
      csa_gather_compress_d512_fp8_kernel<true><<<blocks, 256, 0, stream>>>(
          block_last_pos, block_batch_rows, pos_starts, input_starts, req_slots,
          static_cast<const uint16_t *>(inputs),
          static_cast<const uint16_t *>(ring), static_cast<const float *>(ape),
          weight, static_cast<uint8_t *>(cache), dest_rows, num_blocks, nseq,
          ninput, nslot, cache_rows, r0, r1, eps, i64_mask);
    } else {
      csa_gather_compress_d512_fp8_kernel<false><<<blocks, 256, 0, stream>>>(
          block_last_pos, block_batch_rows, pos_starts, input_starts, req_slots,
          static_cast<const uint16_t *>(inputs),
          static_cast<const uint16_t *>(ring), static_cast<const float *>(ape),
          weight, static_cast<uint8_t *>(cache), dest_rows, num_blocks, nseq,
          ninput, nslot, cache_rows, r0, r1, eps, i64_mask);
    }
    return static_cast<int>(hipGetLastError());
  }
  if (head_dim == 128) {
    if (page_size != 32 && page_size != 64) {
      return static_cast<int>(hipErrorInvalidValue);
    }
    const int page_shift = (page_size == 32) ? 5 : 6;
    const unsigned blocks =
        static_cast<unsigned>((static_cast<int64_t>(num_blocks) + 15) / 16);
    if (weight_is_bf16) {
      csa_gather_compress_d128_fp8_kernel<true><<<blocks, 256, 0, stream>>>(
          block_last_pos, block_batch_rows, pos_starts, input_starts, req_slots,
          static_cast<const uint16_t *>(inputs),
          static_cast<const uint16_t *>(ring), static_cast<const float *>(ape),
          weight, static_cast<uint8_t *>(cache), dest_rows, num_blocks, nseq,
          ninput, nslot, cache_rows, r0, r1, page_shift, eps, i64_mask);
    } else {
      csa_gather_compress_d128_fp8_kernel<false><<<blocks, 256, 0, stream>>>(
          block_last_pos, block_batch_rows, pos_starts, input_starts, req_slots,
          static_cast<const uint16_t *>(inputs),
          static_cast<const uint16_t *>(ring), static_cast<const float *>(ape),
          weight, static_cast<uint8_t *>(cache), dest_rows, num_blocks, nseq,
          ninput, nslot, cache_rows, r0, r1, page_shift, eps, i64_mask);
    }
    return static_cast<int>(hipGetLastError());
  }
  return static_cast<int>(hipErrorInvalidValue);
}
