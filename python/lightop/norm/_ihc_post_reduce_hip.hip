// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
//
// Tree-reduction HIP kernels for 4-stream iHC residual write-back combined
// with the 8-gate projection and squared-norm split reductions on gfx938
// (D=7168, Width=4*7168=28672, Splits=28 of 1024 columns each).
//
// Dispatch:
//   - rows <  48: 256-thread (4-wave64) kernel with R=2 rows/block for optimal
//                 small-batch / HIP Graph latency hiding.
//   - rows >= 48: 128-thread (2-wave64) kernel with 5 DPP adds/wave and
//                 R=2/4/8 rows/block (>=48 / >=128 / >=512) for peak throughput.
// Both paths produce the exact same FP32 reduction tree as the 1024-column
// split Triton reference.

#include <cmath>
#include <cstdint>
#include <hip/hip_runtime.h>

namespace {
constexpr int kHiddenDim = 7168;
constexpr int kSplits = 28;
constexpr int kSplitsPerStream = 7;

using B2 = uint16_t __attribute__((ext_vector_type(2)));
using B4 = uint16_t __attribute__((ext_vector_type(4)));
using F4 = float __attribute__((ext_vector_type(4)));
using U4 = uint32_t __attribute__((ext_vector_type(4)));

__device__ __forceinline__ float fp(uint16_t v) {
  return __uint_as_float(static_cast<unsigned>(v) << 16);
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

__device__ __noinline__ uint32_t soften_50000_cold_u32(uint32_t u) {
  return pack_u32(50000.f * tanhf(fp_lo(u) / 50000.f),
                  50000.f * tanhf(fp_hi(u) / 50000.f));
}

__device__ __forceinline__ uint32_t maybe_soften_50000_u32(uint32_t u) {
  const uint32_t m = u & 0x7fff7fffu;
  // Exact packed threshold check: 0x4500 + 0x3aff = 0x7fff, 0x7fff + 0x3aff = 0xbafe < 0x10000.
  if (__builtin_expect(((m + 0x3aff3affu) & 0x80008000u) != 0u, 0)) {
    return soften_50000_cold_u32(u);
  }
  return u;
}

__device__ __forceinline__ U4 maybe_soften_50000_u4(U4 o) {
  const uint32_t ov = (((o[0] & 0x7fff7fffu) + 0x3aff3affu) |
                       ((o[1] & 0x7fff7fffu) + 0x3aff3affu) |
                       ((o[2] & 0x7fff7fffu) + 0x3aff3affu) |
                       ((o[3] & 0x7fff7fffu) + 0x3aff3affu)) &
                      0x80008000u;
  if (__builtin_expect(ov != 0u, 0)) {
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      o[k] = maybe_soften_50000_u32(o[k]);
    }
  }
  return o;
}

__device__ __forceinline__ uint32_t soften_generic_u32(uint32_t u, float limit) {
  return pack_u32(limit * tanhf(fp_lo(u) / limit),
                  limit * tanhf(fp_hi(u) / limit));
}

__device__ __forceinline__ B2 pack(float a, float b) {
  unsigned v;
  asm("v_cvt_pk_bf16_f32 %0, %1, %2" : "=v"(v) : "v"(a), "v"(b));
  return __builtin_bit_cast(B2, v);
}

// Tested across all finite BF16 inputs for limit=50000. For |x| <= 2048 the
// soft cap rounds back to the input; outside that interval evaluate tanhf.
__device__ __forceinline__ B2 soften_50000(B2 b) {
  if (((b[0] & 0x7fff) > 0x4500) || ((b[1] & 0x7fff) > 0x4500)) {
    return pack(50000.f * tanhf(fp(b[0]) / 50000.f),
                50000.f * tanhf(fp(b[1]) / 50000.f));
  }
  return b;
}

__device__ __forceinline__ B2 soften_generic(B2 b, float limit) {
  return pack(limit * tanhf(fp(b[0]) / limit),
              limit * tanhf(fp(b[1]) / limit));
}

template <int C>
__device__ __forceinline__ float dpp_add(float v) {
  return v + __uint_as_float(
                 __builtin_amdgcn_update_dpp(0, __float_as_uint(v), C, 15, 15,
                                             true));
}

// 256-thread reference wave64 reduction summing four 16-lane rows then halves.
__device__ __forceinline__ float wave_sum_256(float v) {
  v += __uint_as_float(
      __builtin_amdgcn_update_dpp(0, __float_as_uint(v), 280, 15, 15, true));
  v += __uint_as_float(
      __builtin_amdgcn_update_dpp(0, __float_as_uint(v), 276, 15, 15, true));
  v += __uint_as_float(
      __builtin_amdgcn_update_dpp(0, __float_as_uint(v), 274, 15, 15, true));
  v += __uint_as_float(
      __builtin_amdgcn_update_dpp(0, __float_as_uint(v), 273, 15, 15, true));
  v += __uint_as_float(
      __builtin_amdgcn_update_dpp(0, __float_as_uint(v), 322, 10, 15, true));
  return v + __uint_as_float(
                 __builtin_amdgcn_update_dpp(0, __float_as_uint(v), 323, 15, 15,
                                             true));
}

// 256-thread (four wave64s) small-batch kernel (rows < 48, R=2 rows/block).
template <bool Shared, int CapMode>
__global__ __launch_bounds__(256) void ihc_post_reduce_256t_kernel(
    const B4 *__restrict__ hidden, const B4 *__restrict__ residual,
    const float *__restrict__ post, const F4 *__restrict__ weight,
    const B4 *__restrict__ shared, B4 *__restrict__ updated,
    float *__restrict__ partial, float *__restrict__ squares, int rows,
    float alpha, float soft_clamp_limit) {
  const int t = threadIdx.x;
  const int split = blockIdx.x;
  const int first = blockIdx.y * 2;
  const int off = split * 256 + t;
  const int h = (split % kSplitsPerStream) * 256 + t;
  __shared__ float sums[2][9][4];

  F4 w[8];
#pragma unroll
  for (int g = 0; g < 8; ++g) {
    w[g] = weight[g * kHiddenDim + off];
  }
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const int row = min(first + i, rows - 1);
    B4 x = hidden[row * (kHiddenDim / 4) + h];
    B4 v = residual[row * kHiddenDim + off];
    B4 other;
    if constexpr (Shared) {
      other = shared[row * (kHiddenDim / 4) + h];
    }
    const float pk = post[4 * row + split / kSplitsPerStream];
    F4 a;
#pragma unroll
    for (int j = 0; j < 4; j += 2) {
      B2 u = {x[j], x[j + 1]};
      if constexpr (Shared) {
        u = pack(fp(other[j]) + alpha * fp(u[0]),
                 fp(other[j + 1]) + alpha * fp(u[1]));
      }
      B2 b = pack(fp(v[j]) + pk * fp(u[0]), fp(v[j + 1]) + pk * fp(u[1]));
      if constexpr (CapMode == 1) {
        b = soften_50000(b);
      } else if constexpr (CapMode == 2) {
        b = soften_generic(b, soft_clamp_limit);
      }
      v[j] = b[0];
      v[j + 1] = b[1];
      a[j] = fp(b[0]);
      a[j + 1] = fp(b[1]);
    }
    if (first + i < rows) {
      updated[row * kHiddenDim + off] = v;
    }
#pragma unroll
    for (int g = 0; g < 9; ++g) {
      F4 z = a * (g == 8 ? a : w[g]);
      float s = wave_sum_256((z[0] + z[2]) + (z[1] + z[3]));
      if ((t & 63) == 63) {
        sums[i][g][t / 64] = s;
      }
    }
  }
  __syncthreads();
  const int g = t % 16;
  const int i = t / 16;
  if (t < 32 && g < 9 && first + i < rows) {
    const float *p = sums[i][g];
    const float s = ((p[0] + p[1]) + p[2]) + p[3];
    const int dest = (first + i) * kSplits + split;
    if (g == 8) {
      squares[dest] = s;
    } else {
      partial[dest * 8 + g] = s;
    }
  }
}

// 128 threads (two wave64s) process R rows of one 1024-column split.
//
// Reference reduction tree (256 virtual lanes per split, 4 elements per lane):
//   - per-lane local sum: (z0 + z2) + (z1 + z3)
//   - per 16-lane virtual row: XOR strides 8, 4, 2, 1
//   - per 64-lane virtual warp: (R3 + R2) + (R1 + R0)
//   - across 4 virtual warps: ((p0 + p1) + p2) + p3
//
// Each thread owns the level-8 pair {lo, lo + 8} of one 16-lane virtual row
// (8 elements), turning stride 8 into a register add and leaving 5 DPP adds
// per wave. Only p=1 (lane 31) and p=3 (lane 63) hold a full 4-row virtual-warp
// sum and write to sums[i][w][g].
template <bool Shared, int CapMode, int R>
__global__ __launch_bounds__(128) void ihc_post_reduce_128t_kernel(
    const B4 *__restrict__ hidden, const B4 *__restrict__ residual,
    const float *__restrict__ post, const F4 *__restrict__ weight,
    const B4 *__restrict__ shared, B4 *__restrict__ updated,
    float *__restrict__ partial, float *__restrict__ squares, int rows,
    float alpha, float soft_clamp_limit) {
  const int t = threadIdx.x;
  const int split = blockIdx.x;
  const int first = blockIdx.y * R;
  const int wave = t >> 6, lane = t & 63;
  const int p = lane >> 4, half = (lane >> 3) & 1, q = lane & 7;
  const int w = wave * 2 + (p >> 1);
  const int r = (p & 1) * 2 + half;
  const int lo_v = 64 * w + 16 * r + q;
  const int roff = split * 256 + lo_v;
  const int hoff = (split % kSplitsPerStream) * 256 + lo_v;
  __shared__ float sums[R][4][9];

  float af[R][8];
#pragma unroll
  for (int i = 0; i < R; ++i) {
    const int row = min(first + i, rows - 1);
    const float pk = post[4 * row + split / kSplitsPerStream];
#pragma unroll
    for (int c = 0; c < 2; ++c) {
      B4 x = hidden[row * (kHiddenDim / 4) + hoff + 8 * c];
      B4 v = residual[row * kHiddenDim + roff + 8 * c];
      B4 other;
      if constexpr (Shared) {
        other = shared[row * (kHiddenDim / 4) + hoff + 8 * c];
      }
#pragma unroll
      for (int e = 0; e < 4; e += 2) {
        B2 u = {x[e], x[e + 1]};
        if constexpr (Shared) {
          u = pack(fp(other[e]) + alpha * fp(u[0]),
                   fp(other[e + 1]) + alpha * fp(u[1]));
        }
        B2 b = pack(fp(v[e]) + pk * fp(u[0]), fp(v[e + 1]) + pk * fp(u[1]));
        if constexpr (CapMode == 1) {
          b = soften_50000(b);
        } else if constexpr (CapMode == 2) {
          b = soften_generic(b, soft_clamp_limit);
        }
        v[e] = b[0];
        v[e + 1] = b[1];
        af[i][4 * c + e] = fp(b[0]);
        af[i][4 * c + e + 1] = fp(b[1]);
      }
      if (first + i < rows) {
        updated[row * kHiddenDim + roff + 8 * c] = v;
      }
    }
  }

  // Only p=1 (lane 31) and p=3 (lane 63) hold a full 4-row virtual-warp sum.
  const bool lane_out = (q == 7 && half == 1 && (p & 1));
#pragma unroll
  for (int g = 0; g < 9; ++g) {
    F4 wl, wh;
    if (g < 8) {
      wl = weight[g * kHiddenDim + roff];
      wh = weight[g * kHiddenDim + roff + 8];
    }
#pragma unroll
    for (int i = 0; i < R; ++i) {
      F4 al = {af[i][0], af[i][1], af[i][2], af[i][3]};
      F4 ah = {af[i][4], af[i][5], af[i][6], af[i][7]};
      F4 wwl = (g < 8) ? wl : al;
      F4 wwh = (g < 8) ? wh : ah;
      F4 zl = al * wwl, zh = ah * wwh;
      float sl = (zl[0] + zl[2]) + (zl[1] + zl[3]);
      float sh = (zh[0] + zh[2]) + (zh[1] + zh[3]);
      float v = sh + sl;   // stride 8: a_o = s_o + s_{o-8}
      v = dpp_add<276>(v); // stride 4
      v = dpp_add<274>(v); // stride 2
      v = dpp_add<273>(v); // stride 1
      v = dpp_add<280>(v); // row_shr:8  -> R_odd + R_even
      v = dpp_add<322>(v); // bcast:15   -> (R3 + R2) + (R1 + R0)
      if (lane_out) {
        sums[i][w][g] = v;
      }
    }
  }
  __syncthreads();
  for (int idx = t; idx < 9 * R; idx += 128) {
    const int g = idx % 9;
    const int i = idx / 9;
    if (first + i < rows) {
      const float s =
          ((sums[i][0][g] + sums[i][1][g]) + sums[i][2][g]) + sums[i][3][g];
      const int dest = (first + i) * kSplits + split;
      if (g == 8) {
        squares[dest] = s;
      } else {
        partial[dest * 8 + g] = s;
      }
    }
  }
}

template <bool Shared, int CapMode, int R>
inline int launch_128t(const B4 *h, const B4 *r, const float *p, const F4 *w,
                       const B4 *shared, B4 *out, float *part, float *sq,
                       int rows, float alpha, float soft_clamp_limit,
                       hipStream_t stream) {
  dim3 grid(kSplits, (rows + R - 1) / R);
  ihc_post_reduce_128t_kernel<Shared, CapMode, R><<<grid, 128, 0, stream>>>(
      h, r, p, w, shared, out, part, sq, rows, alpha, soft_clamp_limit);
  return static_cast<int>(hipGetLastError());
}

template <bool Shared, int CapMode>
inline int dispatch_rows(const B4 *h, const B4 *r, const float *p, const F4 *w,
                         const B4 *shared, B4 *out, float *part, float *sq,
                         int rows, float alpha, float soft_clamp_limit,
                         hipStream_t stream) {
  if (rows >= 512) {
    return launch_128t<Shared, CapMode, 8>(h, r, p, w, shared, out, part, sq,
                                           rows, alpha, soft_clamp_limit,
                                           stream);
  }
  if (rows >= 128) {
    return launch_128t<Shared, CapMode, 4>(h, r, p, w, shared, out, part, sq,
                                           rows, alpha, soft_clamp_limit,
                                           stream);
  }
  if (rows >= 48) {
    return launch_128t<Shared, CapMode, 2>(h, r, p, w, shared, out, part, sq,
                                           rows, alpha, soft_clamp_limit,
                                           stream);
  }
  dim3 grid(kSplits, (rows + 1) / 2);
  ihc_post_reduce_256t_kernel<Shared, CapMode><<<grid, 256, 0, stream>>>(
      h, r, p, w, shared, out, part, sq, rows, alpha, soft_clamp_limit);
  return static_cast<int>(hipGetLastError());
}

template <bool Shared>
inline int dispatch_cap(const B4 *h, const B4 *r, const float *p, const F4 *w,
                        const B4 *shared, B4 *out, float *part, float *sq,
                        int rows, float alpha, float soft_clamp_limit,
                        int cap_mode, hipStream_t stream) {
  switch (cap_mode) {
    case 0:
      return dispatch_rows<Shared, 0>(h, r, p, w, shared, out, part, sq, rows,
                                      alpha, soft_clamp_limit, stream);
    case 1:
      return dispatch_rows<Shared, 1>(h, r, p, w, shared, out, part, sq, rows,
                                      alpha, soft_clamp_limit, stream);
    case 2:
      return dispatch_rows<Shared, 2>(h, r, p, w, shared, out, part, sq, rows,
                                      alpha, soft_clamp_limit, stream);
    default:
      return static_cast<int>(hipErrorInvalidValue);
  }
}
} // namespace

extern "C" int launch_ihc_post_reduce(
    const B4 *hidden, const B4 *residual, const float *post, const F4 *weight,
    const B4 *shared, B4 *updated, float *partial, float *squares, int rows,
    float alpha, float soft_clamp_limit, int cap_mode, hipStream_t stream) {
  if (rows <= 0) {
    return 0;
  }
  if (shared != nullptr) {
    return dispatch_cap<true>(hidden, residual, post, weight, shared, updated,
                              partial, squares, rows, alpha, soft_clamp_limit,
                              cap_mode, stream);
  }
  return dispatch_cap<false>(hidden, residual, post, weight, shared, updated,
                             partial, squares, rows, alpha, soft_clamp_limit,
                             cap_mode, stream);
}

namespace {
// 64-thread (1 wave64/block, zero LDS, zero __syncthreads) contiguous 128-bit
// U4 fast path for gfx938. Supports arbitrary stream counts S >= 1 and hidden
// widths D > 0 divisible by 1024 (128 U4 per split). Produces bit-exact
// `updated` BF16 residual and pure-DPP FP32 gate/square split reductions.
template <bool Shared, int CapMode, int R, int MinOcc>
__global__ __launch_bounds__(64, MinOcc) void ihc_post_reduce_64t_contig_kernel(
    const U4 *__restrict__ hidden, const U4 *__restrict__ residual,
    const float *__restrict__ post, const F4 *__restrict__ weight,
    const U4 *__restrict__ shared, U4 *__restrict__ updated,
    float *__restrict__ partial, float *__restrict__ squares, int rows,
    int hidden_dim, int streams, float alpha, float soft_clamp_limit) {
  const int lane = threadIdx.x;
  const int h_u4 = hidden_dim >> 3;
  const int splits_per_stream = hidden_dim >> 10;
  const int total_splits = streams * splits_per_stream;
  const int64_t r_u4 = static_cast<int64_t>(streams) * h_u4;
  const int64_t w_f4 = r_u4 * 2;
  const int split = blockIdx.x;
  const int stream_id = split / splits_per_stream;
  const int h_col0 = (split - stream_id * splits_per_stream) * 128 + lane;
  const int r_col0 = split * 128 + lane;
  const int row_stride = static_cast<int>(gridDim.y) * R;

  for (int first = static_cast<int>(blockIdx.y) * R; first < rows;
       first += row_stride) {
    U4 u0[R], u1[R];
#pragma unroll
    for (int i = 0; i < R; ++i) {
      const int row = min(first + i, rows - 1);
      const float pk = post[static_cast<int64_t>(row) * streams + stream_id];
      const int64_t hb = static_cast<int64_t>(row) * h_u4 + h_col0;
      const int64_t rb = static_cast<int64_t>(row) * r_u4 + r_col0;
      const U4 x0 = hidden[hb];
      const U4 x1 = hidden[hb + 64];
      const U4 r0 = residual[rb];
      const U4 r1 = residual[rb + 64];
      U4 sh0, sh1;
      if constexpr (Shared) {
        sh0 = shared[hb];
        sh1 = shared[hb + 64];
      }
      U4 o0, o1;
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        uint32_t xv0 = x0[k];
        uint32_t xv1 = x1[k];
        if constexpr (Shared) {
          xv0 = pack_u32(fp_lo(sh0[k]) + alpha * fp_lo(xv0),
                         fp_hi(sh0[k]) + alpha * fp_hi(xv0));
          xv1 = pack_u32(fp_lo(sh1[k]) + alpha * fp_lo(xv1),
                         fp_hi(sh1[k]) + alpha * fp_hi(xv1));
        }
        uint32_t b0 = pack_u32(fp_lo(r0[k]) + pk * fp_lo(xv0),
                               fp_hi(r0[k]) + pk * fp_hi(xv0));
        uint32_t b1 = pack_u32(fp_lo(r1[k]) + pk * fp_lo(xv1),
                               fp_hi(r1[k]) + pk * fp_hi(xv1));
        if constexpr (CapMode == 2) {
          b0 = soften_generic_u32(b0, soft_clamp_limit);
          b1 = soften_generic_u32(b1, soft_clamp_limit);
        }
        o0[k] = b0;
        o1[k] = b1;
      }
      if constexpr (CapMode == 1) {
        o0 = maybe_soften_50000_u4(o0);
        o1 = maybe_soften_50000_u4(o1);
      }
      u0[i] = o0;
      u1[i] = o1;
      if (first + i < rows) {
        updated[rb] = o0;
        updated[rb + 64] = o1;
      }
      float sq = 0.0f;
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const float a0 = fp_lo(o0[k]), a1 = fp_hi(o0[k]);
        const float b0 = fp_lo(o1[k]), b1 = fp_hi(o1[k]);
        sq = fmaf(a0, a0, sq);
        sq = fmaf(a1, a1, sq);
        sq = fmaf(b0, b0, sq);
        sq = fmaf(b1, b1, sq);
      }
      const float ws = wave_sum_256(sq);
      if (lane == 63 && first + i < rows) {
        squares[static_cast<int64_t>(first + i) * total_splits + split] = ws;
      }
    }

#pragma nounroll
    for (int g = 0; g < 8; ++g) {
      const F4 *wg = weight + static_cast<int64_t>(g) * w_f4;
      const F4 w0a = wg[2 * r_col0];
      const F4 w0b = wg[2 * r_col0 + 1];
      const F4 w1a = wg[2 * (r_col0 + 64)];
      const F4 w1b = wg[2 * (r_col0 + 64) + 1];
#pragma unroll
      for (int i = 0; i < R; ++i) {
        const U4 a = u0[i];
        const U4 b = u1[i];
        float s = 0.0f;
        s = fmaf(fp_lo(a[0]), w0a[0], s);
        s = fmaf(fp_hi(a[0]), w0a[1], s);
        s = fmaf(fp_lo(a[1]), w0a[2], s);
        s = fmaf(fp_hi(a[1]), w0a[3], s);
        s = fmaf(fp_lo(a[2]), w0b[0], s);
        s = fmaf(fp_hi(a[2]), w0b[1], s);
        s = fmaf(fp_lo(a[3]), w0b[2], s);
        s = fmaf(fp_hi(a[3]), w0b[3], s);
        s = fmaf(fp_lo(b[0]), w1a[0], s);
        s = fmaf(fp_hi(b[0]), w1a[1], s);
        s = fmaf(fp_lo(b[1]), w1a[2], s);
        s = fmaf(fp_hi(b[1]), w1a[3], s);
        s = fmaf(fp_lo(b[2]), w1b[0], s);
        s = fmaf(fp_hi(b[2]), w1b[1], s);
        s = fmaf(fp_lo(b[3]), w1b[2], s);
        s = fmaf(fp_hi(b[3]), w1b[3], s);
        const float ws = wave_sum_256(s);
        if (lane == 63 && first + i < rows) {
          partial[(static_cast<int64_t>(first + i) * total_splits + split) * 8 +
                  g] = ws;
        }
      }
      __builtin_amdgcn_sched_barrier(0);
    }
  }
}

template <bool Shared, int CapMode, int R, int MinOcc>
inline int launch_64t_contig(const U4 *h, const U4 *r, const float *p,
                             const F4 *w, const U4 *shared, U4 *out,
                             float *part, float *sq, int rows, int hidden_dim,
                             int streams, float alpha, float soft_clamp_limit,
                             hipStream_t stream) {
  const int total_splits = streams * (hidden_dim >> 10);
  const int blocks_y = (rows + R - 1) / R;
  const int grid_y = blocks_y < 65535 ? blocks_y : 65535;
  dim3 grid(total_splits, grid_y);
  ihc_post_reduce_64t_contig_kernel<Shared, CapMode, R, MinOcc>
      <<<grid, 64, 0, stream>>>(h, r, p, w, shared, out, part, sq, rows,
                                hidden_dim, streams, alpha, soft_clamp_limit);
  return static_cast<int>(hipGetLastError());
}

template <bool Shared, int CapMode>
inline int dispatch_fast_rows(const U4 *h, const U4 *r, const float *p,
                              const F4 *w, const U4 *shared, U4 *out,
                              float *part, float *sq, int rows, int hidden_dim,
                              int streams, float alpha, float soft_clamp_limit,
                              hipStream_t stream) {
  if (rows >= 256) {
    return launch_64t_contig<Shared, CapMode, 6, 2>(
        h, r, p, w, shared, out, part, sq, rows, hidden_dim, streams, alpha,
        soft_clamp_limit, stream);
  }
  if (rows >= 48) {
    return launch_64t_contig<Shared, CapMode, 4, 2>(
        h, r, p, w, shared, out, part, sq, rows, hidden_dim, streams, alpha,
        soft_clamp_limit, stream);
  }
  return launch_64t_contig<Shared, CapMode, 2, 4>(
      h, r, p, w, shared, out, part, sq, rows, hidden_dim, streams, alpha,
      soft_clamp_limit, stream);
}

template <bool Shared>
inline int dispatch_fast_cap(const U4 *h, const U4 *r, const float *p,
                             const F4 *w, const U4 *shared, U4 *out,
                             float *part, float *sq, int rows, int hidden_dim,
                             int streams, float alpha, float soft_clamp_limit,
                             int cap_mode, hipStream_t stream) {
  switch (cap_mode) {
    case 0:
      return dispatch_fast_rows<Shared, 0>(h, r, p, w, shared, out, part, sq,
                                           rows, hidden_dim, streams, alpha,
                                           soft_clamp_limit, stream);
    case 1:
      return dispatch_fast_rows<Shared, 1>(h, r, p, w, shared, out, part, sq,
                                           rows, hidden_dim, streams, alpha,
                                           soft_clamp_limit, stream);
    case 2:
      return dispatch_fast_rows<Shared, 2>(h, r, p, w, shared, out, part, sq,
                                           rows, hidden_dim, streams, alpha,
                                           soft_clamp_limit, stream);
    default:
      return static_cast<int>(hipErrorInvalidValue);
  }
}
}  // namespace

extern "C" int launch_ihc_post_reduce_fast_wave64(
    const U4 *hidden, const U4 *residual, const float *post, const F4 *weight,
    const U4 *shared, U4 *updated, float *partial, float *squares, int rows,
    int hidden_dim, int streams, float alpha, float soft_clamp_limit,
    int cap_mode, hipStream_t stream) {
  if (rows <= 0) {
    return 0;
  }
  if (hidden_dim <= 0 || (hidden_dim & 1023) != 0 || streams <= 0) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  const int64_t total_splits =
      static_cast<int64_t>(streams) * (hidden_dim >> 10);
  if (total_splits <= 0 || total_splits > 65535) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  if (shared != nullptr) {
    return dispatch_fast_cap<true>(hidden, residual, post, weight, shared,
                                   updated, partial, squares, rows, hidden_dim,
                                   streams, alpha, soft_clamp_limit, cap_mode,
                                   stream);
  }
  return dispatch_fast_cap<false>(hidden, residual, post, weight, shared,
                                  updated, partial, squares, rows, hidden_dim,
                                  streams, alpha, soft_clamp_limit, cap_mode,
                                  stream);
}
