// SPDX-License-Identifier: Apache-2.0
// Local FFN readout following an uncapped TP4 iHC post. Include after
// ihc_math.cuh.
#pragma once

namespace {
using F2 = F2N;
using B8 = uint16_t __attribute__((ext_vector_type(8)));
using Q8 = int8_t __attribute__((ext_vector_type(8)));

__device__ __forceinline__ F2 pmul(F2 x, F2 y) {
  F2 z;
  asm("v_pk_mul_f32 %0, %1, %2" : "=v"(z) : "v"(x), "v"(y));
  return z;
}

__device__ __forceinline__ F2 padd(F2 x, F2 y) {
  F2 z;
  asm("v_pk_add_f32 %0, %1, %2" : "=v"(z) : "v"(x), "v"(y));
  return z;
}

__device__ __forceinline__ F2 widen(B8 x, int j) {
  return F2{fp(x[j]), fp(x[j + 1])};
}

// Only the first lane of each group consumes the sum. For these lanes a
// DPP left shift reads the same partner as the corresponding XOR shuffle.
template <int Delta> __device__ __forceinline__ float add_right(float x) {
  return x + __uint_as_float(__builtin_amdgcn_update_dpp(
                 0, __float_as_uint(x), 0x100 + Delta, 15, 15, true));
}

__device__ __forceinline__ float sum_eight(float x) {
  return add_right<1>(add_right<2>(add_right<4>(x)));
}

// Preserve the padded square sum and the four ordered 8-split gate partials.
__device__ __forceinline__ float square_sum(float x) {
  return sum_eight(add_right<8>(x + __shfl_xor(x, 16, 32)));
}

__device__ __forceinline__ float gate_sum(float x) {
  x = sum_eight(x);
  float a = __shfl(x, 8, 32);
  float b = __shfl(x, 16, 32);
  float c = __shfl(x, 24, 32);
  return ((x + a) + b) + c;
}

__device__ __forceinline__ float sigmoid(float x) {
  float e;
  asm("v_exp_f32 %0, %1" : "=v"(e) : "v"(-0x1.715476p+0f * x));
  return 1.f / (1.f + e);
}

template <int Code> __device__ __forceinline__ int dpp_max(int x) {
  return max(x, __builtin_amdgcn_update_dpp(0, x, Code, 15, 15, true));
}

// The mixer retains BF16 activations across the RMS reduction.

__device__ __forceinline__ void
finish_one(const B8 *residual, const float *partial, const float *squares,
           const float *scale, const float *base, const B8 *rms, B8 *output,
           Q8 *quant, float *out_s, float *post, float rms_eps, float hc_eps,
           float mult, float norm_eps) {
  __shared__ float w[4], sums[8];
  __shared__ int peaks[16];
  int t = threadIdx.x, lane = t % 64, wave = t / 64, sub = t % 32;
  constexpr int stride = D / 8;
  // One of the first four waves owns a pre/post pair. Only the four pre
  // coefficients cross wave boundaries. Keep the 28-way FP32 sum order.
  if (wave < 4) {
    const int idx = wave + 4 * (lane / 32);
    const float factor = scale[lane / 32], bias = base[idx];
    float q = 0.f, d = 0.f;
    if (sub < Splits) {
      q = squares[sub];
      d = partial[sub * 8 + idx];
    }
    const float ssq = square_sum(q);
    const float dot = gate_sum(d);
    if (!sub) {
      float inv = __builtin_amdgcn_rsqf(ssq / float(4 * D) + rms_eps);
      float v = sigmoid(dot * inv * factor + bias);
      if (lane < 32)
        w[wave] = v + hc_eps;
      else
        post[wave] = v * mult;
    }
  }
  // Load residuals while the first four waves finish the gate.
  // Defer the RMS weights until the mixer can run independently.
  B8 r[4], a, rw;
  if (t < stride) {
#pragma unroll
    for (int j = 0; j < 4; j++)
      r[j] = residual[j * stride + t];
  }
  __syncthreads();
  if (t < stride)
    rw = rms[t];
  F2 squares8[4] = {};
  if (t < stride) {
#pragma unroll
    for (int j = 0; j < 8; j += 2) {
      F2 v = pmul(widen(r[0], j), F2{w[0], w[0]});
#pragma unroll
      for (int k = 1; k < 4; k++)
        v = padd(v, pmul(widen(r[k], j), F2{w[k], w[k]}));
      B2 b = pack(v[0], v[1]);
      a[j] = b[0];
      a[j + 1] = b[1];
      F2 f = {fp(b[0]), fp(b[1])}, sq = pmul(f, f);
      squares8[j / 2] = sq;
    }
  }
  // Pair the even and odd columns of each 16-value vector separately.
#pragma unroll
  for (int step = 1; step < 4; step *= 2) {
#pragma unroll
    for (int j = 0; j < 4; j += step * 2)
      squares8[j] = padd(squares8[j], squares8[j + step]);
  }
  __shared__ F2 paired[1024];
  paired[t] = squares8[0];
  __syncthreads();
  F2 sq = {0, 0};
  if (t < 512)
    sq = padd(paired[t * 2], paired[t * 2 + 1]);
  float ss = wave_sum<true>(sq[0] + sq[1]);
  if (lane == 63 && wave < 8)
    sums[wave] = ss;
  __syncthreads();
  float total = sums[0];
#pragma unroll
  for (int i = 1; i < 8; i++)
    total += sums[i];
  float inv = __builtin_amdgcn_rsqf(total / float(D) + norm_eps);
  // Add the distance from BF16 infinity to INT16_MAX to each magnitude.
  // Only NaNs become negative. Neither halfword can carry into the next.
  using S2 = int16_t __attribute__((ext_vector_type(2)));
  constexpr int bias = 0x7fff - 0x7f80;
  S2 maxima = {bias, bias};
  if (t < stride) {
#pragma unroll
    for (int j = 0; j < 8; j += 2) {
      F2 v = pmul(pmul(widen(a, j), F2{inv, inv}), widen(rw, j));
      B2 b = pack(v[0], v[1]);
      auto bits = __builtin_bit_cast(uint32_t, b) & 0x7fff7fffU;
      S2 mag = __builtin_bit_cast(S2, bits + bias * 0x00010001U);
      maxima = __builtin_elementwise_max(maxima, mag);
      a[j] = b[0];
      a[j + 1] = b[1];
    }
    output[t] = a;
  }

  int peak = max(int(maxima[0]), int(maxima[1]));
  // Use the same lane-63 tree as wave_sum. Only the rightmost lane
  // consumes the two row broadcasts.
  peak = dpp_max<280>(peak);
  peak = dpp_max<276>(peak);
  peak = dpp_max<274>(peak);
  peak = dpp_max<273>(peak);
  peak = dpp_max<322>(peak);
  peak = dpp_max<323>(peak);
  if (lane == 63)
    peaks[wave] = peak;
  __syncthreads();
  int top = 0;
#pragma unroll
  for (int i = 0; i < 16; i++)
    top = max(top, peaks[i]);
  float m = fmaxf(fp(top - bias), 1.e-10f);
  if (!t)
    *out_s = m / 127.f;
  float rcp = 127.f / m;
  // The local FFN consumer uses libdevice.round, with ties away from zero.
  if (t < stride) {
    uint32_t words[8];
#pragma unroll
    for (int j = 0; j < 8; j += 2) {
      F2 v = widen(a, j) * rcp;
#pragma unroll
      for (int k = 0; k < 2; ++k) {
        const float value = isnan(v[k]) ? 0.f : v[k];
        words[j + k] = static_cast<uint32_t>(static_cast<int>(roundf(value)));
      }
    }
    using U2 = uint32_t __attribute__((ext_vector_type(2)));
    U2 out;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      // Gather bytes 0 and 4, then concatenate the two low halfwords.
      auto lo =
          __builtin_amdgcn_perm(words[4 * j + 1], words[4 * j], 0x05010400u);
      auto hi = __builtin_amdgcn_perm(words[4 * j + 3], words[4 * j + 2],
                                      0x05010400u);
      out[j] = __builtin_amdgcn_perm(hi, lo, 0x05040100u);
    }

    reinterpret_cast<U2 *>(quant)[t] = out;
  }
}

struct PostFinish {
  const float *scale, *base;
  const B8 *rms;
  B8 *output;
  Q8 *quant;
  float *out_s, *gate;
  unsigned *counts;
  float eps, hc_eps, mult, norm_eps;
};
__device__ __forceinline__ void finish_local(PostFinish z, int row,
                                             const B4 *updated,
                                             const float *partial,
                                             const float *squares) {
  finish_one(reinterpret_cast<const B8 *>(updated) + row * (D / 2),
             partial + row * Splits * 8, squares + row * Splits, z.scale,
             z.base, z.rms, z.output + row * (D / 8), z.quant + row * (D / 8),
             z.out_s + row, z.gate + row * 4, z.eps, z.hc_eps, z.mult,
             z.norm_eps);
}

} // namespace
