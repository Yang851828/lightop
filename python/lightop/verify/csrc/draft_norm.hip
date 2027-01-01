// SPDX-License-Identifier: Apache-2.0
// Draft normalization with explicit BF16 rounding boundaries.
#include <cstdint>
#include <hip/hip_runtime.h>
#include <hip/hip_bfloat16.h>
#include "draft_reduce.cuh"

namespace {
using draft::block_inv;
using draft::reduce_sum;
using B8 = short __attribute__((ext_vector_type(8)));

__device__ __forceinline__ float expand(short value) {
  return __uint_as_float(unsigned(static_cast<unsigned short>(value)) << 16);
}

__device__ __forceinline__ short bf16(float value) {
  return __builtin_bit_cast(short, hip_bfloat16(value));
}

// The unweighted Q heads and the weighted KV head are independent.
// Match the eight-element lane sums and reduction order of RMSNorm.
template <bool Append, bool Split, bool Fp8 = false>
__global__ __launch_bounds__(256) void head_norm(
    B8 *q, B8 *kv, const B8 *gamma, int qrows, int rows, float qeps, float keps,
    B8 *rounded_q, B8 *bank, B8 *split, const int *counts, const float *scale,
    int slots, int capacity) {
  const int row = (blockIdx.x * 256 + threadIdx.x) / 64;
  const int lane = threadIdx.x % 64;
  if (row >= qrows + rows) return;
  const bool key = row >= qrows;
  B8 *dst = key ? kv + (row - qrows) * 64 : q + row * 64;
  B8 v = dst[lane];
  B8 w;
  if (key) w = gamma[lane];
  float sum = 0.f;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const float f = expand(v[j]);
    sum += f * f;
  }
  sum = reduce_sum<64>(sum);
  const float inv = __shfl(rsqrtf(sum / 512.f + (key ? keps : qeps)), 0, 64);
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const float value = expand(v[j]) * inv;
    v[j] = bf16(key ? value * expand(w[j]) : value);
  }
  if constexpr (!Append) {
    dst[lane] = v;
  } else {
    const float factor = key && !Fp8 ? *scale : 1.f;
    using Bytes = uint8_t __attribute__((ext_vector_type(8)));
    Bytes bytes;
    // Round after BF16 RMSNorm and before scaling the cache back to BF16.
    // E4M3 subnormals are integral multiples of 1/512.
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const float x = key ? __fdiv_rn(expand(v[j]), factor) : expand(v[j]);
      unsigned bits = __float_as_uint(x);
      const unsigned magnitude = min(bits & 0x7fffffffu, __float_as_uint(448.f));
      const unsigned rounded = (magnitude + 0x7ffffu + ((magnitude >> 20) & 1u)) & 0xfff00000u;
      float value = __uint_as_float((bits & 0x80000000u) | rounded);
      if (magnitude < __float_as_uint(1.f / 64.f)) value = nearbyintf(x * 512.f) * (1.f / 512.f);
      if (Fp8 && key) {
        // E4M3 exponent bias is 7. Reuse the rounded mantissa above.
        const uint32_t code = magnitude < __float_as_uint(1.f / 64.f)
            ? unsigned(fabsf(value) * 512.f) : (rounded >> 20) - 120u * 8;
        bytes[j] = uint8_t(code | ((bits >> 24) & 128u));
      } else {
        v[j] = bf16(value * factor);
      }
    }
    if (key) {
      const int request = (row - qrows) / slots, slot = (row - qrows) % slots;
      const int prefix = counts[request];
      if (prefix >= 0 && prefix <= capacity - slots) {
        int index = (request * capacity + prefix + slot) * 64 + lane;
        if constexpr (Fp8)
          reinterpret_cast<Bytes *>(bank)[index] = bytes;
        else
          bank[index] = v;
      }
    } else {
      rounded_q[row * 64 + lane] = v;
      if constexpr (Split) {
        const int width = (qrows / rows) * slots;
        const int first = row / width * 8 * width + row % width;
#pragma unroll
        for (int i = 0; i < 8; ++i)
          split[(first + i * width) * 64 + lane] = v;
      }
    }
  }
}

extern "C" int launch_draft_head_norm(B8 *q, B8 *kv, const B8 *gamma,
    int qrows, int rows, float qeps, float keps, hipStream_t stream) {
  if (!q || !kv || !gamma || rows < 1 || qrows < rows || qrows % rows)
    return hipErrorInvalidValue;
  head_norm<false, false><<<(qrows + rows + 3) / 4, 256, 0, stream>>>(q, kv, gamma, qrows, rows,
      qeps, keps, nullptr, nullptr, nullptr, nullptr, nullptr, 0, 0);
  return hipGetLastError();
}

extern "C" int launch_draft_norm_append(B8 *q, B8 *kv, const B8 *gamma,
    B8 *rounded_q, B8 *bank, B8 *split, const int *counts, const float *scale,
    int qrows, int rows, int slots, int capacity, int fp8, float qeps, float keps, hipStream_t stream) {
  if (!q || !kv || !gamma || !rounded_q || !bank || !counts || !scale ||
      rows < 1 || rows > 128 || qrows < rows || qrows % rows || slots < 1 || rows % slots || capacity < slots)
    return hipErrorInvalidValue;
  const int blocks = (qrows + rows + 3) / 4;
  if (fp8 && split) return hipErrorInvalidValue;
  if (fp8)
    head_norm<true, false, true><<<blocks, 256, 0, stream>>>(q, kv, gamma, qrows, rows, qeps, keps,
        rounded_q, bank, nullptr, counts, scale, slots, capacity);
  else if (split)
    head_norm<true, true><<<blocks, 256, 0, stream>>>(q, kv, gamma, qrows, rows, qeps, keps,
        rounded_q, bank, split, counts, scale, slots, capacity);
  else
    head_norm<true, false><<<blocks, 256, 0, stream>>>(q, kv, gamma, qrows, rows, qeps, keps,
        rounded_q, bank, split, counts, scale, slots, capacity);
  return hipGetLastError();
}

// The two RMSNorms reduce independently. Write K32 panels so each wave of
// the following input projection reads its 16 rows with contiguous loads.
__global__ __launch_bounds__(1024) void draft_rms_pair(
    const B8 *embedding, const B8 *hidden, const B8 *ew, const B8 *hw,
    B8 *out, int rows, int cols, float eps) {
  const int tid = threadIdx.x, row = blockIdx.x / 2, side = blockIdx.x % 2;
  const int width = cols / 8;
  B8 a, w;
  float sum = 0.f;
  if (tid < width) {
    a = (side ? hidden : embedding)[row * width + tid];
    w = (side ? hw : ew)[tid];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float v = expand(a[i]);
      sum += v * v;
    }
  }
  const float inv = block_inv(sum, cols, eps);
  if (tid < width) {
#pragma unroll
    for (int i = 0; i < 8; ++i)
      a[i] = bf16(expand(a[i]) * inv * expand(w[i]));
    const int panel = side * (cols / 32) + tid / 4;
    out[panel * rows * 4 + (row / 16) * 64 + (tid % 4) * 16 + row % 16] = a;
  }
}

extern "C" int launch_draft_rms_pair(const B8 *embedding, const B8 *hidden, const B8 *ew,
    const B8 *hw, B8 *out, int m, int h, float eps, hipStream_t stream) {
  if (!embedding || !hidden || !ew || !hw || !out || m <= 0 || m > 128 || m % 16 ||
      h <= 4096 || h > 8192 || h % 32 || !(eps > 0.f))
    return hipErrorInvalidValue;
  draft_rms_pair<<<m * 2, 1024, 0, stream>>>(embedding, hidden, ew, hw, out, m, h, eps);
  return hipGetLastError();
}

// The post-convolution consumes the previous slot. Keep its source
// immutable, including across workgroups, and update only the skip in place.
__global__ __launch_bounds__(1024) void draft_post_add_rms(
    const B8 *x, const short *coeff, const B8 *base, B8 *skip, const B8 *gamma,
    B8 *out, int cols, int channels, int groups, int shift, float eps) {
  const int row = blockIdx.y * gridDim.x + blockIdx.x, tid = threadIdx.x;
  const int width = cols / 8;
  const int idx = row * width + tid;
  const int group = row * 4 * groups + (shift >= 0 ? tid >> shift : (tid * 8) / channels);
  float sum = 0.f;
  float values[8];
  B8 gain;
  if (tid < width) {
    const B8 a = x[idx];
    const B8 b = blockIdx.x ? x[idx - width] : B8{};
    const B8 res = skip[idx];
    gain = gamma[tid];
    const B8 tap0 = base[tid], tap1 = base[width + tid];
    const float c0 = expand(coeff[group]), c1 = expand(coeff[group + groups]);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const float now = (c0 + expand(tap0[j])) * expand(a[j]);
      const float prev = c1 + expand(tap1[j]);
      const float conv = expand(bf16(fmaf(prev, expand(b[j]), now)));
      const float v = conv + expand(res[j]);
      values[j] = v;
    }
    sum = draft::lane_squares(values);
  }
  const float inv = block_inv(sum, cols, eps);
  if (tid < width) {
    B8 res, norm;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      res[j] = bf16(values[j]);
      norm[j] = bf16(values[j] * inv * expand(gain[j]));
    }
    skip[idx] = res;
    out[idx] = norm;
  }
}

extern "C" int launch_draft_post_add_rms(const B8 *x, const short *coeff,
    const B8 *base, B8 *skip, const B8 *gamma, B8 *out, int rows,
    int slots, int cols, int channels, float eps, hipStream_t stream) {
  if (!x || !coeff || !base || !skip || !gamma || !out || x == skip || x == out ||
      rows < 1 || rows > 128 || slots < 1 || rows % slots ||
      cols < 1 || cols > 8192 || channels < 1 || channels % 8 || cols % channels)
    return hipErrorInvalidValue;
  // Slot zero has no predecessor. Resolve channel grouping once on the host.
  const int shift = (channels & (channels - 1)) ? -1 : __builtin_ctz(channels) - 3;
  draft_post_add_rms<<<dim3(slots, rows / slots), 1024, 0, stream>>>(
      x, coeff, base, skip, gamma, out, cols, channels, cols / channels, shift, eps);
  return hipGetLastError();
}

// Assemble the first residual and normalize it without materializing a
// concatenation, keep mask, gain tensor, or a second copy of the projected deltas.
template <typename Index>
__global__ __launch_bounds__(1024) void initial_state(
    const B8 *combined, const B8 *visible, const B8 *mask, const B8 *slots,
    const Index *lengths, const float *gain, const B8 *gamma, B8 *skip, B8 *out,
    int steps, int h, float delta_eps, float eps) {
  const int row = blockIdx.x, tid = threadIdx.x;
  const int batch = row / (steps + 1), slot = row % (steps + 1);
  const int width = h / 8;
  const bool inject = slot > 0 && lengths[batch] > 0;
  B8 state, delta, w;
  float sum = 0.f;
  if (tid < width) {
    const B8 input = slot < 2 ? visible[(batch * 2 + slot) * width + tid] : mask[tid];
    const B8 pos = slots[slot * width + tid];
    w = gamma[tid];
    if (inject) delta = combined[(batch * steps + slot - 1) * width + tid];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      state[i] = bf16(expand(input[i]) + expand(pos[i]));
      if (inject) {
        const float v = expand(delta[i]);
        sum += v * v;
      }
    }
  }
  if (inject) {
    const float scale = gain[slot - 1];
    const float norm = block_inv(sum, h, delta_eps);
    if (tid < width) {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const float normalized = expand(bf16(expand(delta[i]) * norm));
        state[i] = bf16(expand(state[i]) + expand(bf16(normalized * scale)));
      }
    }
    __syncthreads();
  }
  sum = 0.f;
  if (tid < width) {
    skip[row * width + tid] = state;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float v = expand(state[i]);
      sum += v * v;
    }
  }
  const float inv = block_inv(sum, h, eps);
  if (tid < width) {
#pragma unroll
    for (int i = 0; i < 8; ++i)
      state[i] = bf16(expand(state[i]) * inv * expand(w[i]));
    out[row * width + tid] = state;
  }
}

extern "C" int launch_draft_initial_state(const B8 *combined, const B8 *visible,
    const B8 *mask, const B8 *slots, const void *lengths, const float *gain,
    const B8 *gamma, B8 *skip, B8 *out, int batch, int steps, int h,
    int wide, float delta_eps, float eps, hipStream_t stream) {
  if (!combined || !visible || !mask || !slots || !lengths || !gain || !gamma ||
      !skip || !out || batch < 1 || batch > 16 || steps < 1 || steps > 128 ||
      h < 1 || h > 8192 || h % 8) return hipErrorInvalidValue;
  const int rows = batch * (steps + 1);
  if (wide)
    initial_state<<<rows, 1024, 0, stream>>>(combined, visible, mask, slots,
        static_cast<const int64_t *>(lengths), gain, gamma, skip, out, steps, h, delta_eps, eps);
  else
    initial_state<<<rows, 1024, 0, stream>>>(combined, visible, mask, slots,
        static_cast<const int32_t *>(lengths), gain, gamma, skip, out, steps, h, delta_eps, eps);
  return hipGetLastError();
}
}  // namespace
