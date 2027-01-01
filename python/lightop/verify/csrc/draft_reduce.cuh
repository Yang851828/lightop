// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <hip/hip_runtime.h>

namespace draft {
// Match LightOp's BF16 vector Add + RMS. The FP32 residual still has
// extra precision here. Only the final square contracts with the sum.
__device__ __forceinline__ float lane_squares(const float *values) {
  float sum = 0.f;
#pragma unroll
  for (int i = 0; i < 7; ++i) {
    float square = values[i] * values[i];
    asm("" : "+v"(square));
    sum += square;
  }
  return fmaf(values[7], values[7], sum);
}

template <int Width>
__device__ __forceinline__ float reduce_sum(float v) {
#pragma unroll
  for (int offset = Width / 2; offset; offset >>= 1)
    v += __shfl_down(v, offset, 64);
  return v;
}

__device__ __forceinline__ float block_inv(float sum, int cols, float eps) {
  const int tid = threadIdx.x;
  __shared__ float partial[16];
  __shared__ float inv;
  sum = reduce_sum<64>(sum);
  if (!(tid % 64)) partial[tid / 64] = sum;
  __syncthreads();
  if (tid < 64) {
    const float total = reduce_sum<16>(tid < 16 ? partial[tid] : 0.f);
    if (!tid) inv = rsqrtf(total / cols + eps);
  }
  __syncthreads();
  return inv;
}

}  // namespace draft
