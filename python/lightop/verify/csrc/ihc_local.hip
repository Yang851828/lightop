// SPDX-License-Identifier: Apache-2.0
#include "ihc_math.cuh"
#include "ipc_post_finish.cuh"

namespace {
namespace local {
// Map each block to one to four 1024-column splits of a local row.
// Inactive waves must still participate in the barriers and final readout.
template <int Groups>
__global__ __launch_bounds__(1024) void megaihc(
    const B4 *hidden, const B4 *residual, const float *post, const F4 *weight,
    B4 *updated, float *partial, float *squares, PostFinish z) {
  constexpr int kTiles = (Splits + Groups - 1) / Groups;
  const int row = blockIdx.x / kTiles, tile = blockIdx.x % kTiles;
  const int t = threadIdx.x % 256, group = threadIdx.x / 256;
  const int split = tile * Groups + group, off = split * 256 + t;
  __shared__ float sums[4][9][4];
  if (group < Groups && split < Splits) {
    const float k = post[row * 4 + split / 7];
    const B4 h = hidden[row * (D / 4) + (split % 7) * 256 + t];
    B4 r = residual[row * D + off];
    // Issue the hidden state and residual loads before the eight weights.
    asm volatile("" ::: "memory");
    F4 w[8];
#pragma unroll
    for (int g = 0; g < 8; g++)
      w[g] = weight[g * D + off];
    F4 v;
#pragma unroll
    for (int j = 0; j < 4; j += 2) {
      const B2 b =
          pack(add_ordered(fp(r[j]), mul_ordered(fp(h[j]), k)),
               add_ordered(fp(r[j + 1]), mul_ordered(fp(h[j + 1]), k)));
      r[j] = b[0];
      r[j + 1] = b[1];
      v[j] = fp(b[0]);
      v[j + 1] = fp(b[1]);
    }
    updated[row * D + off] = r;
#pragma unroll
    for (int g = 0; g < 9; g++) {
      const float dot = wave_sum(ordered_dot(v, g == 8 ? v : w[g]));
      if (t % 64 == 63)
        sums[group][g][t / 64] = dot;
    }
  }
  __syncthreads();
  if (group < Groups && split < Splits && t < 9) {
    const float *s = sums[group][t];
    float total = add_ordered(s[3], add_ordered(s[2], add_ordered(s[0], s[1])));
    const int idx = row * Splits + split;
    if (t == 8)
      squares[idx] = total;
    else
      partial[8 * idx + t] = total;
  }
  // Publish the BF16 writeback and all gate partials. Only the last
  // arrival reads the row. Other blocks exit without waiting for peers.
  __threadfence();
  __syncthreads();

  __shared__ bool elected;
  if (!threadIdx.x) {
    unsigned *count = z.counts + row;
    unsigned prev = __hip_atomic_fetch_add(count, 1u, __ATOMIC_ACQ_REL,
                                           __HIP_MEMORY_SCOPE_AGENT);
    elected = prev == kTiles - 1;
    if (elected)
      __hip_atomic_store(count, 0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
  }
  __syncthreads();
  if (!elected)
    return;
  finish_local(z, row, updated, partial, squares);
}
} // namespace local
} // namespace

extern "C" int lightop_ihc_local_post_finish(
    const B4 *hidden, const B4 *residual, const float *post, const F4 *weight,
    B4 *updated, const float *scale, const float *base, const B8 *rms,
    B8 *output, Q8 *quant, float *out_s, float *gate, float *partial,
    float *squares, unsigned *counts, int rows, int groups, float eps,
    float hc_eps, float mult, float norm_eps, hipStream_t stream) {
  if (rows <= 0 || rows > 10 || groups < 1 || groups > 4 || !hidden ||
      !residual || !post || !weight || !updated || !scale || !base || !rms ||
      !output || !quant || !out_s || !gate || !partial || !squares || !counts)
    return hipErrorInvalidValue;
  const PostFinish z = {scale, base,   rms, output, quant, out_s,
                        gate,  counts, eps, hc_eps, mult,  norm_eps};
  auto run = [&]<int G>() {
    const int blocks = rows * ((Splits + G - 1) / G);
    local::megaihc<G><<<blocks, 1024, 0, stream>>>(
        hidden, residual, post, weight, updated, partial, squares, z);
  };
  switch (groups) {
  case 1:
    run.template operator()<1>();
    break;
  case 2:
    run.template operator()<2>();
    break;
  case 3:
    run.template operator()<3>();
    break;
  case 4:
    run.template operator()<4>();
    break;
  }
  return hipGetLastError();
}
