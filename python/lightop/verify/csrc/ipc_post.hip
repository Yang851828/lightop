// SPDX-License-Identifier: Apache-2.0
// Use the registered IPC pool and per-block protocol of all_reduce_mhc_hip.cuh.
// Never register a graph allocation on gfx938.
#include "ihc_math.cuh"
#ifdef LIGHTOP_IPC_POST_FINISH
#include "ipc_post_finish.cuh"
#endif
#include <custom_all_reduce.cuh>

namespace {
// TP4 verify: one persistent CTA per (row lane, 1024-column stripe). The
// input is the O projection's registered pool, reused on the same stream.
constexpr int kPostTiles = Splits / 4;
constexpr int kPostBlocks = 6 * kPostTiles;
constexpr int kMediumBlocks = 8 * kPostTiles;
constexpr int kWideBlocks = 9 * kPostTiles;
constexpr int kSignalBlocks =
    kWideBlocks <= aiter::kMaxBlocks ? kWideBlocks : kPostBlocks;
static_assert(kPostTiles == 7 && kPostBlocks <= aiter::kMaxBlocks);

// Modes 0 and 1 retain the original narrow and wide launch ABI.
constexpr int post_block_limit(int mode) {
  if (mode == 1)
    return kSignalBlocks;
  if (mode == 2 && kMediumBlocks <= kSignalBlocks)
    return kMediumBlocks;
  return kPostBlocks;
}

// Build one entry per JIT module. The split kernel keeps the original
// argument layout and does not require the optional finish implementation.
#ifdef LIGHTOP_IPC_POST_FINISH
namespace reduce_scatter {
template <int Producers = 0>
__global__ __launch_bounds__(1024) void megaihc(
    aiter::RankData *peers, aiter::RankSignals signals, aiter::Signal *local,
    int rank, const B4 *__restrict__ residual, const float *__restrict__ post,
    const F4 *__restrict__ weight, B4 *__restrict__ updated,
    float *__restrict__ partial, float *__restrict__ squares, int rows,
    PostFinish z) {
#else
__global__ __launch_bounds__(1024) void ipc_post_reduce_rows(
    aiter::RankData *peers, aiter::RankSignals signals, aiter::Signal *local,
    int rank, const B4 *__restrict__ residual, const float *__restrict__ post,
    const F4 *__restrict__ weight, B4 *__restrict__ updated,
    float *__restrict__ partial, float *__restrict__ squares, int rows) {
#endif
#ifdef LIGHTOP_IPC_POST_FINISH
  // Keep the IPC grid and its 63 logical epochs unchanged. Extra blocks
  // only consume local partials. Never require these helpers to be
  // resident for progress: they can arrive late or relinquish their row.
  const int block = blockIdx.x;
  const int blocks = Producers ? Producers : gridDim.x;
  if constexpr (Producers > 0) {
    // Both participants toggle one flag. The second owns the row and
    // resets the flag. Acquiring the last producer's release also makes
    // all seven partials visible. The poll budget only affects speed.
    if (block >= Producers) {
      __shared__ unsigned ready;
      if (!threadIdx.x) {
        unsigned *flag = z.counts + Producers / kPostTiles + block - Producers;
        for (int i = 0; i < 32768; ++i)
          if (__hip_atomic_load(flag, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT))
            break;
        ready = __hip_atomic_fetch_xor(flag, 1u, __ATOMIC_ACQ_REL,
                                       __HIP_MEMORY_SCOPE_AGENT);
      }
      __syncthreads();
      if (ready)
        finish_local(z, block, updated, partial, squares);
      return;
    }
  }
#else
  const int blocks = gridDim.x;
  const int block = blockIdx.x;
#endif
  using P = opus::vector_t<opus::bf16_t, 4>;
  using A = opus::vector_t<float, 4>;
  __shared__ B4 cache[2][256];
  __shared__ float sums[4][9][4];
  int t = threadIdx.x % 256, group = threadIdx.x / 256;
  int lane = block / kPostTiles, tile = block % kPostTiles;
  int split = tile + group * kPostTiles, off = split * 256 + t;

  // Signal the same logical slots on all peers even if a caller selects a
  // different physical grid. For M > 6 a narrow block can own a second
  // slot (42..62). Both sets of stores precede any wait. Each slot has
  // its own epoch since the communicator is shared with other collectives.
  const int peer = threadIdx.x & 3;
  const int signal_slot = block + (threadIdx.x / 4) * blocks;
  const bool signal = signal_slot < rows * kPostTiles && signal_slot < kSignalBlocks;
  uint32_t start = 0;
  if (signal) {
    start = local->_flag[signal_slot] + 1;
    __scoped_atomic_store_n(&signals.signals[peer]->start[signal_slot][rank], start,
                            __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
  }
  // Projection weights are rank-local. Overlap those independent reads
  // with peer arrival, but keep IPC payload loads after the start barrier.
  F4 w[8];
#pragma unroll
  for (int g = 0; g < 8; ++g)
    w[g] = weight[g * D + off];
  const P *inputs[4];
#pragma unroll
  for (int i = 0; i < 4; ++i)
    inputs[i] = reinterpret_cast<const P *>(peers->ptrs[(rank + i) & 3]);
  if (signal) {
    while (int32_t(
               __scoped_atomic_load_n(&local->start[signal_slot][peer],
                                      __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE) -
               start) < 0) {
    }
  }
  __syncthreads();
  // Fetch two independent rows together. Each 256-thread group keeps the
  // same peer order. The barrier after partial stores also protects cache
  // reuse on the next pair. All rows share one start and one end epoch.
  constexpr int batch = 2;
  const int stride = blocks / kPostTiles;
  for (int first = lane; first < rows; first += batch * stride) {
    const int source = first + group * stride;
    if (group < batch && source < rows) {
      const int idx = (rank * rows + source) * (D / 4) + tile * 256 + t;
      cache[group][t] =
          __builtin_bit_cast(B4, (aiter::packed_reduce<P, 4, A>(inputs, idx)));
    }
    __syncthreads();
#pragma unroll 1
    for (int slot = 0; slot < batch; ++slot) {
      const int row = first + slot * stride;
      if (row >= rows)
        break;
      B4 v = residual[row * D + off];
      float k = post[row * 4 + group];
      B4 x = cache[slot][t];
      F4 a;
#pragma unroll
      for (int j = 0; j < 4; j += 2) {
        B2 b = pack(add_ordered(mul_ordered(k, fp(x[j])), fp(v[j])),
                    add_ordered(mul_ordered(k, fp(x[j + 1])), fp(v[j + 1])));
        v[j] = b[0];
        v[j + 1] = b[1];
        a[j] = fp(b[0]);
        a[j + 1] = fp(b[1]);
      }
      updated[row * D + off] = v;
      // Match the existing IPC kernel's gfx938 operand order for NaN payloads.
#pragma unroll
      for (int g = 0; g < 9; ++g) {
        float s = wave_sum<true>(ordered_dot(g == 8 ? a : w[g], a));
        if ((t & 63) == 63)
          sums[group][g][t / 64] = s;
      }
      __syncthreads();
      if (t < 9) {
        const float *p = sums[group][t];
        float s = add_ordered(p[3], add_ordered(p[2], add_ordered(p[0], p[1])));
        int dest = row * Splits + split;
        if (t == 8)
          squares[dest] = s;
        else
          partial[dest * 8 + t] = s;
      }
      __syncthreads();
    }
  }
#ifdef LIGHTOP_IPC_POST_FINISH
  __threadfence();
#endif
  if (signal) {
    const uint32_t done = start + 1;
    __scoped_atomic_store_n(&signals.signals[peer]->end[signal_slot][rank], done,
                            __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
  }
#ifdef LIGHTOP_IPC_POST_FINISH
  {
    // A row spans seven blocks. Publish the partials before the last
    // arrival releases the group. Reuse the counters only after this
    // collective completes on the communicator's single ordered stream.
    __shared__ unsigned ticket, extra;
    __syncthreads();
    if (!threadIdx.x) {
      if constexpr (Producers > 0)
        extra = 0;
      unsigned *count = z.counts + lane;
      unsigned prev = __hip_atomic_fetch_add(count, 1u, __ATOMIC_ACQ_REL,
                                             __HIP_MEMORY_SCOPE_AGENT);
      ticket = kPostTiles - 1 - prev;
      if (prev == kPostTiles - 1) {
        __hip_atomic_store(count, 0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
        if constexpr (Producers > 0) {
          if (lane + Producers < rows) {
            unsigned *flag = z.counts + stride + lane;
            extra = __hip_atomic_fetch_xor(flag, 1u, __ATOMIC_ACQ_REL,
                                           __HIP_MEMORY_SCOPE_AGENT);
          }
        }
      } else if (lane + ticket * stride < rows)
        while (__hip_atomic_load(count, __ATOMIC_ACQUIRE,
                                 __HIP_MEMORY_SCOPE_AGENT)) {
        }
    }
    __syncthreads();
    // The seven producers own up to seven rows per lane. If the helper
    // arrived first and relinquished its row, the last producer does both.
    const int row = lane + ticket * stride;
    if constexpr (Producers > 0) {
#pragma unroll 1
      for (int i = 0; i <= int(extra); ++i) {
        finish_local(z, i ? lane + Producers : row, updated, partial, squares);
        if (i < int(extra))
          __syncthreads();
      }
    } else if (row < rows)
      finish_local(z, row, updated, partial, squares);
  }
#endif
  if (signal) {
    const uint32_t done = start + 1;
    while (int32_t(__scoped_atomic_load_n(&local->end[signal_slot][peer],
                                          __ATOMIC_RELAXED,
                                          __MEMORY_SCOPE_DEVICE) -
                   done) < 0) {
    }
    if (peer == 0)
      local->_flag[signal_slot] = done;
  }
}
#ifdef LIGHTOP_IPC_POST_FINISH
} // namespace reduce_scatter
#endif
} // namespace

#ifndef LIGHTOP_IPC_POST_FINISH
extern "C" int lightop_ihc_ipc_post_max_blocks() { return aiter::kMaxBlocks; }

extern "C" int lightop_ihc_ipc_post_rows(
    aiter::CustomAllreduce *comm, void *pool, const B4 *residual,
    const float *post, const F4 *weight, B4 *updated, float *partial,
    float *squares, int rows, int grid_mode, hipStream_t stream) {
  if (rows < 1 || rows > INT32_MAX / (4 * D) || !comm ||
      comm->world_size_ != 4 || !comm->input_buffer.count(pool) || !residual ||
      !post || !weight || !updated || !partial || !squares)
    return hipErrorInvalidValue;
  const int limit = post_block_limit(grid_mode);
  const int blocks = rows * kPostTiles < limit ? rows * kPostTiles : limit;
  ipc_post_reduce_rows<<<blocks, 1024, 0, stream>>>(
      comm->get_buffer_RD(stream, pool), comm->sg_, comm->self_sg_, comm->rank_,
      residual, post, weight, updated, partial, squares, rows);
  return hipGetLastError();
}

extern "C" int lightop_ihc_ipc_post(aiter::CustomAllreduce *comm, void *pool,
                                   const B4 *residual, const float *post,
                                   const F4 *weight, B4 *updated,
                                   float *partial, float *squares, int rows,
                                   hipStream_t stream) {
  return lightop_ihc_ipc_post_rows(comm, pool, residual, post, weight, updated,
                                   partial, squares, rows, 0, stream);
}
#else
namespace {
template <int Producers> bool can_launch_tail(int cus) {
  int active = 0;
  return hipOccupancyMaxActiveBlocksPerMultiprocessor(
             &active, reduce_scatter::megaihc<Producers>, 1024, 0) == hipSuccess &&
         active > 0 && cus >= 64;
}

} // namespace

// The number of producers can increase without adding logical signal slots.
// Only the full-row kernel has been qualified for 63 producers on 64 CUs.
extern "C" int lightop_ihc_ipc_full_row_residency() {
  int active = 0;
  if (hipOccupancyMaxActiveBlocksPerMultiprocessor(
          &active, reduce_scatter::megaihc<>, 1024, 0) != hipSuccess)
    return 0;
  return active;
}

// Query once at setup, before capture. All normal kernels use the old ABI.
extern "C" int lightop_ihc_ipc_finish_capacity(int mode) {
  const int limit = post_block_limit(mode);
  int d, cus;
  if (limit < kMediumBlocks || hipGetDevice(&d) != hipSuccess ||
      hipDeviceGetAttribute(&cus, hipDeviceAttributeMultiprocessorCount, d) != hipSuccess)
    return limit;
  const bool ready = limit == kMediumBlocks ? can_launch_tail<kMediumBlocks>(cus)
                                            : can_launch_tail<kWideBlocks>(cus);
  return ready ? 64 : limit;
}

extern "C" int lightop_ihc_ipc_post_finish(
    aiter::CustomAllreduce *comm, void *pool, const B4 *residual,
    const float *post, const F4 *weight, B4 *updated, float *partial,
    float *squares, const float *scale, const float *base, const B8 *rms,
    B8 *output, Q8 *quant, float *out_s, float *gate, unsigned *counts,
    int rows, int grid_mode, float eps, float hc_eps, float mult,
    float norm_eps, hipStream_t stream) {
  const int limit = post_block_limit(grid_mode);
  if (rows < 1 || rows > 64 || limit < kMediumBlocks || !comm ||
      comm->world_size_ != 4 || !comm->input_buffer.count(pool) || !residual ||
      !post || !weight || !updated || !partial || !squares || !scale || !base ||
      !rms || !output || !quant || !out_s || !gate || !counts)
    return hipErrorInvalidValue;
  const int blocks = rows * kPostTiles < limit ? rows * kPostTiles : limit;
  PostFinish z = {scale, base,   rms, output, quant, out_s,
                  gate,  counts, eps, hc_eps, mult,  norm_eps};
  auto *peers = comm->get_buffer_RD(stream, pool);
  if (rows > limit && limit == kMediumBlocks)
    reduce_scatter::megaihc<kMediumBlocks><<<rows, 1024, 0, stream>>>(
        peers, comm->sg_, comm->self_sg_, comm->rank_, residual, post, weight,
        updated, partial, squares, rows, z);
  else if (rows > limit)
    reduce_scatter::megaihc<kWideBlocks><<<rows, 1024, 0, stream>>>(
        peers, comm->sg_, comm->self_sg_, comm->rank_, residual, post, weight,
        updated, partial, squares, rows, z);
  else
    reduce_scatter::megaihc<><<<blocks, 1024, 0, stream>>>(
        peers, comm->sg_, comm->self_sg_, comm->rank_, residual, post, weight,
        updated, partial, squares, rows, z);
  return hipGetLastError();
}
#endif
