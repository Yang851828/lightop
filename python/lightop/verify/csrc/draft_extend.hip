// SPDX-License-Identifier: Apache-2.0
// Four-way collectives on registered AITER input buffers.
#include "draft_gather.cuh"
#include "draft_reduce.cuh"

namespace {
using B8 = uint16_t __attribute__((ext_vector_type(8)));
using B2 = uint16_t __attribute__((ext_vector_type(2)));

// All strides here are in vectors of eight BF16s. Inputs can be narrow
// views of the packed projections and need not have compact rows.
struct Ring {
  const B8 *input;
  B8 *state;
  int width, stride;

  __device__ void write(int q, int64_t dest, int lane, int threads) const {
    for (int i = lane; i < width; i += threads)
      state[dest * width + i] = input[int64_t(q) * stride + i];
  }
};

struct Extend {
  Ring attn, index;
  const void *slots;
  const int64_t *prefix, *accepted;
  const int *counts;
  int slot_bytes, capacity, window, steps;

  // Each row is visited by exactly one group of lanes. Only the most
  // recent window of accepted rows can update the continuation state.
  template<int N>
  __device__ Vec<N> publish(int q, int lane, Vec<N> ids) const {
    int batch = q / steps;
    int step = q % steps;
    int64_t length = accepted[batch];
    if (step < length && length - step <= window) {
      int64_t slot = read_id(slots, batch, slot_bytes);
      if (slot > 0 && slot < capacity && prefix[batch] >= 0) {
        int64_t dest = slot * window + (prefix[batch] % window + int64_t(step)) % window;
        attn.write(q, dest, lane, kTop / N);
        index.write(q, dest, lane, kTop / N);
      }
    }
    // Keep the physical page mapping private to the attention kernel.
    // Public IDs for short prefixes are consecutive with -1 padding.
    int count = counts[q];
    if (count <= kTop) {
#pragma unroll
      for (int i = 0; i < N; ++i) {
        int col = lane * N + i;
        ids[i] = col < count ? col : -1;
      }
    }
    return ids;
  }
};

__device__ __forceinline__ float fp(uint16_t x) {
  return __uint_as_float(unsigned(x) << 16);
}

__device__ __forceinline__ B2 pack(float a, float b) {
  unsigned bits;
  asm("v_cvt_pk_bf16_f32 %0, %1, %2" : "=v"(bits) : "v"(a), "v"(b));
  return __builtin_bit_cast(B2, bits);
}

// Start at the owning rank, sum
// in FP32, and round to BF16 before the add-RMS operation.
template<class Peers>
__device__ __forceinline__ void reduce_norm_row(
    const Peers &peers, int rank, const B8 *residual, const B8 *gamma, B8 *out,
    B8 *updated, int row, int rows, int cols, float eps) {
  using P = opus::vector_t<opus::bf16_t, 8>;
  using A = opus::vector_t<float, 8>;
  int tid = threadIdx.x, width = cols / 8;
  int index = row * width + tid;
  B8 gain;
  float values[8], sum = 0.f;
  if (tid < width) {
    const P *ptrs[kRanks];
#pragma unroll
    for (int i = 0; i < kRanks; ++i)
      ptrs[i] = reinterpret_cast<const P *>(peers.ptrs[(rank + i) % kRanks]);
    const B8 res = residual[index];
    gain = gamma[tid];
    const B8 x = __builtin_bit_cast(
        B8, (aiter::packed_reduce<P, kRanks, A>(ptrs, rank * rows * width + index)));
#pragma unroll
    for (int j = 0; j < 8; ++j)
      values[j] = fp(x[j]) + fp(res[j]);
    sum = draft::lane_squares(values);
  }
  const float inv = draft::block_inv(sum, cols, eps);
  if (tid < width) {
    B8 res, y;
#pragma unroll
    for (int j = 0; j < 8; j += 2) {
      B2 r = pack(values[j], values[j + 1]);
      B2 z = pack(values[j] * inv * fp(gain[j]),
                  values[j + 1] * inv * fp(gain[j + 1]));
      res[j] = r[0];
      res[j + 1] = r[1];
      y[j] = z[0];
      y[j + 1] = z[1];
    }
    updated[index] = res;
    out[index] = y;
  }
}

__global__ __launch_bounds__(1024) void scatter_add_rms(
    aiter::RankData *peers, aiter::RankSignals signals, aiter::Signal *self,
    int rank, const B8 *residual, const B8 *gamma, B8 *out, B8 *updated,
    int rows, int cols, float eps) {
  aiter::start_sync<kRanks>(signals, self, rank);
  for (int row = blockIdx.x; row < rows; row += gridDim.x) {
    reduce_norm_row(*peers, rank, residual, gamma, out, updated, row, rows, cols, eps);
    __syncthreads();
  }
  aiter::end_sync<kRanks, true>(signals, self, rank);
}

// Normalize only the selected rows.
// Keep the original FP32 soft-clamp and its BF16 rounding point before
// LightOp's eight-element lane sums, including for saturated activations.
__global__ __launch_bounds__(1024) void last_norm(
    const B8 *x, const int64_t *indices, const B8 *gamma, B8 *out,
    int rows, int cols, float eps, float cap, float inv_cap) {
  const int tid = threadIdx.x, width = cols / 8;
  int64_t src = indices[blockIdx.x];
  if (src < 0) src += rows;
  if (src < 0 || src >= rows) {
    if (tid < width) out[blockIdx.x * width + tid] = B8{};
    return;
  }
  B8 a, w;
  float sum = 0.f;
  if (tid < width) {
    a = x[src * width + tid];
    w = gamma[tid];
#pragma unroll
    for (int i = 0; i < 8; i += 2) {
      B2 c = pack(cap * tanhf(fp(a[i]) * inv_cap),
                  cap * tanhf(fp(a[i + 1]) * inv_cap));
      a[i] = c[0];
      a[i + 1] = c[1];
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      float v = fp(a[i]);
      sum += v * v;
    }
  }
  float inv = draft::block_inv(sum, cols, eps);
  if (tid < width) {
    B8 y;
#pragma unroll
    for (int i = 0; i < 8; i += 2) {
      B2 r = pack(fp(a[i]) * inv * fp(w[i]),
                  fp(a[i + 1]) * inv * fp(w[i + 1]));
      y[i] = r[0];
      y[i + 1] = r[1];
    }
    out[blockIdx.x * width + tid] = y;
  }
}

__device__ __forceinline__ B8 add(B8 x, B8 y) {
  B8 result;
#pragma unroll
  for (int i = 0; i < 8; i += 2) {
    B2 pair = pack(fp(x[i]) + fp(y[i]), fp(x[i + 1]) + fp(y[i + 1]));
    result[i] = pair[0];
    result[i + 1] = pair[1];
  }
  return result;
}

template<class Peers>
__device__ __forceinline__ void pull(
    const Peers &peers, B8 *out, int count, int first, int stride) {
  for (int i = first; i < count; i += stride) {
#pragma unroll
    for (int peer = 0; peer < kRanks; ++peer)
      out[peer * count + i] = static_cast<const B8 *>(peers.ptrs[peer])[i];
  }
}

// Block b publishes and reads the same indices on all four ranks. Release
// the registered staging buffer before pulling from peers, and keep the
// result in private storage so the next collective can immediately reuse it.
__global__ __launch_bounds__(256) void add_gather(
    aiter::RankData *peers, aiter::RankSignals signals, aiter::Signal *self,
    int rank, B8 *pool, const B8 *x, const B8 *residual, B8 *out, int count) {
  int first = blockIdx.x * blockDim.x + threadIdx.x;
  int stride = gridDim.x * blockDim.x;
  for (int i = first; i < count; i += stride)
    pool[i] = add(x[i], residual[i]);
  // All producer stores precede the signal. Unlike start_sync, non-final
  // end_sync performs system-scope release and a matching peer acquire.
  aiter::end_sync<kRanks, false>(signals, self, rank);
  pull(*peers, out, count, first, stride);
  // Keep release semantics for both signals. A slow peer may first see
  // the later counter in the same slot when waiting for publication.
  aiter::end_sync<kRanks, false>(signals, self, rank);
}
} // namespace

extern "C" int draft_pick_commit(
    aiter::CustomAllreduce *comm, void *pool, int *logical, const int *pages,
    const int64_t *owners, const int64_t *positions, const void *locations,
    const void *slots, int *physical, int *lengths, int local, int rows,
    int requests, int cols, int table_rows, int table_width, int raw, int width,
    int loc_bytes, int slot_bytes, int capacity, const Extend *state,
    hipStream_t stream) {
  if (!state || !state->accepted || !state->slots || !state->counts || !state->prefix ||
      state->steps < 1 || rows % state->steps || state->window < 1 ||
      (state->slot_bytes != 4 && state->slot_bytes != 8))
    return hipErrorInvalidValue;
  return launch_gather(comm, pool, logical, pages, owners, positions, locations,
                       slots, physical, lengths, local, rows, requests, cols,
                       table_rows, table_width, raw, width, loc_bytes, slot_bytes,
                       capacity, stream, *state);
}

extern "C" int draft_scatter_add_rms(
    aiter::CustomAllreduce *comm, void *pool, const B8 *residual,
    const B8 *gamma, B8 *out, B8 *updated, int rows, int cols, int capacity,
    float eps, hipStream_t stream) {
  if (!comm || comm->world_size_ != kRanks || !comm->input_buffer.count(pool) ||
      rows < 1 || cols <= 4096 || cols >= 8192 || cols % 8 ||
      capacity < 1 || capacity > aiter::kMaxBlocks)
    return hipErrorInvalidValue;
  auto *p = comm->get_buffer_RD(stream, pool);
  scatter_add_rms<<<std::min(rows, capacity), 1024, 0, stream>>>(
      p, comm->sg_, comm->self_sg_, comm->rank_, residual, gamma, out, updated,
      rows, cols, eps);
  return hipGetLastError();
}

extern "C" int draft_last_norm(
    const B8 *x, const int64_t *indices, const B8 *gamma, B8 *out,
    int rows, int cols, int selected, float eps, float cap, float inv_cap, hipStream_t stream) {
  if (!x || !indices || !gamma || !out || !(eps > 0.f) || selected < 1 ||
      rows <= selected || rows > 64 || cols <= 4096 || cols >= 8192 || cols % 8)
    return hipErrorInvalidValue;
  last_norm<<<selected, 1024, 0, stream>>>(x, indices, gamma, out, rows, cols, eps, cap, inv_cap);
  return hipGetLastError();
}

extern "C" int draft_add_gather(
    aiter::CustomAllreduce *comm, B8 *pool, const B8 *x, const B8 *residual,
    B8 *out, int count, int capacity, hipStream_t stream) {
  if (!comm || comm->world_size_ != kRanks || !comm->input_buffer.count(pool) ||
      count < 1 || capacity < 1 || capacity > aiter::kMaxBlocks)
    return hipErrorInvalidValue;
  auto *p = comm->get_buffer_RD(stream, pool);
  add_gather<<<std::min((count + 255) / 256, capacity), 256, 0, stream>>>(
      p, comm->sg_, comm->self_sg_, comm->rank_, pool, x, residual, out, count);
  return hipGetLastError();
}

namespace {
// A wave votes for eight rows. Each eight-lane group owns both candidates
// from the same row on each of the four TP ranks.
constexpr int kCandidates = 2 * kRanks;
constexpr int kVoteRows = 64 / kCandidates;

__device__ __forceinline__ void stage_candidates(
    int2 *pool, const int2 *owned, int rows) {
  const int side = threadIdx.x % kCandidates;
  if (side < 2) {
    for (int row = blockIdx.x * kVoteRows + threadIdx.x / kCandidates;
         row < rows; row += gridDim.x * kVoteRows) {
      const int i = side * rows + row;
      pool[i] = owned[i];
    }
  }
}

template<class Peers>
__device__ __forceinline__ void pick_candidates(
    const Peers &peers, int64_t *ids, int rows) {
  const int lane = threadIdx.x % kCandidates;
  const auto *base = static_cast<const int2 *>(peers.ptrs[lane / 2]);
  for (int row = blockIdx.x * kVoteRows + threadIdx.x / kCandidates;
       row < rows; row += gridDim.x * kVoteRows) {
    const int2 pair = base[(lane % 2) * rows + row];
    float best = __int_as_float(pair.x);
    int winner = pair.y;
    // Prefer the smallest global token ID on equal scores.
#pragma unroll
    for (int delta = kCandidates / 2; delta; delta >>= 1) {
      const float score = __shfl_xor(best, delta, kCandidates);
      const int token = __shfl_xor(winner, delta, kCandidates);
      if (score > best || (score == best && token < winner)) {
        best = score;
        winner = token;
      }
    }
    if (lane == 0) ids[row] = winner;
  }
}

__global__ __launch_bounds__(64) void vote_candidates(
    aiter::RankData *peers, aiter::RankSignals signals, aiter::Signal *self,
    int rank, int2 *pool, const int2 *owned, int64_t *ids, int rows) {
  stage_candidates(pool, owned, rows);
  // Publish only the rows owned by this block. All ranks use the same grid.
  aiter::end_sync<kRanks, false>(signals, self, rank);
  pick_candidates(*peers, ids, rows);
  // As in add_gather, this signal can overtake the first on a slow peer.
  aiter::end_sync<kRanks, false>(signals, self, rank);
}
} // namespace

extern "C" int draft_vote(
    aiter::CustomAllreduce *comm, int2 *pool, const int2 *owned, int64_t *ids,
    int rows, int capacity, hipStream_t stream) {
  if (!comm || comm->world_size_ != kRanks || !comm->input_buffer.count(pool) ||
      !owned || !ids || rows < 1 || rows >= (1 << 29) ||
      capacity < 1 || capacity > aiter::kMaxBlocks)
    return hipErrorInvalidValue;
  auto *p = comm->get_buffer_RD(stream, pool);
  const int blocks = std::min((rows + kVoteRows - 1) / kVoteRows, capacity);
  vote_candidates<<<blocks, 64, 0, stream>>>(
      p, comm->sg_, comm->self_sg_, comm->rank_, pool, owned, ids, rows);
  return hipGetLastError();
}

#ifdef LIGHTOP_DRAFT_LOCAL_TEST
namespace {
__global__ void map_local(PageMap map, const Vec<4> *ids) {
  int row = blockIdx.x;
  int lane = threadIdx.x;
  map.store<4>(row, lane, ids[row * (kTop / 4) + lane]);
}

struct Local {
  const B8 *ptrs[kRanks];
  __device__ Local(const B8 *x, int count) {
#pragma unroll
    for (int rank = 0; rank < kRanks; ++rank)
      ptrs[rank] = x + rank * count;
  }
};

__global__ __launch_bounds__(1024) void scatter_local(
    const B8 *x, const B8 *skip, const B8 *weight, B8 *out, B8 *updated,
    int rows, int cols, float eps) {
  int rank = blockIdx.y, offset = rank * rows * (cols / 8);
  Local peers(x, kRanks * rows * (cols / 8));
  reduce_norm_row(peers, rank, skip + offset, weight, out + offset,
                  updated + offset, blockIdx.x, rows, cols, eps);
}

__global__ void gather_local(
    const B8 *x, const B8 *residual, B8 *pool, B8 *out, int count) {
  int first = blockIdx.x * blockDim.x + threadIdx.x;
  int stride = gridDim.x * blockDim.x;
  for (int i = first; i < kRanks * count; i += stride)
    pool[i] = add(x[i], residual[i]);
  __syncthreads();
  pull(Local(pool, count), out, count, first, stride);
}

template<int N>
__global__ void publish_local(Extend state, const Vec<N> *src, Vec<N> *dst) {
  int q = blockIdx.x;
  int index = q * (kTop / N) + threadIdx.x;
  dst[index] = state.publish<N>(q, threadIdx.x, src[index]);
}
} // namespace

extern "C" int test_map(const int *pages, const int64_t *owners, const int64_t *pos,
                        const int *loc, const int *slots, int *keys, int *sizes,
                        const Vec<4> *ids, int rows, int batches, int pitch,
                        int limit, int base, int width, hipStream_t stream) {
  PageMap map{pages, owners, pos, loc, slots, keys, sizes, batches, pitch,
              batches, limit, base, width, 4, 4};
  map_local<<<rows, kTop / 4, 0, stream>>>(map, ids);
  return hipGetLastError();
}

extern "C" int test_scatter(const B8 *x, const B8 *skip, const B8 *weight,
                            B8 *out, B8 *updated, int rows, int cols, float eps,
                            hipStream_t stream) {
  scatter_local<<<dim3(rows, kRanks), 1024, 0, stream>>>(
      x, skip, weight, out, updated, rows, cols, eps);
  return hipGetLastError();
}

extern "C" int test_gather(const B8 *x, const B8 *residual, B8 *pool,
                           B8 *out, int count, hipStream_t stream) {
  gather_local<<<1, 256, 0, stream>>>(x, residual, pool, out, count);
  return hipGetLastError();
}

extern "C" int test_publish(const Extend *state, const void *ids, void *out,
                            int rows, int n, hipStream_t stream) {
  if (n == 2)
    publish_local<2><<<rows, kTop / 2, 0, stream>>>(
        *state, static_cast<const Vec<2> *>(ids), static_cast<Vec<2> *>(out));
  else
    publish_local<4><<<rows, kTop / 4, 0, stream>>>(
        *state, static_cast<const Vec<4> *>(ids), static_cast<Vec<4> *>(out));
  return hipGetLastError();
}

namespace {
__global__ void vote_local(const int2 *owned, int2 *pool, int64_t *ids, int rows) {
  aiter::RankData peers;
#pragma unroll
  for (int r = 0; r < kRanks; ++r) {
    const int start = r * 2 * rows;
    stage_candidates(pool + start, owned + start, rows);
    peers.ptrs[r] = pool + start;
  }
  __syncthreads();
  pick_candidates(peers, ids, rows);
}
} // namespace

extern "C" int test_vote(const int2 *owned, int2 *pool, int64_t *ids, int rows,
                         int blocks, hipStream_t stream) {
  vote_local<<<blocks, 64, 0, stream>>>(owned, pool, ids, rows);
  return hipGetLastError();
}

#endif
