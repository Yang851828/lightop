// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <hip/hip_runtime.h>
#include <custom_all_reduce.cuh>

namespace {
constexpr int kRanks = 4;
constexpr int kTop = 1024;
template <int N> using Vec = int __attribute__((ext_vector_type(N)));

__device__ inline int64_t read_id(const void *base, int row, int bytes) {
  if (bytes == sizeof(int64_t)) return static_cast<const int64_t *>(base)[row];
  return static_cast<const int *>(base)[row];
}

// Two tokens per compressed key. The output starts with the uncompressed
// suffix (up to three entries), followed by selected keys and -1 padding.
struct PageMap {
  const int *pages;
  const int64_t *owner;
  const int64_t *position;
  const void *location;
  const void *slot;
  int *keys;
  int *sizes;
  int batches, pitch, slots, limit, base, stride, loc_bytes, slot_bytes;

  template <int N>
  __device__ void store(int row, int lane, Vec<N> selection) const {
    if (!keys) return;
    constexpr int page_size = 32;
    constexpr int workers = kTop / N;
    const int64_t pos = position[row];
    const bool active = pos >= 0 && pos < limit && read_id(location, row, loc_bytes) > 0;
    const int length = active ? int(pos + 1) : 0;
    const int pairs = length / 2;
    const int tail = pairs == 0 ? length : 2 + length % 2;
    int *out = keys + int64_t(row) * stride;
    if (lane == 0) sizes[row] = tail + min(kTop, pairs);
    if (lane < tail) out[lane] = base + row * 3 + lane;
    for (int i = tail + kTop + lane; i < stride; i += workers) out[i] = -1;

    const int64_t batch = owner[row];
    const bool found = batch >= 0 && batch < batches;
    const int64_t id = found ? read_id(slot, int(batch), slot_bytes) : -1;
    const bool valid = id >= 0 && id < slots;
    Vec<N> mapped;
#pragma unroll
    for (int i = 0; i < N; ++i) {
      const int key = pairs > kTop ? selection[i] : lane * N + i;
      const int page = key / page_size;
      int value = -1;
      if (valid && unsigned(key) < unsigned(pairs) && page < pitch) {
        const int physical = pages[batch * pitch + page];
        const int64_t offset = int64_t(physical) * page_size + key % page_size;
        if (offset >= 0 && offset < base) value = int(offset);
      }
      mapped[i] = value;
    }
    __builtin_memcpy(out + tail + lane * N, &mapped, sizeof(mapped));
  }
};

struct LogicalOnly {
  template <int N>
  __device__ Vec<N> publish(int, int, Vec<N> ids) const { return ids; }
};

// Interleave peer reads across blocks. Synchronize once per signal slot,
// including blocks whose final row is padding on this rank.
template <int N, int Rows, class Finish>
__global__ __launch_bounds__(Rows * kTop / N) void gather_map(
    aiter::RankData *inputs, aiter::RankSignals signals, aiter::Signal *self,
    int rank, int shard, int total, Vec<N> *out, PageMap map, Finish finish) {
  constexpr int workers = kTop / N;
  const int lane = threadIdx.x % workers;
  aiter::start_sync<kRanks>(signals, self, rank);
  for (int i = Rows * blockIdx.x + threadIdx.x / workers; i < shard * kRanks;
       i += Rows * gridDim.x) {
    const int source = i % kRanks;
    const int local = i / kRanks;
    const int row = source * shard + local;
    if (row < total) {
      const auto *data = static_cast<const Vec<N> *>(inputs->ptrs[source]);
      const Vec<N> ids = data[local * workers + lane];
      out[row * workers + lane] = finish.template publish<N>(row, lane, ids);
      map.store<N>(row, lane, ids);
    }
  }
  aiter::end_sync<kRanks, true>(signals, self, rank);
}
}  // namespace

extern "C" int draft_pick_slots() { return aiter::kMaxBlocks; }

template<class Finish>
static int launch_gather(
    aiter::CustomAllreduce *comm, void *pool, int *logical, const int *pages,
    const int64_t *owners, const int64_t *positions, const void *locations,
    const void *slots, int *physical, int *lengths, int local, int rows,
    int requests, int cols, int table_rows, int table_width, int raw, int width,
    int loc_bytes, int slot_bytes, int capacity, hipStream_t stream, Finish finish) {
  if (!comm || comm->world_size_ != kRanks || !comm->input_buffer.count(pool) ||
      !logical || local <= 0 || local > 65535 || rows <= 0 || rows > local * kRanks ||
      capacity <= 0 || capacity > aiter::kMaxBlocks)
    return hipErrorInvalidValue;
  if (physical && (!pages || !owners || !positions || !locations || !slots ||
                   !lengths || requests <= 0 || cols <= 0 || table_rows <= 0 ||
                   table_width <= 0 || raw <= 0 || width < kTop + 3 ||
                   raw > INT32_MAX - rows * 3 || width > INT32_MAX - kTop ||
                   (slot_bytes != 4 && slot_bytes != 8) || (loc_bytes != 4 && loc_bytes != 8)))
    return hipErrorInvalidValue;
  PageMap m{pages, owners, positions, locations, slots, physical, lengths, requests,
        cols, table_rows, table_width, raw, width, loc_bytes, slot_bytes};
  auto *p = comm->get_buffer_RD(stream, pool);
  // Group two peers into one CTA before exhausting the signal slots.
  // A grid just above capacity would otherwise leave a serial tail.
  const int tiles = local * kRanks;
  if (tiles > capacity) {
    const int grid = std::min(capacity, tiles / 2);
    gather_map<4, 2><<<grid, kTop / 2, 0, stream>>>(
        p, comm->sg_, comm->self_sg_, comm->rank_, local, rows,
        reinterpret_cast<Vec<4> *>(logical), m, finish);
  } else {
    gather_map<2, 1><<<tiles, kTop / 2, 0, stream>>>(
        p, comm->sg_, comm->self_sg_, comm->rank_, local, rows,
        reinterpret_cast<Vec<2> *>(logical), m, finish);
  }
  return hipGetLastError();
}

extern "C" int draft_pick_gather(
    aiter::CustomAllreduce *comm, void *pool, int *logical, const int *pages,
    const int64_t *owners, const int64_t *positions, const void *locations,
    const void *slots, int *physical, int *lengths, int local, int rows,
    int requests, int cols, int table_rows, int table_width, int raw, int width,
    int loc_bytes, int slot_bytes, int capacity, hipStream_t stream) {
  return launch_gather(comm, pool, logical, pages, owners, positions, locations,
                       slots, physical, lengths, local, rows, requests, cols,
                       table_rows, table_width, raw, width, loc_bytes, slot_bytes,
                       capacity, stream, LogicalOnly{});
}
