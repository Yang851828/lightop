// SPDX-License-Identifier: Apache-2.0
// Consume the registered (score, token bits) pairs without materializing a
// separate all-gather. One wave owns a row through the entire vote.
#include <cstdint>
#include <hip/hip_bfloat16.h>
#include <hip/hip_runtime.h>
#include <custom_all_reduce.cuh>

namespace {
struct Output {
  const hip_bfloat16 *embedding, *projected;
  hip_bfloat16 *code;
  int64_t *draft;
  const int *lengths;
  int rows, steps, step, dim, vocab;
  int64_t stride;
};

template<int Ranks, bool Local>
__device__ __forceinline__ void select_row(
    const aiter::RankData *peers, const int2 *local, Output out, int row) {
  const int lane = threadIdx.x;
  if (out.lengths && !out.lengths[row]) {
    for (int j = lane; j <= out.steps; j += 64)
      out.draft[row * (out.steps + 1) + j] = 0;
    return;
  }
  int2 pair{};
  if (lane < Ranks) {
    if constexpr (Local)
      pair = local[lane * out.rows + row];
    else
      pair = static_cast<const int2 *>(peers->ptrs[lane])[row];
  }

  // Scan in rank order, even for equal scores or all negative infinity.
  float best = __int_as_float(__shfl(pair.x, 0, 64));
  int winner = 0;
#pragma unroll
  for (int i = 1; i < Ranks; ++i) {
    const float score = __int_as_float(__shfl(pair.x, i, 64));
    if (score > best) {
      best = score;
      winner = i;
    }
  }
  const int token = __shfl(pair.y, winner, 64);
  if (!lane) out.draft[row * (out.steps + 1) + out.step] = token;
  if (out.step == out.steps) return;
  const int64_t offset = (row * out.steps + out.step) * out.stride;
  const bool live = unsigned(token) < unsigned(out.vocab);
  for (int j = lane; j < out.dim; j += 64) {
    const float prev = live ? float(out.embedding[int64_t(token) * out.dim + j]) : 0.f;
    out.code[row * out.dim + j] = hip_bfloat16(prev * float(out.projected[offset + j]));
  }
}

template<int Ranks>
__global__ __launch_bounds__(64) void gather_select(
    aiter::RankData *peers, aiter::RankSignals signals, aiter::Signal *self,
    int rank, Output out) {
  aiter::start_sync<Ranks>(signals, self, rank);
  for (int row = blockIdx.x; row < out.rows; row += gridDim.x)
    select_row<Ranks, false>(peers, nullptr, out, row);
  // No peer may reuse its output tile until all readers have finished.
  aiter::end_sync<Ranks, true>(signals, self, rank);
}

#ifdef LIGHTOP_DRAFT_LOCAL_TEST
template<int Ranks>
__global__ __launch_bounds__(64) void select_local(const int2 *pairs, Output out) {
  for (int row = blockIdx.x; row < out.rows; row += gridDim.x)
    select_row<Ranks, true>(nullptr, pairs, out, row);
}
#endif
}  // namespace

extern "C" int draft_select_slots() { return aiter::kMaxBlocks; }

extern "C" int draft_select(
    aiter::CustomAllreduce *comm, void *pool, const hip_bfloat16 *embedding,
    const hip_bfloat16 *projected, hip_bfloat16 *code, int64_t *draft,
    const int *lengths, int ranks, int rows, int steps, int step, int dim, int vocab, int blocks,
    int64_t stride, hipStream_t stream) {
  if (!pool || !embedding || !projected || !code || !draft ||
      (ranks != 2 && ranks != 4) || rows < 1 || rows > 128 ||
      blocks < 1 || blocks > rows || blocks > aiter::kMaxBlocks ||
      (lengths && step != steps) || steps < 1 || steps > 128 || step < 1 || step > steps || dim < 1 ||
      dim > 65536 || vocab < 1 || stride < dim)
    return hipErrorInvalidValue;
  const Output out{embedding, projected, code, draft, lengths, rows, steps, step, dim, vocab, stride};
#ifdef LIGHTOP_DRAFT_LOCAL_TEST
  if (comm) return hipErrorInvalidValue;
  if (ranks == 4)
    select_local<4><<<blocks, 64, 0, stream>>>(static_cast<const int2 *>(pool), out);
  else
    select_local<2><<<blocks, 64, 0, stream>>>(static_cast<const int2 *>(pool), out);
#else
  if (!comm || comm->world_size_ != ranks || !comm->input_buffer.count(pool))
    return hipErrorInvalidValue;
  auto *peers = comm->get_buffer_RD(stream, pool);
  if (ranks == 4)
    gather_select<4><<<blocks, 64, 0, stream>>>(
        peers, comm->sg_, comm->self_sg_, comm->rank_, out);
  else
    gather_select<2><<<blocks, 64, 0, stream>>>(
        peers, comm->sg_, comm->self_sg_, comm->rank_, out);
#endif
  return hipGetLastError();
}
