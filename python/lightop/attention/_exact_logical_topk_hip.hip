// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
//
// Exact FP32 logical TopK HIP kernel for gfx938 (variable-length ragged rows).
//
// Preserves exact IEEE-754 total bit order (including -0.0, +/-Inf, NaNs) and
// deterministic smallest-logical-ID tie-breaking, padding with -1 when
// ends[row] < k.
//
// Key optimizations:
//   - 24-bit (3-digit) register-only radix proposal with 2-bin wave ballot
//     histogram aggregation + 3584-entry LDS staging (28.6 KB LDS -> 2 blocks/CU).
//   - Signed-int32 Quad-max fast-reject scan when pivot >= +0.0 (exact IEEE-754
//     total order for all 2^32 bit patterns, skipping >95% of quads in 3 ops).
//   - Strict greater-than (v > pivot) vs equal (v == pivot) split: when
//     gt < k <= gt + eq (e.g. ReLU'd sparse scores or zero plateaus), resolves
//     exact smallest-ID ties in a single ascending chunked scan.
//   - Unique-digit early exit (`s.tied == 1`) + hardware `mbcnt` wave-compacted
//     output writes in LDS `finish_cached`.
//   - Anti-degradation 2-pass 11-bit coarse histogram fallback (2048 bins = 8 KB
//     LDS aliased over `s.keys`, zero extra LDS) with 11-bit/10-bit refinement
//     for extreme narrow clusters/ties, replacing 5-to-9-pass 8-bit fallback.

#include <cstdint>
#include <hip/hip_runtime.h>

namespace {

using U32 = uint32_t;
using I32 = int32_t;
using Quad = U32 __attribute__((ext_vector_type(4)));

constexpr int kThreads = 1024;
constexpr int kCapacity = 3584;     // 3584 * 8B = 28.6 KB LDS -> 2 blocks/CU
constexpr int kSamples = 4 * kThreads;

struct Shared {
  U32 hist[256];
  U32 keys[kCapacity];
  U32 ids[kCapacity];
  int gt_count;
  int eq_count;
  int count;
  int rank;
  int tied;
  U32 cut;
  U32 unique_val;
};

__device__ __forceinline__ U32 ordered(U32 bits) {
  return (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
}

// Collapses up to 2 dominant bins per wave via ballot (32x-64x fewer LDS atomics
// on Gaussian 2-bin and ReLU/tie 1-bin distributions).
__device__ __forceinline__ void wave_hist_add(U32 *hist, U32 bin, bool active) {
  uint64_t rem = __ballot(active);
  if (rem == 0ull) return;
  const int lane = threadIdx.x & 63;
#pragma unroll
  for (int iter = 0; iter < 2; ++iter) {
    const int leader = __builtin_ctzll(rem);
    const U32 b = __shfl(bin, leader, 64);
    const uint64_t match = __ballot(active && (bin == b)) & rem;
    if (lane == leader) atomicAdd(hist + b, static_cast<U32>(__popcll(match)));
    rem &= ~match;
    if (rem == 0ull) return;
  }
  if ((rem >> lane) & 1ull) atomicAdd(hist + bin, 1u);
}

__device__ __forceinline__ void clear_hist(Shared &s) {
  __syncthreads();
  if (threadIdx.x < 256) s.hist[threadIdx.x] = 0;
  __syncthreads();
}

__device__ __forceinline__ void choose_digit(Shared &s, int shift) {
  __syncthreads();
  const int tid = threadIdx.x;
  if (tid < 64) {
    const int rank = s.rank;
    const int first = 255 - 4 * tid;
    int freq[4];
    int total = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      freq[i] = static_cast<int>(s.hist[first - i]);
      total += freq[i];
    }
    int scan = total;
#pragma unroll
    for (int delta = 1; delta < 64; delta <<= 1) {
      const int prev = __shfl_up(scan, delta, 64);
      if (tid >= delta) scan += prev;
    }
    int need = rank - (scan - total);
    if (need > 0 && need <= total) {
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        if (need > 0 && need <= freq[i]) {
          s.cut |= U32(first - i) << shift;
          s.tied = freq[i];
          s.rank = need;
        }
        need -= freq[i];
      }
    }
  }
  __syncthreads();
}

// For long 128K prefill rows only, estimate a lower cut with one histogram
// anchored on the sample maximum. Only the population check on the full row
// can accept the proposal. A saturated or unrepresentative sample is safe.
__device__ __forceinline__ U32 propose_prefill(const U32 (&values)[4], Shared &s) {
  const int tid = threadIdx.x;
  if (!tid) s.unique_val = 0;
  __syncthreads();
  U32 peak = max(max(values[0], values[1]), max(values[2], values[3]));
#pragma unroll
  for (int d = 32; d; d >>= 1) peak = max(peak, __shfl_xor(peak, d, 64));
  if ((tid & 63) == 0) atomicMax(&s.unique_val, peak);
  clear_hist(s);
  constexpr int shift = 18;
  const U32 last = s.unique_val >> shift;
  const U32 base = last - min(255u, last);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const U32 bin = values[i] >> shift;
    if (bin >= base) atomicAdd(&s.hist[bin - base], 1u);
  }
  choose_digit(s, shift);
  return (base << shift) + s.cut;
}

template <bool Prefill>
__device__ __forceinline__ U32 propose(const U32 *p, int n, int k, Shared &s) {
  constexpr int kGroup = 8;
  const int tid = threadIdx.x;
  const int group = tid / kGroup;
  const int64_t pos =
      (int64_t(group) * (int64_t(n) - 4 * kGroup) / (kThreads / kGroup)) & ~int64_t(3);
  const Quad pack = reinterpret_cast<const Quad *>(p + pos)[tid % kGroup];
  U32 values[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) values[i] = ordered(pack[i]);
  if (!tid) {
    const int target = min(k + max(k / 3, 416), kCapacity - 256);
    int r = 1 + static_cast<int>((int64_t(target) * kSamples - 1) / n);
    if (r < 1) r = 1;
    if (r > kSamples) r = kSamples;
    s.rank = r;
    s.cut = 0;
  }
  if constexpr (Prefill) {
    if (n >= 57344) return propose_prefill(values, s);
  }
  for (int shift = 24; shift >= 8; shift -= 8) {
    clear_hist(s);
    const U32 cut = s.cut;
    const U32 mask = (shift == 24) ? 0u : (~(0xffffffffu >> (24 - shift)));
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      wave_hist_add(s.hist, (values[i] >> shift) & 255u, (values[i] & mask) == cut);
    }
    choose_digit(s, shift);
  }
  return s.cut;
}

__device__ __forceinline__ void emit_selected(
    int n, int *out, Shared &s, U32 boundary, U32 min_inv_id) {
  const int tid = threadIdx.x;
  const int lane = tid & 63;
  const int n_round = (n + kThreads - 1) & ~(kThreads - 1);
  for (int i = tid; i < n_round; i += kThreads) {
    bool take = false;
    U32 col = 0;
    if (i < n) {
      const U32 x = s.keys[i];
      col = s.ids[i];
      take = (x > boundary) || (x == boundary && ~col >= min_inv_id);
    }
    const uint64_t bm = __ballot(take);
    if (bm != 0ull) {
      int base = 0;
      if (lane == 0) base = atomicAdd(&s.count, static_cast<int>(__popcll(bm)));
      base = __builtin_amdgcn_readfirstlane(base);
      if (take) {
        const int off = static_cast<int>(
            __mbcnt_hi(static_cast<U32>(bm >> 32), __mbcnt_lo(static_cast<U32>(bm), 0u)));
        out[base + off] = static_cast<int>(col);
      }
    }
  }
}

// Accepted candidates are strictly above pivot. Select the 15-bit interval
// containing rank k, then rank ONLY that interval with all 32 bits and the
// original column IDs. Fall back before changing any keys or writing output
// if the last bin saturates or more than one wave is needed.
__device__ __forceinline__ bool finish_prefill(
    int n, int k, U32 pivot, int *out, Shared &s) {
  constexpr int shift = 15;
  const int tid = threadIdx.x;
  if (!tid) {
    s.rank = k;
    s.count = 0;
    s.cut = 0;
  }
  clear_hist(s);
  for (int i = tid; i < n; i += kThreads) {
    atomicAdd(&s.hist[min(255u, (s.keys[i] - pivot) >> shift)], 1u);
  }
  choose_digit(s, 0);
  const U32 bin = s.cut;
  const int size = s.tied;
  const int rank = s.rank;
  if (bin == 255 || size > 64) return false;

  // Now use two non-overlapping 64-entry regions of the old histogram.
  __syncthreads();
  for (int i = tid; i < n; i += kThreads) {
    if (((s.keys[i] - pivot) >> shift) == bin) {
      const int pos = atomicAdd(&s.count, 1);
      s.hist[pos] = s.keys[i];
      s.hist[pos + 64] = s.ids[i];
    }
  }
  __syncthreads();
  if (tid < 64) {
    const int src = min(tid, size - 1);
    const U32 key = s.hist[src];
    const U32 id = s.hist[src + 64];
    int better = 0;
    for (int i = 0; i < size; ++i) {
      const U32 other = __shfl(key, i, 64);
      const U32 col = __shfl(id, i, 64);
      better += other > key || (other == key && col < id);
    }
    if (tid < size && better == rank - 1) {
      s.unique_val = key;
      s.cut = id;
    }
    if (!tid) s.count = 0;
  }
  __syncthreads();
  emit_selected(n, out, s, s.unique_val, ~s.cut);
  return true;
}

__device__ __forceinline__ void finish_cached(int n, int k, int *out, Shared &s) {
  const int tid = threadIdx.x;
  const int n_round = (n + kThreads - 1) & ~(kThreads - 1);
  __syncthreads();
  if (!tid) {
    s.cut = 0;
    s.rank = k;
    s.count = 0;
    s.tied = n;
  }
  bool hit_unique = false;
  for (int shift = 24; shift >= 0; shift -= 8) {
    clear_hist(s);
    const U32 prefix = s.cut;
    const U32 mask = (shift == 24) ? 0u : (~(0xffffffffu >> (24 - shift)));
    for (int i = tid; i < n_round; i += kThreads) {
      const bool ok = (i < n) && ((s.keys[i] & mask) == prefix);
      wave_hist_add(s.hist, ok ? ((s.keys[i] >> shift) & 255u) : 0u, ok);
    }
    choose_digit(s, shift);
    if (s.tied == 1 && shift > 0) {
      const U32 pfx2 = s.cut;
      const U32 m2 = ~((1u << shift) - 1u);
      for (int i = tid; i < n; i += kThreads) {
        if ((s.keys[i] & m2) == pfx2) s.unique_val = s.keys[i];
      }
      __syncthreads();
      hit_unique = true;
      break;
    }
  }
  const U32 boundary = hit_unique ? s.unique_val : s.cut;
  U32 min_inv_id = 0;
  if (s.tied > s.rank) {
    __syncthreads();
    if (!tid) s.cut = 0;
    bool hit_unique_id = false;
    for (int shift = 24; shift >= 0; shift -= 8) {
      clear_hist(s);
      const U32 prefix = s.cut;
      const U32 mask = (shift == 24) ? 0u : (~(0xffffffffu >> (24 - shift)));
      for (int i = tid; i < n_round; i += kThreads) {
        const bool ok = (i < n) && (s.keys[i] == boundary) && ((~s.ids[i] & mask) == prefix);
        wave_hist_add(s.hist, ok ? ((~s.ids[i] >> shift) & 255u) : 0u, ok);
      }
      choose_digit(s, shift);
      if (s.tied == 1 && shift > 0) {
        const U32 pfx2 = s.cut;
        const U32 m2 = ~((1u << shift) - 1u);
        for (int i = tid; i < n; i += kThreads) {
          if (s.keys[i] == boundary && ((~s.ids[i] & m2) == pfx2)) s.unique_val = ~s.ids[i];
        }
        __syncthreads();
        hit_unique_id = true;
        break;
      }
    }
    min_inv_id = hit_unique_id ? s.unique_val : s.cut;
  }
  emit_selected(n, out, s, boundary, min_inv_id);
}

// 2-pass 11-bit coarse-histogram fallback (aliased into s.keys[0..2047], 0 extra LDS).
// Resolves normal long-tail fallbacks in 2 HBM passes (vs 5-9 passes in 8-bit radix);
// refines narrow clusters/ties via Level 1 (11-bit) and Level 2 (10-bit) + ascending scan.
// Returns true if candidates were staged in s.keys/s.ids for finish_cached.
__device__ __forceinline__ bool coarse_fallback_prep(
    const U32 *p, int n, int k, int *out, Shared &s,
    int &staged_n, int &staged_k, int &out_off) {
  const int tid = threadIdx.x;
  const int lane = tid & 63;
  const int wave = tid >> 6;
  const bool aligned = ((reinterpret_cast<uintptr_t>(p) & 15u) == 0u);
  const int n4 = n >> 2;

  U32 prefix = 0u;
  U32 mask = 0u;
  int gt_acc = 0;
  int sel_shift = 21;
  U32 sel_hi = 0u;
  int sel_cnt = 0;
  bool stage_ready = false;

  for (int level = 0; level < 3; ++level) {
    const int shift = (level == 0) ? 21 : ((level == 1) ? 10 : 0);
    const int num_bins = (level < 2) ? 2048 : 1024;
    const U32 bin_mask = static_cast<U32>(num_bins - 1);
    const int need_k = k - gt_acc;

    __syncthreads();
    for (int i = tid; i < num_bins; i += kThreads) s.keys[i] = 0u;
    __syncthreads();

    if (level == 0) {
      // Top 11 bits spread across 2048 bins on non-trivial data: direct atomicAdd
      // avoids per-quad ballot overhead on the full HBM scan.
      if (aligned) {
        for (int i = tid; i < n4; i += kThreads) {
          const Quad q = reinterpret_cast<const Quad *>(p)[i];
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            atomicAdd(s.keys + (ordered(q[j]) >> 21), 1u);
          }
        }
        if (tid < (n & 3)) atomicAdd(s.keys + (ordered(p[(n4 << 2) + tid]) >> 21), 1u);
      } else {
        for (int64_t i = tid; i < n; i += kThreads) {
          atomicAdd(s.keys + (ordered(p[i]) >> 21), 1u);
        }
      }
    } else {
      // Level >= 1 only triggers when > kCapacity elements fell into one 11-bit bin,
      // indicating heavy ties/clustering: use 2-bin wave ballot to collapse atomics.
      if (aligned) {
        const int64_t n4_pad =
            (static_cast<int64_t>(n4) + kThreads - 1) & ~int64_t(kThreads - 1);
        for (int64_t i = tid; i < n4_pad; i += kThreads) {
          const bool valid = (i < n4);
          Quad q = {0u, 0u, 0u, 0u};
          if (valid) q = reinterpret_cast<const Quad *>(p)[i];
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            const U32 v = valid ? ordered(q[j]) : 0u;
            wave_hist_add(s.keys, (v >> shift) & bin_mask, valid && ((v & mask) == prefix));
          }
        }
        if (n & 3) {
          const bool valid = (tid < (n & 3));
          const U32 v = valid ? ordered(p[(static_cast<int64_t>(n4) << 2) + tid]) : 0u;
          wave_hist_add(s.keys, (v >> shift) & bin_mask, valid && ((v & mask) == prefix));
        }
      } else {
        const int64_t n_pad =
            (static_cast<int64_t>(n) + kThreads - 1) & ~int64_t(kThreads - 1);
        for (int64_t i = tid; i < n_pad; i += kThreads) {
          const bool valid = (i < n);
          const U32 v = valid ? ordered(p[i]) : 0u;
          wave_hist_add(s.keys, (v >> shift) & bin_mask, valid && ((v & mask) == prefix));
        }
      }
    }
    __syncthreads();

    const int b0 = (num_bins == 2048) ? (2047 - 2 * tid) : (1023 - tid);
    const int c0 = static_cast<int>(s.keys[b0]);
    const int c1 = (num_bins == 2048) ? static_cast<int>(s.keys[b0 - 1]) : 0;
    const int sum = c0 + c1;
    int w_scan = sum;
#pragma unroll
    for (int d = 1; d < 64; d <<= 1) {
      const int prev = __shfl_up(w_scan, d, 64);
      if (lane >= d) w_scan += prev;
    }
    if (lane == 63) s.hist[wave] = static_cast<U32>(w_scan);
    __syncthreads();

    int w_prefix = 0;
    for (int w = 0; w < wave; ++w) w_prefix += static_cast<int>(s.hist[w]);
    const int before0 = w_prefix + (w_scan - sum);
    if (before0 < need_k && before0 + c0 >= need_k) {
      s.cut = static_cast<U32>(b0);
      s.gt_count = before0;
      s.eq_count = c0;
    } else if (num_bins == 2048 && before0 + c0 < need_k && before0 + sum >= need_k) {
      s.cut = static_cast<U32>(b0 - 1);
      s.gt_count = before0 + c0;
      s.eq_count = c1;
    }
    __syncthreads();

    const U32 b = s.cut;
    gt_acc += s.gt_count;
    sel_cnt = s.eq_count;
    prefix |= (b << shift);
    sel_shift = shift;
    sel_hi = prefix >> shift;
    mask = (level == 0) ? 0xffe00000u : 0xfffffc00u;

    if (sel_cnt <= kCapacity && level < 2) {
      stage_ready = true;
      break;
    }
  }

  if (stage_ready) {
    __syncthreads();
    if (!tid) {
      s.count = 0;
      s.gt_count = 0;
    }
    __syncthreads();
    auto handle = [&](U32 bits, int col) {
      const U32 v = ordered(bits);
      const U32 hi = v >> sel_shift;
      if (hi > sel_hi) {
        out[atomicAdd(&s.count, 1)] = col;
      } else if (hi == sel_hi) {
        const int slot = atomicAdd(&s.gt_count, 1);
        if (slot < kCapacity) {
          s.keys[slot] = v;
          s.ids[slot] = U32(col);
        }
      }
    };
    if (aligned) {
      for (int i = tid; i < n4; i += kThreads) {
        const Quad q = reinterpret_cast<const Quad *>(p)[i];
#pragma unroll
        for (int j = 0; j < 4; ++j) handle(q[j], (i << 2) + j);
      }
      if (tid < (n & 3)) handle(p[(n4 << 2) + tid], (n4 << 2) + tid);
    } else {
      for (int64_t i = tid; i < n; i += kThreads) handle(p[i], static_cast<int>(i));
    }
    __syncthreads();
    staged_n = sel_cnt;
    staged_k = k - gt_acc;
    out_off = gt_acc;
    return true;
  }

  // Exact 32-bit tie plateau: single ascending chunked scan writing v > boundary
  // to out[0..gt_acc-1] and smallest-ID v == boundary to out[gt_acc..k-1].
  const U32 boundary = prefix;
  __syncthreads();
  if (!tid) s.count = 0;
  __syncthreads();
  int need_eq = k - gt_acc;
  int eq_pos = gt_acc;
  constexpr int64_t kChunk = 4 * kThreads;
  for (int64_t base = 0; base < n; base += kChunk) {
    int cnt = 0;
    int matched[4];
    if (aligned && base + kChunk <= n) {
      const Quad q = reinterpret_cast<const Quad *>(p)[(base >> 2) + tid];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const U32 v = ordered(q[j]);
        const int col = static_cast<int>(base + (static_cast<int64_t>(tid) << 2) + j);
        if (v > boundary) {
          out[atomicAdd(&s.count, 1)] = col;
        } else if (need_eq > 0 && v == boundary) {
          matched[cnt++] = col;
        }
      }
    } else {
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int64_t col64 = base + (static_cast<int64_t>(tid) << 2) + j;
        if (col64 < n) {
          const int col = static_cast<int>(col64);
          const U32 v = ordered(p[col]);
          if (v > boundary) {
            out[atomicAdd(&s.count, 1)] = col;
          } else if (need_eq > 0 && v == boundary) {
            matched[cnt++] = col;
          }
        }
      }
    }
    if (need_eq > 0) {
      int w_scan = cnt;
#pragma unroll
      for (int d = 1; d < 64; d <<= 1) {
        const int prev = __shfl_up(w_scan, d, 64);
        if (lane >= d) w_scan += prev;
      }
      if (lane == 63) s.hist[wave] = U32(w_scan);
      __syncthreads();
      int wave_off = 0;
      for (int w = 0; w < wave; ++w) wave_off += static_cast<int>(s.hist[w]);
      int chunk_tot = 0;
      for (int w = 0; w < 16; ++w) chunk_tot += static_cast<int>(s.hist[w]);
      const int my_off = wave_off + (w_scan - cnt);
      for (int j = 0; j < cnt; ++j) {
        if (my_off + j < need_eq) out[eq_pos + my_off + j] = matched[j];
      }
      eq_pos += min(chunk_tot, need_eq);
      need_eq -= chunk_tot;
      __syncthreads();
    }
  }
  return false;
}

// Load independent groups before examining them. Clamp every speculative
// read to the last *visible* complete quad. The caller handles the 1-3 tail.
template <bool Prefill, class Visit>
__device__ __forceinline__ void scan_quads(const Quad *p, int n, Visit visit) {
  constexpr int batch = Prefill ? 8 : 1;
  for (int base = threadIdx.x; base < n; base += batch * kThreads) {
    Quad q[batch];
#pragma unroll
    for (int j = 0; j < batch; ++j) {
      const int i = base + j * kThreads;
      q[j] = p[Prefill ? min(i, n - 1) : i];
    }
    if constexpr (Prefill) __builtin_hcu_sched_barrier(0);
#pragma unroll
    for (int j = 0; j < batch; ++j) {
      const int i = base + j * kThreads;
      if (!Prefill || i < n) visit(q[j], i);
    }
  }
}

template <bool Prefill>
__global__ __launch_bounds__(kThreads) void exact_logical_topk_kernel(
    const U32 *__restrict__ input,
    int stride,
    int width,
    const int *__restrict__ ends,
    int *__restrict__ dest,
    int k) {
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  const int lane = tid & 63;
  const U32 *p = input + int64_t(row) * stride;
  const int n = min(max(0, ends[row]), width);
  int *out = dest + int64_t(row) * k;
  if (n <= k) {
    for (int64_t i = tid; i < k; i += kThreads) {
      out[i] = i < n ? static_cast<int>(i) : -1;
    }
    return;
  }

  __shared__ Shared s;
  int staged_n = 0;
  int staged_k = k;
  int out_off = 0;
  bool run_cached = false;

  if (n <= kCapacity) {
    for (int i = tid; i < n; i += kThreads) {
      s.keys[i] = ordered(p[i]);
      s.ids[i] = U32(i);
    }
    __syncthreads();
    staged_n = n;
    run_cached = true;
  } else if (n >= kSamples && k <= kCapacity - 256 &&
             (reinterpret_cast<uintptr_t>(p) & 15u) == 0u) {
    const U32 pivot = propose<Prefill>(p, n, k, s);
    if (!tid) {
      s.gt_count = 0;
      s.eq_count = 0;
    }
    __syncthreads();

    int local_eq = 0;
    const Quad *p4 = reinterpret_cast<const Quad *>(p);
    const int n4 = n >> 2;
    if (pivot >= 0x80000000u) {
      const I32 raw_piv = static_cast<I32>(pivot ^ 0x80000000u);
      scan_quads<Prefill>(p4, n4, [&](Quad q, int i) {
        const I32 m = max(max(static_cast<I32>(q[0]), static_cast<I32>(q[1])),
                          max(static_cast<I32>(q[2]), static_cast<I32>(q[3])));
        if (__builtin_expect(m >= raw_piv, 0)) {
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            const I32 sv = static_cast<I32>(q[j]);
            if (sv > raw_piv) {
              const int slot = atomicAdd(&s.gt_count, 1);
              if (slot < kCapacity) {
                s.keys[slot] = q[j] ^ 0x80000000u;
                s.ids[slot] = U32((i << 2) + j);
              }
            } else if (sv == raw_piv) {
              ++local_eq;
            }
          }
        }
      });
    } else {
      scan_quads<Prefill>(p4, n4, [&](Quad q, int i) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const U32 v = ordered(q[j]);
          if (v > pivot) {
            const int slot = atomicAdd(&s.gt_count, 1);
            if (slot < kCapacity) {
              s.keys[slot] = v;
              s.ids[slot] = U32((i << 2) + j);
            }
          } else if (v == pivot) {
            ++local_eq;
          }
        }
      });
    }
    if (tid < (n & 3)) {
      const int col = (n4 << 2) + tid;
      const U32 v = ordered(p[col]);
      if (v > pivot) {
        const int slot = atomicAdd(&s.gt_count, 1);
        if (slot < kCapacity) {
          s.keys[slot] = v;
          s.ids[slot] = U32(col);
        }
      } else if (v == pivot) {
        ++local_eq;
      }
    }

    local_eq += __shfl_xor(local_eq, 32, 64);
    local_eq += __shfl_xor(local_eq, 16, 64);
    local_eq += __shfl_xor(local_eq, 8, 64);
    local_eq += __shfl_xor(local_eq, 4, 64);
    local_eq += __shfl_xor(local_eq, 2, 64);
    local_eq += __shfl_xor(local_eq, 1, 64);
    if (lane == 0 && local_eq > 0) atomicAdd(&s.eq_count, local_eq);
    __syncthreads();

    const int gt = s.gt_count;
    const int eq = s.eq_count;
    // Fast path 1: strictly > pivot staged in [k, kCapacity]
    if (gt >= k && gt <= kCapacity) {
      if constexpr (Prefill) {
        if (finish_prefill(gt, k, pivot, out, s)) return;
      }
      staged_n = gt;
      run_cached = true;
    } else if (gt < k && gt + eq >= k) {
      // Fast path 2: pivot is the exact boundary (e.g. ReLU zero plateau).
      for (int i = tid; i < gt; i += kThreads) {
        out[i] = static_cast<int>(s.ids[i]);
      }
      int need = k - gt;
      int out_pos = gt;
      constexpr int64_t kChunk = 4 * kThreads;
      const int wave = tid >> 6;
      for (int64_t base = 0; base < n && need > 0; base += kChunk) {
        int cnt = 0;
        int matched[4];
        const int64_t qbase = base >> 2;
        if (base + kChunk <= n) {
          const Quad q = p4[qbase + tid];
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            if (ordered(q[j]) == pivot) {
              matched[cnt++] =
                  static_cast<int>(base + (static_cast<int64_t>(tid) << 2) + j);
            }
          }
        } else {
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            const int64_t col64 = base + (static_cast<int64_t>(tid) << 2) + j;
            if (col64 < n && ordered(p[col64]) == pivot) {
              matched[cnt++] = static_cast<int>(col64);
            }
          }
        }
        int w_scan = cnt;
#pragma unroll
        for (int d = 1; d < 64; d <<= 1) {
          const int prev = __shfl_up(w_scan, d, 64);
          if (lane >= d) w_scan += prev;
        }
        if (lane == 63) s.hist[wave] = U32(w_scan);
        __syncthreads();
        int wave_off = 0;
        for (int w = 0; w < wave; ++w) wave_off += static_cast<int>(s.hist[w]);
        int chunk_tot = 0;
        for (int w = 0; w < 16; ++w) chunk_tot += static_cast<int>(s.hist[w]);
        const int my_off = wave_off + (w_scan - cnt);
        for (int j = 0; j < cnt; ++j) {
          if (my_off + j < need) out[out_pos + my_off + j] = matched[j];
        }
        out_pos += min(chunk_tot, need);
        need -= chunk_tot;
        __syncthreads();
      }
      return;
    } else {
      run_cached = coarse_fallback_prep(p, n, k, out, s, staged_n, staged_k, out_off);
    }
  } else {
    run_cached = coarse_fallback_prep(p, n, k, out, s, staged_n, staged_k, out_off);
  }

  if (run_cached) {
    finish_cached(staged_n, staged_k, out + out_off, s);
  }
}

}  // namespace

extern "C" int launch_exact_logical_topk(
    const void *input,
    int stride,
    int width,
    const void *ends,
    void *out,
    int rows,
    int k,
    hipStream_t stream) {
  if (rows <= 0) return 0;
  if (width <= 0 || stride < width || k <= 0) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  // GLM-XT 128K packed prefill has one 512-float padding area per row.
  const bool prefill = k == 1024 && width >= 63488 && width <= 65536 &&
                       width % 256 == 0 && stride == width + 512;
  const auto *p = static_cast<const U32 *>(input);
  const auto *bounds = static_cast<const int *>(ends);
  auto *ids = static_cast<int *>(out);
  if (prefill) {
    exact_logical_topk_kernel<true><<<rows, kThreads, 0, stream>>>(p, stride, width, bounds, ids, k);
  } else {
    exact_logical_topk_kernel<false><<<rows, kThreads, 0, stream>>>(p, stride, width, bounds, ids, k);
  }
  return static_cast<int>(hipGetLastError());
}
