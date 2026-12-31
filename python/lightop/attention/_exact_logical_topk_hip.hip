// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
//
// Exact FP32 logical TopK HIP kernel for gfx938 (variable-length ragged rows).
//
// Preserves exact IEEE-754 total bit order (including -0.0, +/-Inf, NaNs) and
// deterministic smallest-logical-ID tie-breaking, padding with -1 when
// ends[row] < k.
//
// Architecture (zero-workspace, CUDA-Graph-safe split 2-kernel design):
//   - Kernel 1 (fast path, 512 threads, 21.3 KB LDS -> 3 CTAs/CU = 24 waves/CU,
//     VGPR=53, SGPR=77, 0 spills):
//       * Midpoint-centered stratified sampling across 256 coalesced 32-float
//         (128B = 1 cache line) strata (8192 samples, zero endpoint bias on
//         attention sinks [0..512) and local recency windows [n-2048..n)) with
//         hoisted Quad loads overlapped against LDS histogram zeroing.
//       * Single-pass 12-bit (4096-bin) radix proposal aliased over s.staged,
//         instant +0.0 short-circuit (bin 0x800), and register-cached
//         conditional refinements down to exact 32-bit ([19:12], [11:4], [3:0])
//         with zero global re-reads (handles negative plateaus & arbitrary low
//         bits without overflow).
//       * 4x-unrolled non-temporal streaming Quad scan with signed-int32 max
//         fast reject (pivot > +0.0) and all-zero Quad fast path (pivot == +0.0).
//       * Strict greater-than (v > pivot) vs equal (v == pivot) split: when
//         gt < k <= gt + eq (ReLU / constant plateaus), resolves exact
//         smallest-ID ties in a single ascending chunked scan.
//       * Self-clearing choose_digit_256_autoclear (halves barrier count),
//         adaptive wave-ballot vs direct LDS atomicAdd, zero-lo16 exact tie
//         short-circuit, and fast 1-bit high-ID split for row_len <= 131072.
//   - Kernel 2 (exact fallback, 512 threads, 4x-unrolled non-temporal Quad
//     loads, 29.7 KB LDS -> 2 CTAs/CU = 16 waves/CU, 0 spills):
//       * Runs only on rows marked out[0]==-2 (~0.017 ms when 0 rows fall back).
//       * Zero-workspace anti-degradation 11-bit / 11-bit / 10-bit exact radix
//         selection handling unaligned strides, k > kStageCap - 320, small rows
//         (kStageCap < n < kSamples), and adversarial staging overflows.

#include <cstdint>
#include <hip/hip_runtime.h>

namespace {

using U32 = uint32_t;
using I32 = int32_t;
using Quad = U32 __attribute__((ext_vector_type(4)));

constexpr int kThreads = 512;
constexpr int kWaves = kThreads / 64;
constexpr int kStageCap = 2496;  // 21.3 KB LDS -> 3 CTAs/CU (24 waves/CU)
constexpr int kUnroll = 4;
constexpr int kMinBlocks = 3;
constexpr int kSamples = 8192;
constexpr int kProposeGroup = 8;  // 8 threads * 4 floats = 32 floats (128B cache line)
constexpr int kPerThread = kSamples / kThreads;
constexpr int kQuadsPerThread = kPerThread / 4;

constexpr int kFbThreads = 512;
constexpr int kFbWaves = kFbThreads / 64;
constexpr int kFbCap = 3584;
constexpr int kFbUnroll = 4;

static_assert(kSamples % (kThreads * 4) == 0, "kSamples must be multiple of 4*kThreads");
static_assert(kThreads % kProposeGroup == 0, "kThreads must be multiple of kProposeGroup");
static_assert(4096 % kThreads == 0, "4096 must be divisible by kThreads");

struct FastShared {
  U32 hist[256];
  U32 wave_sums[kWaves];
  union {
    struct {
      U32 keys[kStageCap];
      U32 ids[kStageCap];
    } staged;
    U32 hist12[4096];
  };
  int gt_count;
  int eq_count;
  int count;
  int rank;
  int tied;
  U32 cut;
  U32 unique_val;
};
static_assert(4096 <= 2 * kStageCap, "hist12 must fit inside staged");

struct FallbackShared {
  U32 hist[256];
  U32 wave_sums[kFbWaves];
  U32 keys[kFbCap];
  U32 ids[kFbCap];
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

__device__ __forceinline__ Quad load_quad_nt(const Quad *__restrict__ ptr) {
  return __builtin_nontemporal_load(ptr);
}

__device__ __forceinline__ void wave_hist_add_all(U32 *hist, U32 bin) {
  const int lane = threadIdx.x & 63;
  const U32 b0 = __builtin_amdgcn_readfirstlane(bin);
  const uint64_t match = __ballot(bin == b0);
  if (lane == 0) atomicAdd(hist + b0, static_cast<U32>(__popcll(match)));
  if (bin != b0) atomicAdd(hist + bin, 1u);
}

__device__ __forceinline__ void wave_hist_add_fast(U32 *hist, U32 bin, bool active) {
  const uint64_t act = __ballot(active);
  if (act == 0ull) return;
  const int lane = threadIdx.x & 63;
  const int leader = __builtin_ctzll(act);
  const U32 b0 = __shfl(bin, leader, 64);
  const uint64_t match = __ballot(active && (bin == b0)) & act;
  if (lane == leader) atomicAdd(hist + b0, static_cast<U32>(__popcll(match)));
  const uint64_t rem = act & ~match;
  if ((rem >> lane) & 1ull) atomicAdd(hist + bin, 1u);
}

// Picks descending digit from s.hist[0..255] AND zeroes s.hist[0..255] before trailing sync.
template <typename S>
__device__ __forceinline__ void choose_digit_256_autoclear(S &s, int shift) {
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
      s.hist[first - i] = 0u;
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

__device__ __forceinline__ void choose_digit_4096(FastShared &s) {
  constexpr int kBinsPerT = 4096 / kThreads;
  __syncthreads();
  const int tid = threadIdx.x;
  const int lane = tid & 63;
  const int wave = tid >> 6;
  const int target_rank = s.rank;  // snapshot before any wave writes s.rank
  const int first = 4095 - kBinsPerT * tid;
  int freq[kBinsPerT];
  int total = 0;
#pragma unroll
  for (int i = 0; i < kBinsPerT; ++i) {
    freq[i] = static_cast<int>(s.hist12[first - i]);
    total += freq[i];
  }
  int w_scan = total;
#pragma unroll
  for (int delta = 1; delta < 64; delta <<= 1) {
    const int prev = __shfl_up(w_scan, delta, 64);
    if (lane >= delta) w_scan += prev;
  }
  if (lane == 63) s.wave_sums[wave] = static_cast<U32>(w_scan);
  __syncthreads();

  int w_prefix = 0;
#pragma unroll
  for (int w = 0; w < kWaves; ++w) {
    if (w < wave) w_prefix += static_cast<int>(s.wave_sums[w]);
  }
  int need = target_rank - (w_prefix + w_scan - total);
  if (need > 0 && need <= total) {
#pragma unroll
    for (int i = 0; i < kBinsPerT; ++i) {
      if (need > 0 && need <= freq[i]) {
        s.cut = U32(first - i) << 20;
        s.tied = freq[i];
        s.rank = need;
      }
      need -= freq[i];
    }
  }
  __syncthreads();
}

__device__ __forceinline__ U32 propose_pivot(
    const U32 *__restrict__ p, int n, int k, FastShared &s) {
  // 256 midpoint-centered coalesced 32-float (128B) strata across (0, n).
  // Eliminates endpoint oversampling bias on attention sinks & local recency windows.
  constexpr int kNumGroups = kThreads / kProposeGroup;
  constexpr int kNumStrata = kNumGroups * kQuadsPerThread;
  constexpr int kStratumWidth = kProposeGroup * 4;
  const int tid = threadIdx.x;
  const int group = tid / kProposeGroup;
  const int lane_in_grp = tid % kProposeGroup;
  const int64_t usable = int64_t(n) - int64_t(kStratumWidth);

  // Hoist all sample Quad loads before LDS zeroing to overlap DRAM RTT with LDS clear.
  Quad qs[kQuadsPerThread];
#pragma unroll
  for (int u = 0; u < kQuadsPerThread; ++u) {
    const int s_idx = group + u * kNumGroups;
    const int64_t pos =
        (((int64_t(2 * s_idx + 1) * usable) / (2 * kNumStrata)) & ~int64_t(3));
    qs[u] = reinterpret_cast<const Quad *>(p + pos)[lane_in_grp];
  }

  for (int i = tid; i < 4096; i += kThreads) {
    s.hist12[i] = 0u;
  }
  if (tid < 256) {
    s.hist[tid] = 0u;
  }
  const int margin = max((kStageCap - k) / 2, 256);
  const int target = min(k + min(margin, max(k / 2, 416)), kStageCap - 320);
  if (!tid) {
    int r = 1 + static_cast<int>((int64_t(target) * kSamples - 1) / n);
    if (r < 1) r = 1;
    if (r > kSamples) r = kSamples;
    s.rank = r;
    s.cut = 0u;
    s.tied = kSamples;
  }
  __syncthreads();

  // Pass 1: 12-bit (4096-bin) histogram
#pragma unroll
  for (int u = 0; u < kQuadsPerThread; ++u) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const U32 v = ordered(qs[u][i]);
      wave_hist_add_all(s.hist12, v >> 20);
    }
  }
  choose_digit_4096(s);

  const U32 bin12 = s.cut >> 20;
  // Instant +0.0 short-circuit (covers sparse ReLU plateaus and zero rows in 1 pass).
  if (bin12 == 0x800u) {
    return 0x80000000u;
  }

  const int max_bin_samples =
      max(4, static_cast<int>((int64_t(kStageCap - target - 448) * kSamples) / (2 * int64_t(n))));
  if (s.tied <= max_bin_samples) {
    return s.cut;
  }

  // Pass 2 (register-cached, zero global re-reads): refine bits [19:12].
  // s.hist[0..255] was already zeroed above.
  const U32 pfx12 = s.cut;
  if (s.tied > 256) {
#pragma unroll
    for (int u = 0; u < kQuadsPerThread; ++u) {
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const U32 v = ordered(qs[u][i]);
        const bool active = (v & 0xfff00000u) == pfx12;
        wave_hist_add_fast(s.hist, (v >> 12) & 255u, active);
      }
    }
  } else {
#pragma unroll
    for (int u = 0; u < kQuadsPerThread; ++u) {
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const U32 v = ordered(qs[u][i]);
        if ((v & 0xfff00000u) == pfx12) {
          atomicAdd(s.hist + ((v >> 12) & 255u), 1u);
        }
      }
    }
  }
  choose_digit_256_autoclear(s, 12);

  if (s.tied <= max_bin_samples) {
    return s.cut;
  }

  // Pass 3 (narrow clusters / dense ties, register-cached): refine bits [11:4].
  const U32 pfx20 = s.cut;
  if (s.tied > 256) {
#pragma unroll
    for (int u = 0; u < kQuadsPerThread; ++u) {
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const U32 v = ordered(qs[u][i]);
        const bool active = (v & 0xfffff000u) == pfx20;
        wave_hist_add_fast(s.hist, (v >> 4) & 255u, active);
      }
    }
  } else {
#pragma unroll
    for (int u = 0; u < kQuadsPerThread; ++u) {
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const U32 v = ordered(qs[u][i]);
        if ((v & 0xfffff000u) == pfx20) {
          atomicAdd(s.hist + ((v >> 4) & 255u), 1u);
        }
      }
    }
  }
  choose_digit_256_autoclear(s, 4);

  if (s.tied <= max_bin_samples) {
    return s.cut;
  }

  // Pass 4 (exact 32-bit tie finish on low 4 bits [3:0], register-cached):
  // Ensures negative plateaus (-0.0, -1.0, -Inf) and any constant with non-zero
  // low 4 bits match pivot exactly (v == pivot -> eq_count) without gt overflow.
  const U32 pfx28 = s.cut;
  if (s.tied > 256) {
#pragma unroll
    for (int u = 0; u < kQuadsPerThread; ++u) {
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const U32 v = ordered(qs[u][i]);
        const bool active = (v & 0xfffffff0u) == pfx28;
        wave_hist_add_fast(s.hist, v & 15u, active);
      }
    }
  } else {
#pragma unroll
    for (int u = 0; u < kQuadsPerThread; ++u) {
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const U32 v = ordered(qs[u][i]);
        if ((v & 0xfffffff0u) == pfx28) {
          atomicAdd(s.hist + (v & 15u), 1u);
        }
      }
    }
  }
  choose_digit_256_autoclear(s, 0);
  return s.cut;
}

template <int NT, bool HistPreCleared, typename S>
__device__ __forceinline__ void finish_cached_common(
    int n, int k, int row_len, int *__restrict__ out, S &s, U32 *keys, U32 *ids, U32 floor = 0u) {
  const int tid = threadIdx.x;
  const int lane = tid & 63;
  const int n_round = (n + NT - 1) & ~(NT - 1);
  if (!HistPreCleared) {
    __syncthreads();
    if (tid < 256) s.hist[tid] = 0u;
  }
  if (!tid) {
    s.cut = 0u;
    s.rank = k;
    s.count = 0;
    s.tied = n;
  }
  __syncthreads();

  bool hit_unique = false;
  int first = 24;
  // Differential 16-bit pass when floor > +0.0 (and low 16 bits of floor are 0).
  if (floor > 0x80000000u) {
    for (int i = tid; i < n_round; i += NT) {
      const bool ok = (i < n);
      const U32 b = ok ? min(255u, (keys[i] - floor) >> 16) : 0u;
      wave_hist_add_fast(s.hist, b, ok);
    }
    choose_digit_256_autoclear(s, 16);
    const bool overflow = (s.cut == (255u << 16));
    __syncthreads();
    if (!overflow) {
      if (!tid) s.cut += floor;
      __syncthreads();
      first = 8;
      if (s.tied == 1) {
        const U32 pfx = s.cut;
        for (int i = tid; i < n; i += NT) {
          if ((keys[i] & 0xffff0000u) == pfx) s.unique_val = keys[i];
        }
        __syncthreads();
        hit_unique = true;
      } else if (s.tied > 64) {
        // Exact fast-exit for BF16/quantized plateaus whose low 16 bits are all zero.
        const U32 pfx = s.cut;
        int has_lo = 0;
        for (int i = tid; i < n; i += NT) {
          const U32 x = keys[i];
          if ((x & 0xffff0000u) == pfx && (x & 0xffffu) != 0u) has_lo = 1;
        }
        if (!__syncthreads_or(has_lo)) {
          if (!tid) s.unique_val = pfx;
          __syncthreads();
          hit_unique = true;
        }
      }
    } else {
      if (!tid) {
        s.cut = 0u;
        s.rank = k;
        s.tied = n;
      }
      __syncthreads();
    }
  }

  if (!hit_unique) {
    for (int shift = first; shift >= 0; shift -= 8) {
      const U32 prefix = s.cut;
      const U32 mask = (shift == 24) ? 0u : (~(0xffffffffu >> (24 - shift)));
      if (s.tied > 256) {
        for (int i = tid; i < n_round; i += NT) {
          const bool ok = (i < n) && ((keys[i] & mask) == prefix);
          wave_hist_add_fast(s.hist, ok ? ((keys[i] >> shift) & 255u) : 0u, ok);
        }
      } else {
        for (int i = tid; i < n; i += NT) {
          const U32 x = keys[i];
          if ((x & mask) == prefix) {
            atomicAdd(s.hist + ((x >> shift) & 255u), 1u);
          }
        }
      }
      choose_digit_256_autoclear(s, shift);
      if (s.tied == 1 && shift > 0) {
        const U32 pfx2 = s.cut;
        const U32 m2 = ~((1u << shift) - 1u);
        for (int i = tid; i < n; i += NT) {
          if ((keys[i] & m2) == pfx2) s.unique_val = keys[i];
        }
        __syncthreads();
        hit_unique = true;
        break;
      }
    }
  }

  const U32 boundary = hit_unique ? s.unique_val : s.cut;
  U32 min_inv_id = 0u;
  if (s.tied > s.rank) {
    int id_start;
    U32 init_cut;
    if (row_len <= 256) {
      id_start = 0;
      init_cut = 0xffffff00u;
    } else if (row_len <= 65536) {
      id_start = 8;
      init_cut = 0xffff0000u;
    } else if (row_len <= 131072) {
      // Fast 1-bit split on id < 65536 avoids a full 256-bin byte-2 pass on <=128K rows.
      int lo_cnt = 0;
      for (int i = tid; i < n; i += NT) {
        if (keys[i] == boundary && ids[i] < 65536u) ++lo_cnt;
      }
      lo_cnt += __shfl_xor(lo_cnt, 32, 64);
      lo_cnt += __shfl_xor(lo_cnt, 16, 64);
      lo_cnt += __shfl_xor(lo_cnt, 8, 64);
      lo_cnt += __shfl_xor(lo_cnt, 4, 64);
      lo_cnt += __shfl_xor(lo_cnt, 2, 64);
      lo_cnt += __shfl_xor(lo_cnt, 1, 64);
      if (lane == 0 && lo_cnt > 0) atomicAdd(&s.count, lo_cnt);
      __syncthreads();
      if (!tid) {
        const int total_lo = s.count;
        s.count = 0;
        if (total_lo >= s.rank) {
          s.cut = 0xffff0000u;
        } else {
          s.cut = 0xfffe0000u;
          s.rank -= total_lo;
        }
      }
      __syncthreads();
      id_start = 8;
      init_cut = s.cut;
    } else if (row_len <= 16777216) {
      id_start = 16;
      init_cut = 0xff000000u;
    } else {
      id_start = 24;
      init_cut = 0u;
    }

    if (row_len <= 65536 || row_len > 131072) {
      __syncthreads();
      if (!tid) s.cut = init_cut;
      __syncthreads();
    }

    bool hit_unique_id = false;
    for (int shift = id_start; shift >= 0; shift -= 8) {
      const U32 prefix = s.cut;
      const U32 mask = (shift == 24) ? 0u : (~(0xffffffffu >> (24 - shift)));
      for (int i = tid; i < n; i += NT) {
        if (keys[i] == boundary) {
          const U32 inv = ~ids[i];
          if ((inv & mask) == prefix) {
            atomicAdd(s.hist + ((inv >> shift) & 255u), 1u);
          }
        }
      }
      choose_digit_256_autoclear(s, shift);
      if (s.tied == 1 && shift > 0) {
        const U32 pfx2 = s.cut;
        const U32 m2 = ~((1u << shift) - 1u);
        for (int i = tid; i < n; i += NT) {
          if (keys[i] == boundary) {
            const U32 inv = ~ids[i];
            if ((inv & m2) == pfx2) s.unique_val = inv;
          }
        }
        __syncthreads();
        hit_unique_id = true;
        break;
      }
    }
    min_inv_id = hit_unique_id ? s.unique_val : s.cut;
  }

  for (int i = tid; i < n_round; i += NT) {
    bool take = false;
    U32 col = 0u;
    if (i < n) {
      const U32 x = keys[i];
      col = ids[i];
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

__global__ __launch_bounds__(kThreads, kMinBlocks) void exact_logical_topk_fast_kernel(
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

  __shared__ FastShared s;

  if (n <= kStageCap) {
    for (int i = tid; i < n; i += kThreads) {
      s.staged.keys[i] = ordered(p[i]);
      s.staged.ids[i] = U32(i);
    }
    finish_cached_common<kThreads, false>(n, k, n, out, s, s.staged.keys, s.staged.ids, 0u);
    return;
  }

  if (n < kSamples || k > kStageCap - 320 || (reinterpret_cast<uintptr_t>(p) & 15u) != 0u) {
    if (!tid) out[0] = -2;
    return;
  }

  const U32 pivot = propose_pivot(p, n, k, s);
  if (!tid) {
    s.gt_count = 0;
    s.eq_count = 0;
  }
  __syncthreads();

  int local_eq = 0;
  const Quad *p4 = reinterpret_cast<const Quad *>(p);
  const int n4 = n >> 2;
  constexpr int kStep = kUnroll * kThreads;

  if (pivot > 0x80000000u) {
    const I32 raw_piv = static_cast<I32>(pivot ^ 0x80000000u);
    int i = tid;
    for (; i + (kUnroll - 1) * kThreads < n4; i += kStep) {
      Quad qs[kUnroll];
#pragma unroll
      for (int u = 0; u < kUnroll; ++u) qs[u] = load_quad_nt(p4 + i + u * kThreads);
#pragma unroll
      for (int u = 0; u < kUnroll; ++u) {
        const Quad &q = qs[u];
        const I32 m = max(max(static_cast<I32>(q[0]), static_cast<I32>(q[1])),
                          max(static_cast<I32>(q[2]), static_cast<I32>(q[3])));
        if (__builtin_expect(m >= raw_piv, 0)) {
          const int base_col = (i + u * kThreads) << 2;
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            const I32 sv = static_cast<I32>(q[j]);
            if (sv > raw_piv) {
              const int slot = atomicAdd(&s.gt_count, 1);
              if (slot < kStageCap) {
                s.staged.keys[slot] = q[j] ^ 0x80000000u;
                s.staged.ids[slot] = U32(base_col + j);
              }
            } else if (sv == raw_piv) {
              ++local_eq;
            }
          }
        }
      }
    }
    for (; i < n4; i += kThreads) {
      const Quad q = load_quad_nt(p4 + i);
      const I32 m = max(max(static_cast<I32>(q[0]), static_cast<I32>(q[1])),
                        max(static_cast<I32>(q[2]), static_cast<I32>(q[3])));
      if (__builtin_expect(m >= raw_piv, 0)) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const I32 sv = static_cast<I32>(q[j]);
          if (sv > raw_piv) {
            const int slot = atomicAdd(&s.gt_count, 1);
            if (slot < kStageCap) {
              s.staged.keys[slot] = q[j] ^ 0x80000000u;
              s.staged.ids[slot] = U32((i << 2) + j);
            }
          } else if (sv == raw_piv) {
            ++local_eq;
          }
        }
      }
    }
  } else if (pivot == 0x80000000u) {
    int i = tid;
    for (; i + (kUnroll - 1) * kThreads < n4; i += kStep) {
      Quad qs[kUnroll];
#pragma unroll
      for (int u = 0; u < kUnroll; ++u) qs[u] = load_quad_nt(p4 + i + u * kThreads);
#pragma unroll
      for (int u = 0; u < kUnroll; ++u) {
        const Quad &q = qs[u];
        if (__builtin_expect((q[0] | q[1] | q[2] | q[3]) == 0u, 1)) {
          local_eq += 4;
        } else {
          const int base_col = (i + u * kThreads) << 2;
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            const I32 sv = static_cast<I32>(q[j]);
            if (sv > 0) {
              const int slot = atomicAdd(&s.gt_count, 1);
              if (slot < kStageCap) {
                s.staged.keys[slot] = q[j] ^ 0x80000000u;
                s.staged.ids[slot] = U32(base_col + j);
              }
            } else if (q[j] == 0u) {
              ++local_eq;
            }
          }
        }
      }
    }
    for (; i < n4; i += kThreads) {
      const Quad q = load_quad_nt(p4 + i);
      if (__builtin_expect((q[0] | q[1] | q[2] | q[3]) == 0u, 1)) {
        local_eq += 4;
      } else {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const I32 sv = static_cast<I32>(q[j]);
          if (sv > 0) {
            const int slot = atomicAdd(&s.gt_count, 1);
            if (slot < kStageCap) {
              s.staged.keys[slot] = q[j] ^ 0x80000000u;
              s.staged.ids[slot] = U32((i << 2) + j);
            }
          } else if (q[j] == 0u) {
            ++local_eq;
          }
        }
      }
    }
  } else {
    int i = tid;
    for (; i + (kUnroll - 1) * kThreads < n4; i += kStep) {
      Quad qs[kUnroll];
#pragma unroll
      for (int u = 0; u < kUnroll; ++u) qs[u] = load_quad_nt(p4 + i + u * kThreads);
#pragma unroll
      for (int u = 0; u < kUnroll; ++u) {
        const Quad &q = qs[u];
        const int base_col = (i + u * kThreads) << 2;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const U32 v = ordered(q[j]);
          if (v > pivot) {
            const int slot = atomicAdd(&s.gt_count, 1);
            if (slot < kStageCap) {
              s.staged.keys[slot] = v;
              s.staged.ids[slot] = U32(base_col + j);
            }
          } else if (v == pivot) {
            ++local_eq;
          }
        }
      }
    }
    for (; i < n4; i += kThreads) {
      const Quad q = load_quad_nt(p4 + i);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const U32 v = ordered(q[j]);
        if (v > pivot) {
          const int slot = atomicAdd(&s.gt_count, 1);
          if (slot < kStageCap) {
            s.staged.keys[slot] = v;
            s.staged.ids[slot] = U32((i << 2) + j);
          }
        } else if (v == pivot) {
          ++local_eq;
        }
      }
    }
  }

  if (tid < (n & 3)) {
    const int col = (n4 << 2) + tid;
    const U32 v = ordered(p[col]);
    if (v > pivot) {
      const int slot = atomicAdd(&s.gt_count, 1);
      if (slot < kStageCap) {
        s.staged.keys[slot] = v;
        s.staged.ids[slot] = U32(col);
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
  if (gt >= k && gt <= kStageCap) {
    // s.hist[0..255] is guaranteed already zeroed by propose_pivot.
    const U32 floor = pivot & 0xffff0000u;
    finish_cached_common<kThreads, true>(gt, k, n, out, s, s.staged.keys, s.staged.ids, floor);
  } else if (gt < k && gt + eq >= k) {
    for (int i = tid; i < gt; i += kThreads) out[i] = static_cast<int>(s.staged.ids[i]);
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
            matched[cnt++] = static_cast<int>(base + (static_cast<int64_t>(tid) << 2) + j);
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
      if (lane == 63) s.wave_sums[wave] = U32(w_scan);
      __syncthreads();
      int wave_off = 0, chunk_tot = 0;
#pragma unroll
      for (int w = 0; w < kWaves; ++w) {
        const int ws = static_cast<int>(s.wave_sums[w]);
        if (w < wave) wave_off += ws;
        chunk_tot += ws;
      }
      const int my_off = wave_off + (w_scan - cnt);
      for (int j = 0; j < cnt; ++j) {
        if (my_off + j < need) out[out_pos + my_off + j] = matched[j];
      }
      out_pos += min(chunk_tot, need);
      need -= chunk_tot;
      __syncthreads();
    }
  } else {
    if (!tid) out[0] = -2;
  }
}

__global__ __launch_bounds__(kFbThreads, 2) void exact_logical_topk_fallback_kernel(
    const U32 *__restrict__ input,
    int stride,
    int width,
    const int *__restrict__ ends,
    int *__restrict__ dest,
    int k) {
  const int row = blockIdx.x;
  int *out = dest + int64_t(row) * k;
  if (out[0] != -2) return;

  const int tid = threadIdx.x;
  const int lane = tid & 63;
  const int wave = tid >> 6;
  const U32 *p = input + int64_t(row) * stride;
  const int n = min(max(0, ends[row]), width);
  const bool aligned = ((reinterpret_cast<uintptr_t>(p) & 15u) == 0u);
  const int n4 = n >> 2;
  const Quad *p4 = reinterpret_cast<const Quad *>(p);
  constexpr int64_t kFbStep = kFbUnroll * kFbThreads;

  __shared__ FallbackShared s;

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
    for (int i = tid; i < num_bins; i += kFbThreads) s.keys[i] = 0u;
    __syncthreads();

    if (level == 0) {
      if (aligned) {
        int64_t i = tid;
        for (; i + (kFbUnroll - 1) * kFbThreads < n4; i += kFbStep) {
          Quad qs[kFbUnroll];
#pragma unroll
          for (int u = 0; u < kFbUnroll; ++u) qs[u] = load_quad_nt(p4 + i + u * kFbThreads);
#pragma unroll
          for (int u = 0; u < kFbUnroll; ++u) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
              wave_hist_add_all(s.keys, ordered(qs[u][j]) >> 21);
            }
          }
        }
        const int64_t n4_pad = (static_cast<int64_t>(n4) + kFbThreads - 1) & ~int64_t(kFbThreads - 1);
        for (; i < n4_pad; i += kFbThreads) {
          const bool valid = (i < n4);
          Quad q = {0u, 0u, 0u, 0u};
          if (valid) q = load_quad_nt(p4 + i);
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            wave_hist_add_fast(s.keys, valid ? (ordered(q[j]) >> 21) : 0u, valid);
          }
        }
        if (n & 3) {
          const bool valid = (tid < (n & 3));
          wave_hist_add_fast(s.keys, valid ? (ordered(p[(static_cast<int64_t>(n4) << 2) + tid]) >> 21) : 0u, valid);
        }
      } else {
        const int64_t n_pad = (static_cast<int64_t>(n) + kFbThreads - 1) & ~int64_t(kFbThreads - 1);
        for (int64_t i = tid; i < n_pad; i += kFbThreads) {
          const bool valid = (i < n);
          wave_hist_add_fast(s.keys, valid ? (ordered(p[i]) >> 21) : 0u, valid);
        }
      }
    } else {
      if (aligned) {
        int64_t i = tid;
        for (; i + (kFbUnroll - 1) * kFbThreads < n4; i += kFbStep) {
          Quad qs[kFbUnroll];
#pragma unroll
          for (int u = 0; u < kFbUnroll; ++u) qs[u] = load_quad_nt(p4 + i + u * kFbThreads);
#pragma unroll
          for (int u = 0; u < kFbUnroll; ++u) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
              const U32 v = ordered(qs[u][j]);
              wave_hist_add_fast(s.keys, (v >> shift) & bin_mask, (v & mask) == prefix);
            }
          }
        }
        const int64_t n4_pad = (static_cast<int64_t>(n4) + kFbThreads - 1) & ~int64_t(kFbThreads - 1);
        for (; i < n4_pad; i += kFbThreads) {
          const bool valid = (i < n4);
          Quad q = {0u, 0u, 0u, 0u};
          if (valid) q = load_quad_nt(p4 + i);
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            const U32 v = valid ? ordered(q[j]) : 0u;
            wave_hist_add_fast(s.keys, (v >> shift) & bin_mask, valid && ((v & mask) == prefix));
          }
        }
        if (n & 3) {
          const bool valid = (tid < (n & 3));
          const U32 v = valid ? ordered(p[(static_cast<int64_t>(n4) << 2) + tid]) : 0u;
          wave_hist_add_fast(s.keys, (v >> shift) & bin_mask, valid && ((v & mask) == prefix));
        }
      } else {
        const int64_t n_pad = (static_cast<int64_t>(n) + kFbThreads - 1) & ~int64_t(kFbThreads - 1);
        for (int64_t i = tid; i < n_pad; i += kFbThreads) {
          const bool valid = (i < n);
          const U32 v = valid ? ordered(p[i]) : 0u;
          wave_hist_add_fast(s.keys, (v >> shift) & bin_mask, valid && ((v & mask) == prefix));
        }
      }
    }
    __syncthreads();

    const int bins_per_t = num_bins / kFbThreads;
    const int b_first = (num_bins - 1) - bins_per_t * tid;
    int sum = 0;
    for (int j = 0; j < bins_per_t; ++j) {
      sum += static_cast<int>(s.keys[b_first - j]);
    }
    int w_scan = sum;
#pragma unroll
    for (int d = 1; d < 64; d <<= 1) {
      const int prev = __shfl_up(w_scan, d, 64);
      if (lane >= d) w_scan += prev;
    }
    if (lane == 63) s.wave_sums[wave] = static_cast<U32>(w_scan);
    __syncthreads();

    int w_prefix = 0;
#pragma unroll
    for (int w = 0; w < kFbWaves; ++w) {
      if (w < wave) w_prefix += static_cast<int>(s.wave_sums[w]);
    }
    int before = w_prefix + (w_scan - sum);
    if (before < need_k && before + sum >= need_k) {
      for (int j = 0; j < bins_per_t; ++j) {
        const int c = static_cast<int>(s.keys[b_first - j]);
        if (before < need_k && before + c >= need_k) {
          s.cut = static_cast<U32>(b_first - j);
          s.gt_count = before;
          s.eq_count = c;
        }
        before += c;
      }
    }
    __syncthreads();

    const U32 b = s.cut;
    gt_acc += s.gt_count;
    sel_cnt = s.eq_count;
    prefix |= (b << shift);
    sel_shift = shift;
    sel_hi = prefix >> shift;
    mask = (level == 0) ? 0xffe00000u : 0xfffffc00u;

    if (sel_cnt <= kFbCap && level < 2) {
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
    if (aligned) {
      int64_t i = tid;
      for (; i + (kFbUnroll - 1) * kFbThreads < n4; i += kFbStep) {
        Quad qs[kFbUnroll];
#pragma unroll
        for (int u = 0; u < kFbUnroll; ++u) qs[u] = load_quad_nt(p4 + i + u * kFbThreads);
#pragma unroll
        for (int u = 0; u < kFbUnroll; ++u) {
          const int64_t base_col = (i + u * kFbThreads) << 2;
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            const U32 v = ordered(qs[u][j]);
            const U32 hi = v >> sel_shift;
            if (hi > sel_hi) {
              const int slot = atomicAdd(&s.count, 1);
              out[slot] = static_cast<int>(base_col + j);
            } else if (hi == sel_hi) {
              const int slot = atomicAdd(&s.gt_count, 1);
              if (slot < kFbCap) {
                s.keys[slot] = v;
                s.ids[slot] = U32(base_col + j);
              }
            }
          }
        }
      }
      for (; i < n4; i += kFbThreads) {
        const Quad q = load_quad_nt(p4 + i);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const U32 v = ordered(q[j]);
          const U32 hi = v >> sel_shift;
          const int col = static_cast<int>((i << 2) + j);
          if (hi > sel_hi) {
            const int slot = atomicAdd(&s.count, 1);
            out[slot] = col;
          } else if (hi == sel_hi) {
            const int slot = atomicAdd(&s.gt_count, 1);
            if (slot < kFbCap) {
              s.keys[slot] = v;
              s.ids[slot] = U32(col);
            }
          }
        }
      }
      if (tid < (n & 3)) {
        const int col = (n4 << 2) + tid;
        const U32 v = ordered(p[col]);
        const U32 hi = v >> sel_shift;
        if (hi > sel_hi) {
          const int slot = atomicAdd(&s.count, 1);
          out[slot] = col;
        } else if (hi == sel_hi) {
          const int slot = atomicAdd(&s.gt_count, 1);
          if (slot < kFbCap) {
            s.keys[slot] = v;
            s.ids[slot] = U32(col);
          }
        }
      }
    } else {
      for (int64_t i = tid; i < n; i += kFbThreads) {
        const U32 v = ordered(p[i]);
        const U32 hi = v >> sel_shift;
        if (hi > sel_hi) {
          const int slot = atomicAdd(&s.count, 1);
          out[slot] = static_cast<int>(i);
        } else if (hi == sel_hi) {
          const int slot = atomicAdd(&s.gt_count, 1);
          if (slot < kFbCap) {
            s.keys[slot] = v;
            s.ids[slot] = U32(i);
          }
        }
      }
    }
    __syncthreads();
    const int rem_k = k - s.count;
    if (rem_k > 0) {
      finish_cached_common<kFbThreads, false>(
          s.gt_count, rem_k, n, out + s.count, s, s.keys, s.ids, 0u);
    }
    return;
  }

  if (!tid) s.count = 0;
  __syncthreads();
  const U32 boundary = prefix;
  if (aligned) {
    int64_t i = tid;
    for (; i + (kFbUnroll - 1) * kFbThreads < n4; i += kFbStep) {
      Quad qs[kFbUnroll];
#pragma unroll
      for (int u = 0; u < kFbUnroll; ++u) qs[u] = load_quad_nt(p4 + i + u * kFbThreads);
#pragma unroll
      for (int u = 0; u < kFbUnroll; ++u) {
        const int64_t base_col = (i + u * kFbThreads) << 2;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          if (ordered(qs[u][j]) > boundary) {
            const int slot = atomicAdd(&s.count, 1);
            out[slot] = static_cast<int>(base_col + j);
          }
        }
      }
    }
    for (; i < n4; i += kFbThreads) {
      const Quad q = load_quad_nt(p4 + i);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        if (ordered(q[j]) > boundary) {
          const int slot = atomicAdd(&s.count, 1);
          out[slot] = static_cast<int>((i << 2) + j);
        }
      }
    }
    if (tid < (n & 3)) {
      const int col = (n4 << 2) + tid;
      if (ordered(p[col]) > boundary) {
        const int slot = atomicAdd(&s.count, 1);
        out[slot] = col;
      }
    }
  } else {
    for (int64_t i = tid; i < n; i += kFbThreads) {
      if (ordered(p[i]) > boundary) {
        const int slot = atomicAdd(&s.count, 1);
        out[slot] = static_cast<int>(i);
      }
    }
  }
  __syncthreads();

  int need = k - s.count;
  int out_pos = s.count;
  constexpr int64_t kChunk = 4 * kFbThreads;
  for (int64_t base = 0; base < n && need > 0; base += kChunk) {
    int cnt = 0;
    int matched[4];
    if (aligned && base + kChunk <= n) {
      const Quad q = p4[(base >> 2) + tid];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        if (ordered(q[j]) == boundary) {
          matched[cnt++] = static_cast<int>(base + (static_cast<int64_t>(tid) << 2) + j);
        }
      }
    } else {
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int64_t col64 = base + (static_cast<int64_t>(tid) << 2) + j;
        if (col64 < n && ordered(p[col64]) == boundary) {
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
    if (lane == 63) s.wave_sums[wave] = U32(w_scan);
    __syncthreads();
    int wave_off = 0, chunk_tot = 0;
#pragma unroll
    for (int w = 0; w < kFbWaves; ++w) {
      const int ws = static_cast<int>(s.wave_sums[w]);
      if (w < wave) wave_off += ws;
      chunk_tot += ws;
    }
    const int my_off = wave_off + (w_scan - cnt);
    for (int j = 0; j < cnt; ++j) {
      if (my_off + j < need) out[out_pos + my_off + j] = matched[j];
    }
    out_pos += min(chunk_tot, need);
    need -= chunk_tot;
    __syncthreads();
  }
}

}  // namespace

extern "C" int launch_exact_logical_topk(
    const void *input,
    int stride,
    int width,
    const void *ends,
    void *dest,
    int rows,
    int k,
    void *stream) {
  if (rows <= 0) return 0;
  hipStream_t s = reinterpret_cast<hipStream_t>(stream);
  hipLaunchKernelGGL(
      exact_logical_topk_fast_kernel,
      dim3(rows),
      dim3(kThreads),
      0,
      s,
      static_cast<const U32 *>(input),
      stride,
      width,
      static_cast<const int *>(ends),
      static_cast<int *>(dest),
      k);
  hipLaunchKernelGGL(
      exact_logical_topk_fallback_kernel,
      dim3(rows),
      dim3(kFbThreads),
      0,
      s,
      static_cast<const U32 *>(input),
      stride,
      width,
      static_cast<const int *>(ends),
      static_cast<int *>(dest),
      k);
  return static_cast<int>(hipGetLastError());
}
