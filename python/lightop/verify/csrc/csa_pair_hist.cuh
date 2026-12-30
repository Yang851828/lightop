// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <hip/hip_runtime.h>

namespace csa_pair {
// Each score block publishes two independent 16-bit counters per bin.
// Keep signed zeros together, and retain the original selector's center (512).
// The middle bins each fix 12 bits of the ordered FP32 key. Long rows
// use twice as many bins to cover more exponents at the same precision.
// In either layout each clipped tail fixes the top two bits, so one extra
// 10-bit radix pass suffices there.
template <unsigned Bins> struct Histogram {
  static_assert(Bins == 256 || Bins == 512);
  static constexpr unsigned first = 512 - Bins / 2;
  static constexpr unsigned last = 512 + Bins / 2 - 1;
  static constexpr int offset = 1023 - Bins / 4;

  static __device__ __forceinline__ unsigned bucket(float score) {
    const unsigned u = __float_as_uint(score);
    const unsigned mag = u & 0x7fffffffu;
    const unsigned band = min(int(Bins / 2 - 1), max(1, int(mag >> 20) - offset));
    return mag == 0 ? 512 : (u >> 31) ? 512 - band : 512 + band;
  }

  static __device__ __forceinline__ bool tail(unsigned cut) {
    return cut == first + 1 || cut == last || cut == 511 || cut == 513;
  }

  // First ordered FP32 key of a nonempty bucket. The negative half reverses
  // the magnitude bits. Both signed zeros map to the single key 0x80000000.
  static __device__ __forceinline__ unsigned lower_bound_key(unsigned cut) {
    if (cut == first + 1)
      return 0;
    if (cut == 512 || cut == 513)
      return 0x80000000u + (cut - 512);
    if (cut < 512)
      return (2047u - (offset + (512 - cut))) << 20;
    return (2048u + offset + (cut - 512)) << 20;
  }
};

using Short = Histogram<256>;
using Long = Histogram<512>;
} // namespace csa_pair
