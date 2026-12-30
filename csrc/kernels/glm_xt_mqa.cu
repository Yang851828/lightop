// Ported from GLM-XT xt_mqa_prefill_opt/m32n128.hip.
// Source SHA256: e08b49f5b88f14130843d167e3d4e40d026ffb3058e63a4a8c0170e3ef0a9be9
#include "../include/glm_xt_mqa.h"
#include <ATen/ATen.h>
#include <ATen/core/grad_mode.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <hip/hip_runtime.h>
#include <cstring>
#include <climits>
// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.

#if !defined(__HIP_DEVICE_COMPILE__) || defined(__gfx938__)
#include "../mqa_logits/fp8/compute.hpp"
#include "../mqa_logits/fp8/load.hpp"
#include "../mqa_logits/fp8/m64_epilogue.hpp"
#include "../mqa_logits/fp8/window.hpp"
#include "../mqa_logits/params.h"
#include "../mqa_logits/fp8/selectors.hpp"
#include "../mqa_logits/fp8/static_switch.hpp"
#include <type_traits>
namespace lightop {
namespace glm_xt_mqa_detail {
using namespace lightop::mqa_fp8;

// A 256K request has up to 128K compressed keys. The last partial
// request can omit the final 256-key tile.
// Negative denotes packed weights with a runtime key width. Zero retains
// the original scalar layout, including the special 6554-row causal tail.
constexpr int DynamicPacked = -1;
constexpr int FullColumns = 131072;
constexpr int TrimmedColumns = FullColumns - 256;

// packed_clamp.py mode 51 helper: head weights have already been scaled by
// 2^25 in the output-padding prepass. Extreme coefficients select Fast=false.
template<bool Fast>
__device__ __forceinline__ F4 accumulate_relu_ready(F4 sum,F4 dot,F2 weight) {
    if constexpr(!Fast)
        return lightop::mqa_fp8::accumulate_relu_ready(sum,dot,weight);
    const F2 down={0x1p-25f,0x1p-25f};
    F2 lo,hi;
    asm volatile("v_pk_mul_f32 %0, %1, %2 clamp" : "=v"(lo) : "v"(dot.xy),"v"(down));
    asm volatile("v_pk_mul_f32 %0, %1, %2 clamp" : "=v"(hi) : "v"(dot.zw),"v"(down));
    sum.xy=lo*weight+sum.xy;
    sum.zw=hi*weight+sum.zw;
    return sum;
}

#ifndef MQA_WINDOW_FULL_BYPASS
#define MQA_WINDOW_FULL_BYPASS 1
#endif

// One implementation; the host selects compile-time M/N alignment.


// Four consecutive 64-query tiles form a strip. With ratio-2 compression,
// every eight query tiles add one 256-key tile to the visible prefix.
namespace cached_tail {
constexpr unsigned rows = 6592, columns = 65536, prefix = 124518;
// The caller consumes 6,554 rows. Schedule the last 26 separately from the full tiles.
constexpr unsigned logical_rows = 6554;
constexpr unsigned query_tiles = logical_rows / 64, key_tiles = columns / 256;
static_assert(rows == (query_tiles + 1) * 64 && logical_rows % 64 > 0 && logical_rows % 64 <= 32);
constexpr unsigned groups = (query_tiles + 3) / 4;
constexpr unsigned phase = (prefix + 64 + 510) / 64;

__host__ __device__ constexpr unsigned visible_width(unsigned row_tile) {
    const unsigned visible = (phase + row_tile) / 8;
    return visible < key_tiles ? visible : key_tiles;
}

// Sum floor(i / 8) for 0 <= i < count.
__host__ __device__ constexpr unsigned floor_sum(unsigned count) {
    const unsigned periods = count / 8;
    return 4 * periods * (periods - 1) + periods * (count % 8);
}

__host__ __device__ constexpr unsigned blocks_before(unsigned row_tile) {
    const unsigned limit = 8 * key_tiles > phase ? 8 * key_tiles - phase : 0;
    const unsigned growing = row_tile < limit ? row_tile : limit;
    return floor_sum(phase + growing) - floor_sum(phase)
           + (row_tile - growing) * key_tiles;
}

constexpr unsigned total = blocks_before(query_tiles);
constexpr unsigned hint_stride = (blocks_before((groups - 1) * 4) + groups - 2) / (groups - 1);

// The initial strip estimate for this shape is exact or one strip early.
constexpr bool valid_hint() {
    for (unsigned group = 0; group < groups; ++group) {
        const unsigned end = (group + 1) * 4 < query_tiles ? (group + 1) * 4 : query_tiles;
        if (blocks_before(group * 4) / hint_stride + 1 < group
            || (blocks_before(end) - 1) / hint_stride > group)
            return false;
    }
    return true;
}
static_assert(valid_hint());

__device__ __forceinline__ int2 tile(unsigned block) {
    unsigned group = block / hint_stride;
    group += group + 1 < groups && block >= blocks_before((group + 1) * 4);
    const unsigned first_row = group * 4;
    constexpr unsigned last_height = query_tiles - (groups - 1) * 4;
    const unsigned height = group + 1 == groups ? last_height : 4;
    const unsigned width = visible_width(first_row);
    unsigned pos = block - blocks_before(first_row);
    // Only the last few rows can see the extra key tile at the causal edge.
    const unsigned extra = blocks_before(first_row + height) - blocks_before(first_row) - width * height;
    if (group & 1u) {
        if (pos < extra) return make_int2(width, first_row + height - extra + pos);
        pos -= extra;
    } else if (pos >= width * height) {
        return make_int2(width, first_row + height - extra + pos - width * height);
    }
    const unsigned col = group + 1 == groups ? pos / last_height : pos / 4;
    return make_int2((group & 1u) ? width - 1 - col : col, first_row + pos - col * height);
}
} // namespace cached_tail

template<bool Compact>
__device__ __forceinline__ int2 reordered_tile() {
    if constexpr(Compact)return cached_tail::tile(blockIdx.x);
    constexpr unsigned group = 4;
    const unsigned base = (blockIdx.y / group) * group;
    const unsigned count = min(group, gridDim.y - base);
    const unsigned within = (blockIdx.y - base) * gridDim.x + blockIdx.x;
    // Successive query strips visit KV tiles in opposite directions.
    // Strip height is always 1..4. Avoid runtime division even at the tail.
    unsigned key_tile;
    switch (count) {
    case 4: key_tile = within / 4; break;
    case 3: key_tile = within / 3; break;
    case 2: key_tile = within / 2; break;
    default: key_tile = within; break;
    }
    const bool reverse_keys = ((base / group) & 1u) != 0;
    return make_int2(reverse_keys ? gridDim.x - 1 - key_tile : key_tile,
                     base + within - key_tile * count);
}
template <bool is_even_m, bool is_even_n, int AlignN = 4, bool HasBounds = false,
          bool CleanLogits = false, bool UnitScale = false, bool Fast = false, bool Compact = false,
          bool FinalRows = false, bool Packed = false>
__device__ __forceinline__ void mqa_fp8_body(MqaFp8Params p, uint8_t* shared) {
    static_assert(!FinalRows || (Compact && !UnitScale && !CleanLogits));
    constexpr int64_t HeadDim = 128;
    constexpr int keys_per_wave = FinalRows ? 64 : 128;
    constexpr int key_tiles_per_wave = keys_per_wave / 16;
    if constexpr (Compact) {
        p.m = cached_tail::rows;
        p.n = cached_tail::columns;
        p.out_stride_m = cached_tail::columns + 512;
    }


    const uint32_t shared_base = uint32_t(reinterpret_cast<uintptr_t>(shared));
    const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 6);
    const int lane = threadIdx.x & 63;

    const int64_t m0 = (FinalRows ? int64_t(cached_tail::query_tiles) : int64_t(reordered_tile<Compact>().y)) * 64;
    const int64_t b = blockIdx.z;
    p.q += b * p.m * 8192;
    p.kv += b * p.n * 128;
    p.weights += b * p.m * 64;
    p.kv_scale += b * p.n;
    p.out += b * p.m * p.out_stride_m;

    // With 32 query rows, all four waves cover different key columns.
    const int row_wave = FinalRows ? 0 : wave % 2;
    const int col_wave = FinalRows ? wave : wave / 2;
    const int64_t n0 = (FinalRows ? int64_t(blockIdx.x - cached_tail::total) : int64_t(reordered_tile<Compact>().x)) * 256;

    constexpr int heads = 64;                   // Host validates H=1..128.
    const int64_t q_row_stride = heads * HeadDim; // Host validates contiguous Q/KV.
    int valid_m = 64, valid_n = 256;
    if constexpr (!is_even_m)
        valid_m = tail_rows<64>(p.m - m0);
    if constexpr (!is_even_n)
        valid_n = tail_rows<256>(p.n - n0);

    // Packed is only used with a full prefix. Its optional bounds were
    // checked before selecting the weight path in compute_tile.
    if (!Compact && !Packed && n0 >= (int64_t(p.bounds_reserved) + m0 + 64) / 2) return;
    bool tile_full = false;
    if constexpr (HasBounds) {
        const TileWindow tile = classify_window<is_even_m, CleanLogits && MQA_WINDOW_FULL_BYPASS>(
            p, m0, n0, valid_m, valid_n, lane);
        if (!tile.any) {
            if constexpr (CleanLogits)
                fill_empty_tile<AlignN>(p, m0, n0, valid_m, valid_n, wave, lane);
            return;
        }
        tile_full = tile.full;
    }
    I4 kv[key_tiles_per_wave][2];
    // Consume scales in the lanes that write output so they are first loaded
    // after all 64 heads have been accumulated.
    static_assert(!CleanLogits && AlignN==4 && is_even_n && is_even_m);
    F4 consumer_scale[2];
    const float *scale_base = nullptr;
    if constexpr (!UnitScale)
        scale_base = p.kv_scale + n0;
    const I4 scale_descriptor = ScalarBufferLoad::make_descriptor(scale_base);
    // Each wave owns 4 KiB of scratch. Each phase stages 32 keys.
    // Each MLS reads a contiguous N16 x D128 region with the compact mfmt=0 layout.
#pragma unroll
    for (int phase = 0; phase < key_tiles_per_wave / 2; ++phase) {
#pragma unroll
        for (int n = 0; n < 2; ++n) {
            int64_t kv_row = n0 + col_wave * keys_per_wave + phase * 32 + n * 16;
            int valid_rows = 16;
            if constexpr (!is_even_n) {
                valid_rows = tail_rows<16>(valid_n - (col_wave * keys_per_wave + phase * 32 + n * 16));
                if (!valid_rows)
                    kv_row = n0; // Keep pointer formation within the input.
            }
            const I4 kd=MLS128x16B8::make_descriptor(p.kv+(n0+col_wave*keys_per_wave)*128,128);
            const uint32_t dest=(shared_base+wave*4096+n*2048)|0x80000000u;
            asm volatile("s_nop 0\n\tmatrix_load_128x16_b8 %0, %1, moffset:%2 t lds"
                         :: "s"(kd),"s"(dest),"n"(phase*32+n*16) : "memory");
        }
        wait_vm();
#pragma unroll
        for (int n = 0; n < 2; ++n) {
#pragma unroll
            for (int d = 0; d < 2; ++d)
                kv[phase * 2 + n][d] = MLS128x16B8::ds_read_format<>(
                    shared_base + wave * 4096 + n * 2048 + d * 1024);
        }
        finish_kv_half(kv[phase * 2][0], kv[phase * 2][1], kv[phase * 2 + 1][0],
                       kv[phase * 2 + 1][1]);
    }
    // Q subsequently uses data produced by other waves; release all KV spans.
    barrier();

    // Each producer wave loads the full 128 channels of 16 query rows.
    auto load_query = [&](int head,int stage,auto offset_tag){
        constexpr int relative=decltype(offset_tag)::value;
        const int64_t row=m0+wave*16;
        const uint8_t* base=p.q+row*q_row_stride+(head-relative)*HeadDim;
        const I4 d=MLS128x16B8::make_descriptor(base,int(q_row_stride));
        const uint32_t dest=(shared_base+stage*8192+wave*2048)|0x80000000u;
        asm volatile("s_nop 0\n\tmatrix_load_128x16_b8 %0, %1, moffset:%2 t r lds"
                     :: "s"(d),"s"(dest),"n"(relative*128) : "memory");
    };
    // Both layouts live entirely in the existing 512-column row padding.
    // Packed lanes read two row weights, each repeated for a packed FMA.
    using Weight = std::conditional_t<Packed, F4, float>;
    const I4 weight_descriptor = WeightBufferLoad::make_descriptor(p.out + m0 * p.out_stride_m + p.n);
    auto load_weight = [&](int h) -> Weight {
        if constexpr (Packed) {
            const uint32_t lane_bytes = (row_wave * 16 + lane % 16) * sizeof(F4);
            const uint32_t head_bytes = ((h / 4) * p.out_stride_m + (h % 4) * 128) * sizeof(float);
            F4 v;
            asm volatile("buffer_load_dwordx4 %0, %1, %2, %3 offen"
                         : "=&v"(v) : "v"(lane_bytes), "s"(weight_descriptor), "s"(head_bytes)
                         : "memory");
            return v;
        } else {
            const uint32_t lane_bytes = (row_wave * 32 + lane % 32) * sizeof(float);
            const uint32_t head_bytes = ((h / 8) * p.out_stride_m + (h % 8) * 64) * sizeof(float);
            return WeightBufferLoad::load(weight_descriptor, lane_bytes, head_bytes);
        }
    };
    auto wait_weight = [](Weight &v) {
        if constexpr (Packed) {
            __builtin_hcu_sched_barrier(0);
            asm volatile("s_waitcnt vmcnt(0)" : "+v"(v) : : "memory");
            __builtin_hcu_sched_barrier(0);
        } else {
            finish_weight(v);
        }
    };
    load_query(0,0,std::integral_constant<int,0>{});
    Weight current_weight = load_weight(0), pending_weight = {};
    wait_weight(current_weight);
    barrier();

    // Keep the two MMAC/activation constants in VGPRs across loop iterations.
    F2 down = {0x1p-25f, 0x1p-25f};
    F4 zreg = {};
    if constexpr (Packed && Fast)
        asm volatile("" : "+v"(down), "+v"(zreg));
    F4 sums[2][key_tiles_per_wave] = {};
    auto compute_head = [&](int head, int stage, auto relative) {
        // The preceding WG barrier published this head's Q. Read its first
        // M16 and select the ready weights before issuing the next load.
        // Matrix DS and shuffle retain compiler-managed waits. MMAC uses
        // independent inline outputs with independent C/D; Q stays double buffered.
        I4 queries[2][2];
        F2 weights[2];
        const Weight source_weight = current_weight;
        auto get_pair = [&](auto tag) -> F2 {
            constexpr int half = decltype(tag)::value;
            if constexpr (Packed) {
                return half == 0 ? source_weight.xy : source_weight.zw;
            } else {
                const float w = __int_as_float(__builtin_amdgcn_ds_swizzle(
                    __float_as_int(source_weight), half == 0 ? 15 : 15 | (16 << 5)));
                return F2{w, w};
            }
        };
        const int first_m=row_wave*2;
        const uint32_t q_stage = shared_base + stage * 8192 + first_m * 2048;
        queries[0][0] = MLS128x16B8::ds_read_format<0>(q_stage);
        queries[0][1] = MLS128x16B8::ds_read_format<1024>(q_stage);
        weights[0] = get_pair(std::integral_constant<int, 0>{});
        __builtin_hcu_sched_barrier(0);

        // Prefetch the next head's Q into the other LDS stage and its
        // per-row weights into VGPRs. The current head uses current_weight.
        // the VM drain below completes pending_weight before it is rotated.
        const int next_head = (head + 1) & (heads - 1);
        const bool needs_next = !Compact || head + 1 < heads;
        if (needs_next) {
            load_query(next_head,stage^1,relative);
            pending_weight = load_weight(next_head);
        }

        // Immediate DS offsets let all four M16 reads share the stage's M0.
        auto compute_m16 = [&](auto m_tag) {
            constexpr int m16 = decltype(m_tag)::value;
            const int current = m16 & 1;
            const F2 weight_pair = weights[current];

            if constexpr (Fast) {
                if (m16 < 1) {
                    queries[current ^ 1][0] = MLS128x16B8::ds_read_format<2048>(q_stage);
                    queries[current ^ 1][1] = MLS128x16B8::ds_read_format<3072>(q_stage);
                    weights[current ^ 1] = get_pair(std::integral_constant<int, 1>{});
                    __builtin_hcu_sched_barrier(0);
                }
                // Finish the first tile, then interleave its two packed ReLUs
                // and weighted sums with the four matrix instructions for the next tile.
                // Clobbers reserve both four-register dot products for this block.
                #pragma unroll
                for (int n16 = 0; n16 < key_tiles_per_wave; n16 += 2) {
                    asm volatile(
                        "v_mmac_f32_16x16x32_fp8_fp8 v[128:131],%[q0],%[b0h0],%[z] lit\n\t"
                        "v_mmac_f32_16x16x32_fp8_fp8 v[128:131],%[q1],%[b0h1],v[128:131] lit\n\t"
                        "v_mmac_f32_16x16x32_fp8_fp8 v[128:131],%[q2],%[b0h2],v[128:131] lit\n\t"
                        "v_mmac_f32_16x16x32_fp8_fp8 v[128:131],%[q3],%[b0h3],v[128:131] lit\n\t"
                        "v_mmac_f32_16x16x32_fp8_fp8 v[132:135],%[q0],%[b1h0],%[z] lit\n\t"
                        "v_pk_mul_f32 v[128:129],v[128:129],%[s] clamp\n\t"
                        "v_mmac_f32_16x16x32_fp8_fp8 v[132:135],%[q1],%[b1h1],v[132:135] lit\n\t"
                        "v_pk_mul_f32 v[130:131],v[130:131],%[s] clamp\n\t"
                        "v_mmac_f32_16x16x32_fp8_fp8 v[132:135],%[q2],%[b1h2],v[132:135] lit\n\t"
                        "v_pk_fma_f32 %[a0xy],v[128:129],%[w],%[a0xy]\n\t"
                        "v_mmac_f32_16x16x32_fp8_fp8 v[132:135],%[q3],%[b1h3],v[132:135] lit\n\t"
                        "v_pk_fma_f32 %[a0zw],v[130:131],%[w],%[a0zw]\n\t"
                        "v_pk_mul_f32 v[132:133],v[132:133],%[s] clamp\n\t"
                        "v_pk_mul_f32 v[134:135],v[134:135],%[s] clamp\n\t"
                        "v_pk_fma_f32 %[a1xy],v[132:133],%[w],%[a1xy]\n\t"
                        "v_pk_fma_f32 %[a1zw],v[134:135],%[w],%[a1zw]\n\t"
                        : [a0xy] "+&v"(sums[m16][n16+0].xy),
                          [a0zw] "+&v"(sums[m16][n16+0].zw),
                          [a1xy] "+&v"(sums[m16][n16+1].xy),
                          [a1zw] "+&v"(sums[m16][n16+1].zw)
                        : [q0] "v"(queries[current][0].xy),
                          [b0h0] "v"(kv[n16+0][0].xy),
                          [b1h0] "v"(kv[n16+1][0].xy),
                          [q1] "v"(queries[current][0].zw),
                          [b0h1] "v"(kv[n16+0][0].zw),
                          [b1h1] "v"(kv[n16+1][0].zw),
                          [q2] "v"(queries[current][1].xy),
                          [b0h2] "v"(kv[n16+0][1].xy),
                          [b1h2] "v"(kv[n16+1][1].xy),
                          [q3] "v"(queries[current][1].zw),
                          [b0h3] "v"(kv[n16+0][1].zw),
                          [b1h3] "v"(kv[n16+1][1].zw),
                          [z] "v"(zreg),
                          [w] "v"(weight_pair),
                          [s] "v"(down)
                        : "v128","v129","v130","v131","v132","v133","v134","v135");
                }
            } else {
                #pragma unroll
                for(int n16=0;n16<key_tiles_per_wave;n16+=2) {
                    F4 dots[2]={};
                    dots[0]=mmac<0>(queries[current][0],kv[n16+0][0],dots[0]);
                    dots[1]=mmac<0>(queries[current][0],kv[n16+1][0],dots[1]);
                    dots[0]=mmac<1>(queries[current][0],kv[n16+0][0],dots[0]);
                    dots[1]=mmac<1>(queries[current][0],kv[n16+1][0],dots[1]);
                    if (m16 < 1 && n16 == 0) {
                        queries[current ^ 1][0] = MLS128x16B8::ds_read_format<2048>(q_stage);
                        queries[current ^ 1][1] = MLS128x16B8::ds_read_format<3072>(q_stage);
                        weights[current ^ 1] = get_pair(std::integral_constant<int, 1>{});
                        __builtin_hcu_sched_barrier(0);
                    }
                    dots[0]=mmac<0>(queries[current][1],kv[n16+0][1],dots[0]);
                    dots[1]=mmac<0>(queries[current][1],kv[n16+1][1],dots[1]);
                    dots[0]=mmac<1>(queries[current][1],kv[n16+0][1],dots[0]);
                    dots[1]=mmac<1>(queries[current][1],kv[n16+1][1],dots[1]);
                    sums[m16][n16+0]=accumulate_relu_ready<Fast>(sums[m16][n16+0],dots[0],weight_pair);
                    sums[m16][n16+1]=accumulate_relu_ready<Fast>(sums[m16][n16+1],dots[1],weight_pair);
                }
            }
            __builtin_hcu_sched_barrier(0);
        };
        compute_m16(std::integral_constant<int, 0>{});
        compute_m16(std::integral_constant<int, 1>{});


        if (needs_next) {
            wait_weight(pending_weight);
            barrier();
            current_weight = pending_weight;
        }
    };
    auto compute_eight_heads = [&](int base) {
        compute_head(base+0,0,std::integral_constant<int,1>{});
        compute_head(base+1,1,std::integral_constant<int,2>{});
        compute_head(base+2,0,std::integral_constant<int,3>{});
        compute_head(base+3,1,std::integral_constant<int,4>{});
        compute_head(base+4,0,std::integral_constant<int,5>{});
        compute_head(base+5,1,std::integral_constant<int,6>{});
        compute_head(base+6,0,std::integral_constant<int,7>{});
        compute_head(base+7,1,std::integral_constant<int,0>{});
    };
    if constexpr (Compact) {
        // A separate final group makes the last head's prefetch and wait disappear.
        for (int base = 0; base < heads - 8; base += 8)
            compute_eight_heads(base);
        compute_eight_heads(heads - 8);
    } else {
        for (int base = 0; base < heads; base += 8)
            compute_eight_heads(base);
    }
    __builtin_amdgcn_fence(__ATOMIC_ACQ_REL, "workgroup");
    barrier();

    if constexpr (Compact && !UnitScale) {
        // The four floats in each MMAC accumulator already belong to adjacent keys.
        // Store from that lane directly. No later wave reads shared memory here.
        const I4 output_descriptor =
            WeightBufferLoad::make_descriptor(p.out + m0 * p.out_stride_m + n0);
        #pragma unroll
        for (int block = 0; block < key_tiles_per_wave; ++block) {
            const int col = col_wave * keys_per_wave + block * 16 + 4 * (lane / 16);
            const F4 scale = load_scale_buffer<4, true>(scale_descriptor, col, valid_n);
            #pragma unroll
            for (int m16 = 0; m16 < 2; ++m16) {
                const int row = (row_wave * 2 + m16) * 16 + lane % 16;
                const uint32_t offset = uint32_t(row * p.out_stride_m + col) * sizeof(float);
                const F4 scaled = sums[m16][block] * scale;
                asm volatile("buffer_store_dwordx4 %0,%1,%2,0 offen"
                             :: "v"(scaled), "v"(offset), "s"(output_descriptor) : "memory");
            }
        }
        wait_vm();
        return;
    }

    #pragma unroll
    for(int panel=0;panel<2;++panel){
        const int col=col_wave*keys_per_wave+panel*64+(lane%16)*4;
        if constexpr(UnitScale) consumer_scale[panel]=F4{1,1,1,1};
        else consumer_scale[panel]=load_scale_buffer<4,true>(scale_descriptor,col,valid_n);
    }
    I4 output_descriptor{};
    if constexpr (Compact)
        output_descriptor = WeightBufferLoad::make_descriptor(p.out + m0 * p.out_stride_m + n0);
    const bool vector_out = output_vector_aligned<AlignN>(p.out, p.out_stride_m);
    // Reuse 16 KiB only after the final Q/W handoff. Each wave owns 4 KiB.
    // F4-aligned XOR swizzle redistributes the MMAC ownership into consecutive
    // lane stores. Four M16 stages cover the full 64 KiB CTA output.
    using LdsF4 = F4 __attribute__((address_space(3)));
    auto *output_lds =
        reinterpret_cast<LdsF4 *>(uintptr_t(uint32_t(reinterpret_cast<uintptr_t>(shared))));
#pragma unroll
    for (int m16 = 0; m16 < 2; ++m16) {
        for (int panel=0;panel<2;++panel) {
        const int producer_row = lane % 16;
        Window bounds{0, p.n};
        if constexpr (CleanLogits) {
            if (!tile_full && (is_even_m || (row_wave*2+m16)*16 + producer_row < valid_m))
                bounds = load_window(p.ks, p.ke, p.n, m0 + (row_wave*2+m16)*16 + producer_row);
        }
#pragma unroll
        for (int n16 = 0; n16 < 4; ++n16) {
            const int producer_col = n16 * 16 + 4 * (lane / 16);
            const int swizzled_col = producer_col ^ (producer_row << 2);
            F4 result = sums[m16][panel*4+n16];
            if constexpr (CleanLogits) {
                if (!tile_full) {
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const int64_t col = n0 + col_wave * keys_per_wave + panel*64 + producer_col + j;
                        result[j] =
                            bounds.start <= col && col < bounds.end ? result[j] : -__builtin_inff();
                    }
                }
            }
            output_lds[wave * 256 + producer_row * 16 + swizzled_col / 4] = result;
        }
        // This wave owns its 4 KiB region. Drain writes before cross-lane reads.
        __builtin_hcu_sched_barrier(0);
        __builtin_amdgcn_fence(__ATOMIC_ACQ_REL, "workgroup");
        __builtin_hcu_sched_barrier(0);
        if constexpr (AlignN == 4) {
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const int consumer_row = 4 * r + lane / 16;
                const int consumer_col = 4 * (lane % 16);
                const int swizzled_col = consumer_col ^ (consumer_row << 2);
                const F4 result = output_lds[wave * 256 + consumer_row * 16 + swizzled_col / 4];
                const int64_t row = m0 + (row_wave*2+m16)*16 + consumer_row;
                const int64_t col = n0 + col_wave * keys_per_wave + panel*64 + consumer_col;
                bool valid = true;
                if constexpr (!is_even_m)
                    valid = (row_wave*2+m16)*16 + consumer_row < valid_m;
                if constexpr (!is_even_n)
                    valid = valid && col_wave * keys_per_wave + panel*64 + consumer_col < valid_n;
                if (valid) {
                    float *out = p.out + row * p.out_stride_m + col;
                    const F4 scaled = result * consumer_scale[panel];
                    if constexpr (Compact) {
                        const uint32_t offset = uint32_t((row - m0) * p.out_stride_m + col - n0) * sizeof(float);
                        asm volatile("buffer_store_dwordx4 %0,%1,%2,0 offen"
                                     :: "v"(scaled), "v"(offset), "s"(output_descriptor) : "memory");
                    } else {
                        store_logits4(out, scaled, vector_out);
                    }
                }
            }
        } else {
            store_logits_narrow<AlignN, is_even_m>(p, shared_base, m0, n0, m16, valid_m, valid_n,
                                                   wave, lane);
        }
        // Complete all reads before the next M16 overwrites this scratch.
        __builtin_hcu_sched_barrier(0);
        __builtin_amdgcn_fence(__ATOMIC_ACQ_REL, "workgroup");
        __builtin_hcu_sched_barrier(0);
    }
    }
    wait_vm(); // Explicit completion of this wave's output stores.
}


template<bool Packed>
__global__ void xt_prepare_head_weights(const float *weights, float *out, int m, int n,
                                        const int32_t* ends) {
    const int64_t first_row = int64_t(blockIdx.y) * m + blockIdx.x * 64;
    const auto *input = reinterpret_cast<const float4 *>(weights + first_row * 64);
    __shared__ float tile[64][65];
    unsigned largest = 0;
    for (int j = threadIdx.x; j < 1024; j += blockDim.x) {
        const float4 v = input[j];
        const int row = j / 16;
        const int head = (j % 16) * 4;
        tile[row][head] = v.x;
        tile[row][head + 1] = v.y;
        tile[row][head + 2] = v.z;
        tile[row][head + 3] = v.w;
        largest = max(largest, __float_as_uint(v.x) & 0x7fffffffu);
        largest = max(largest, __float_as_uint(v.y) & 0x7fffffffu);
        largest = max(largest, __float_as_uint(v.z) & 0x7fffffffu);
        largest = max(largest, __float_as_uint(v.w) & 0x7fffffffu);
    }
    // Keep the unscaled path if any coefficient could overflow under multiplication by 2^25.
    const int extreme = __syncthreads_or(largest > __float_as_uint(0x1.fffffep102f));
    if constexpr (Packed) {
        // Four heads per padded row, 16 rows per 64-query block. The guard
        // flag is still in row 63. Each lane consumes rows r and r + 16.
        for (int j = threadIdx.x; j < 2048; j += blockDim.x) {
            const int head = j / 32;
            const int row = (j / 16 % 2) * 32 + j % 16;
            const int64_t storage_row = first_row + head / 4;
            const int column = n + (head % 4) * 128 + (j % 32) * 4;
            const float a = extreme ? tile[row][head] : tile[row][head] * 0x1p25f;
            const float b = extreme ? tile[row + 16][head] : tile[row + 16][head] * 0x1p25f;
            *reinterpret_cast<F4 *>(out + storage_row * (n + 512) + column) = F4{a, a, b, b};
        }
    } else {
        for (int j = threadIdx.x; j < 4096; j += blockDim.x) {
            const int head = j / 64;
            const int row = j % 64;
            const int64_t storage_row = first_row + head / 8;
            const int column = n + (head % 8) * 64 + row;
            out[storage_row * (n + 512) + column] = extreme ? tile[row][head] : tile[row][head] * 0x1p25f;
        }
    }
    // Encode the upper tile count and the slow-weight flag in a single
    // FP32 value. The count is exactly representable for every legal shape.
    // Interleaved CP rows need not be monotone, so reduce the whole wave.
    if constexpr (Packed) {
        if (threadIdx.x < 64) {
            int limit = n;
            if (ends) {
                limit = min(n, max(0, ends[first_row + threadIdx.x]));
                #pragma unroll
                for (int delta = 32; delta; delta >>= 1)
                    limit = max(limit, __shfl_xor(limit, delta, 64));
            }
            if (threadIdx.x == 0) {
                const float tiles = float((limit + 255) / 256);
                out[(first_row + 63) * (n + 512) + n + 511] = extreme ? -tiles : tiles;
            }
        }
    } else if (threadIdx.x == 0) {
        out[(first_row + 63) * (n + 512) + n + 511] = float(extreme);
    }
}
template<bool Compact, bool FinalRows = false, bool Packed = false>
__device__ __forceinline__ void compute_tile(MqaFp8Params p,uint8_t* tile) {

    if constexpr (Compact) {
        p.m = cached_tail::rows;
        p.n = cached_tail::columns;
        p.out_stride_m = cached_tail::columns + 512;
    }
    int64_t row=int64_t(blockIdx.z)*p.m+(FinalRows ? int64_t(cached_tail::query_tiles) : int64_t(reordered_tile<Compact>().y))*64;
    const float meta = p.out[(row + 63) * p.out_stride_m + p.n + 511];
    if constexpr (Packed) {
        // Skip only tiles outside every query's exclusive end. The selector
        // still masks individual rows of a partly visible tile.
        if (reordered_tile<false>().x >= fabsf(meta)) return;
    }
    if (Packed ? meta < 0.f : meta != 0.f)
        mqa_fp8_body<true,true,4,false,false,false,false,Compact,FinalRows,Packed>(p,tile);
    else
        mqa_fp8_body<true,true,4,false,false,false,true,Compact,FinalRows,Packed>(p,tile);

}
template<int PackedColumns>
__global__ __launch_bounds__(256) void xt_mqa(MqaFp8Params p){
    __shared__ __align__(256) uint8_t tile[16384];
    if constexpr (PackedColumns > 0) {
        p.n = PackedColumns;
        p.out_stride_m = PackedColumns + 512;
    }
    compute_tile<false, false, PackedColumns != 0>(p,tile);
}
__global__ __launch_bounds__(256) void xt_mqa_causal(MqaFp8Params p){
    __shared__ __align__(256) uint8_t tile[16384];
    if (blockIdx.x >= cached_tail::total)
        compute_tile<true, true>(p, tile);
    else
        compute_tile<true>(p, tile);
}
template<int PackedColumns>
int run_xt_score(const uint8_t *q, const uint8_t *k, const float *w, const float *scale,
                      float *out, int padded_m, int n, int prefix, int batch, hipStream_t stream) {
    if constexpr (PackedColumns > 0) {
        if (n != PackedColumns) return hipErrorInvalidValue;
    }
    if (padded_m % 64 || n % 256 || n <= 0 || padded_m <= 0 || batch <= 0) return -1;
    MqaFp8Params p{};
    p.q=q; p.kv=k; p.weights=w; p.kv_scale=scale; p.out=out;
    p.m=padded_m; p.n=n; p.d=128; p.h=64; p.weights_stride_m=64; p.out_stride_m=n+512;
    p.bounds_reserved=prefix;
    if constexpr (PackedColumns == 0) {
        // The compact causal kernel reads scalar weights and writes four floats at a time.
        if (n == cached_tail::columns && padded_m == cached_tail::rows &&
            prefix == cached_tail::prefix && (reinterpret_cast<uintptr_t>(out) & 15u) == 0) {
            xt_mqa_causal<<<dim3(cached_tail::total + cached_tail::key_tiles, 1, batch),256,0,stream>>>(p);
            return int(hipGetLastError());
        }
    }
    xt_mqa<PackedColumns><<<dim3(n/256,padded_m/64,batch),256,0,stream>>>(p);
    return int(hipGetLastError());
}
template<bool Packed>
int run_xt_guard(const uint8_t*q,const uint8_t*k,const float*w,const float*scale,float*out,
                            int m,int n,int prefix,int batch, hipStream_t stream,
                      const int32_t* ends) {
    if(m <= 0 || m % 64 || n <= 0 || n % 256 || batch <= 0)return hipErrorInvalidValue;
    xt_prepare_head_weights<Packed><<<dim3(m/64,batch),256,0,stream>>>(w,out,m,n,ends);
    return hipGetLastError();
}
template<int PackedColumns>
int run_xt(const uint8_t*q,const uint8_t*k,const float*w,const float*scale,float*out,
                      int m,int n,int prefix,int batch, hipStream_t stream,
                      const int32_t* ends) {
    int status=run_xt_guard<PackedColumns != 0>(q,k,w,scale,out,m,n,prefix,batch,stream,ends);
    if(status)return status;
    return run_xt_score<PackedColumns>(q,k,w,scale,out,m,n,prefix,batch,stream);
}

}
}
#endif

namespace lightop::glm_xt_mqa {
static at::Tensor logits_impl(const at::Tensor& q,const at::Tensor& keys,
 const at::Tensor& weights,const at::Tensor& scale,int64_t prefix,int64_t tail,
 const at::Tensor* ends) {
 TORCH_CHECK(q.is_cuda() && q.dim()==4 && q.scalar_type()==at::kFloat8_e4m3fn,
   "MQA native Q must be HIP E4M3FN [B,M,64,128]");
 const c10::cuda::CUDAGuard guard(q.device());
 hipDeviceProp_t properties{};
 TORCH_CHECK(hipGetDeviceProperties(&properties,q.get_device())==hipSuccess &&
   std::strncmp(properties.gcnArchName,"gfx938",6)==0,"MQA native requires gfx938");
 auto b=q.size(0),m=q.size(1),n=keys.dim()==3?keys.size(1):0;
 TORCH_CHECK(b>0 && b<=8 && m>0 && m%64==0 && n>0 && n%256==0 &&
   q.size(2)==64 && q.size(3)==128 && prefix>=0 && prefix<=INT_MAX &&
   tail>0 && tail<=m && b*m*(n+512)<=INT_MAX,"unsupported native MQA geometry");
 auto check=[&](const at::Tensor& t,at::ScalarType dtype,at::IntArrayRef shape) {
   TORCH_CHECK(t.device()==q.device() && t.scalar_type()==dtype && t.sizes()==shape &&
     t.is_contiguous() && reinterpret_cast<uintptr_t>(t.data_ptr())%32==0,"incompatible native MQA tensor metadata");
   TORCH_CHECK(!at::GradMode::is_enabled() || !t.requires_grad(),"native MQA is inference-only");
 };
 check(q,at::kFloat8_e4m3fn,{b,m,64,128});check(keys,at::kFloat8_e4m3fn,{b,n,128});
 check(weights,at::kFloat,{b,m,64});check(scale,at::kFloat,{b,n});
 TORCH_CHECK(!(m==6592 && n==65536 && prefix==124518 && tail>6554),"compact MQA defines only the 6554 logical tail rows");
 if (ends) {
     TORCH_CHECK(ends->device() == q.device() && ends->scalar_type() == at::kInt &&
                 ends->dim() == 1 && ends->numel() == b * m && ends->is_contiguous(),
                 "MQA ends must be contiguous int32 [B*M] on the query device");
 }
 auto out=at::empty({b,m,n+512},weights.options());
#if !defined(__HIP_DEVICE_COMPILE__) || defined(__gfx938__)
 // The public scorer also supports causal, compact-tail and smaller cases.
 // Keep those on their original layout and pair preparation with its reader.
 using namespace lightop::glm_xt_mqa_detail;
 auto run = run_xt<0>;
 const int cu = properties.multiProcessorCount;
 if ((cu == 64 || cu == 72) && n <= FullColumns && prefix >= 2 * n) {
     run = run_xt<DynamicPacked>;
     if (m >= 128 && n == FullColumns) run = run_xt<FullColumns>;
     if (m >= 128 && n == TrimmedColumns) run = run_xt<TrimmedColumns>;
 }
 int rc=run(reinterpret_cast<const uint8_t*>(q.data_ptr()),
   reinterpret_cast<const uint8_t*>(keys.data_ptr()),weights.data_ptr<float>(),scale.data_ptr<float>(),
   out.data_ptr<float>(),m,n,prefix,b,at::cuda::getCurrentCUDAStream(),
   ends ? ends->data_ptr<int32_t>() : nullptr);
 TORCH_CHECK(rc==hipSuccess,"MQA HIP launch failed: ",hipGetErrorString(static_cast<hipError_t>(rc)));
#endif
 return out.slice(1,0,tail).slice(2,0,n);
}

at::Tensor logits(const at::Tensor& q, const at::Tensor& keys,
                  const at::Tensor& weights, const at::Tensor& scale,
                  int64_t prefix, int64_t tail) {
    return logits_impl(q, keys, weights, scale, prefix, tail, nullptr);
}

// Only logits before the per-row exclusive ends are defined. Keep this
// entry point separate so older callers still get the full-width result.
at::Tensor bounded_logits(const at::Tensor& q, const at::Tensor& keys,
                          const at::Tensor& weights, const at::Tensor& scale,
                          const at::Tensor& ends) {
    const int64_t n = keys.dim() == 3 ? keys.size(1) : 0;
    const int64_t m = q.dim() == 4 ? q.size(1) : 0;
    return logits_impl(q, keys, weights, scale, 2 * n, m, &ends);
}
} // namespace lightop::glm_xt_mqa
