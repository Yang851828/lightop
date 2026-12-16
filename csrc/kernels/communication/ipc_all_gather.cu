// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include "communication.h"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <hip/hip_runtime.h>

#include <limits>
#include <type_traits>

namespace lightop::communication {
namespace {

constexpr int kThreads = 256;
using Words4 = uint32_t __attribute__((ext_vector_type(4)));

template <typename T, bool non_temporal, bool indirect = false>
__global__ void ipc_copy_kernel(const T* source, std::conditional_t<indirect, const int64_t, T>* dst,
                                int64_t count, int tile) {
    T* output;
    if constexpr (indirect) {
        output = reinterpret_cast<T*>(*dst);
    } else {
        output = dst;
    }
    const int64_t begin = static_cast<int64_t>(blockIdx.x) * tile;
    const int64_t end = count < begin + tile ? count : begin + tile;
    for (int64_t i = begin + threadIdx.x; i < end; i += blockDim.x) {
        if constexpr (non_temporal) {
            output[i] = __builtin_nontemporal_load(source + i);
        } else {
            output[i] = source[i];
        }
    }
}

__device__ __forceinline__ uint64_t expand_pair(uint32_t pair) {
    return (static_cast<uint64_t>(pair & 0xffff0000u) << 32) | (pair << 16);
}

template <typename T, bool expand_bf16>
__global__ void ipc_all_gather_pull_kernel(const int64_t* peers, uint32_t* output, int64_t slot,
                                           int64_t words, int64_t row_words, int local_rank,
                                           int ranks, int tile) {
    const int rank = (blockIdx.x + local_rank) & (ranks - 1);
    const auto* source = reinterpret_cast<const T*>(peers[rank]) + slot;
    const int64_t begin = static_cast<int64_t>(blockIdx.y) * tile;
    const int64_t end = words < begin + tile ? words : begin + tile;
    for (int64_t i = begin + threadIdx.x; i < end; i += blockDim.x) {
        const int64_t index = row_words ? (i / row_words * ranks + rank) * row_words + i % row_words
                                        : rank * words + i;
        const T value = source[i];
        if constexpr (expand_bf16) {
            if constexpr (sizeof(T) == sizeof(Words4)) {
                using Output = uint64_t __attribute__((ext_vector_type(4)));
                Output expanded{};
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    expanded[j] = expand_pair(value[j]);
                }
                // Split the 256-bit result into naturally aligned stores.
                auto* dst = reinterpret_cast<uint64_t*>(output) + index * 4;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    dst[j] = expanded[j];
                }
            } else {
                output[index * 2] = value << 16;
                output[index * 2 + 1] = value & 0xffff0000u;
            }
        } else {
            reinterpret_cast<T*>(output)[index] = value;
        }
    }
}

// One grid copies a complete operand and its per-row FP32 scales. Keep
// separate dense tensors at the GEMM boundary and pack only in IPC storage.
template <typename T, bool pull>
__global__ void ipc_pair_kernel(const int64_t* peers, T* values, uint32_t* scales,
                                int64_t count, int64_t rows, int rank, int ranks) {
    const int peer = pull ? (blockIdx.x + rank) & (ranks - 1) : rank;
    const int part = pull ? peer : 0;
    auto* base = reinterpret_cast<T*>(peers[peer]);
    if (blockIdx.y == 0) {
        auto* packed = reinterpret_cast<uint32_t*>(base + count);
        for (int64_t i = threadIdx.x; i < rows; i += blockDim.x) {
            if constexpr (pull) {
                scales[part * rows + i] = packed[i];
            } else {
                packed[i] = scales[i];
            }
        }
        return;
    }
    constexpr int tile = 8192 / sizeof(T);
    const int64_t begin = int64_t(blockIdx.y - 1) * tile;
    for (int64_t i = begin + threadIdx.x; i < count && i < begin + tile; i += blockDim.x) {
        if constexpr (pull) {
            values[part * count + i] = base[i];
        } else {
            base[i] = values[i];
        }
    }
}

void check_words(const at::Tensor& tensor) {
    TORCH_CHECK(tensor.is_cuda() && tensor.is_contiguous() && tensor.scalar_type() == at::kInt &&
                    tensor.numel() > 0,
                "IPC requires a nonempty contiguous device int32 tensor");
}

bool aligned4(const void* ptr) { return reinterpret_cast<uintptr_t>(ptr) % alignof(Words4) == 0; }

int num_tiles(int64_t count, int64_t block) {
    TORCH_CHECK(block > 0 && block <= std::numeric_limits<int>::max() &&
                    (count - 1) / block < std::numeric_limits<int>::max(),
                "Invalid IPC tile size or grid");
    return (count - 1) / block + 1;
}

}  // namespace

void ipc_all_gather_stage(const at::Tensor& input, int64_t local_address, int64_t slot_words,
                          int64_t block) {
    check_words(input);
    TORCH_CHECK(local_address > 0 && local_address % 4 == 0 && slot_words >= 0,
                "Invalid IPC staging address or slot");
    const auto* source = reinterpret_cast<const uint32_t*>(input.data_ptr<int32_t>());
    auto* target = reinterpret_cast<uint32_t*>(local_address) + slot_words;
    const auto count = input.numel();
    const auto tiles = num_tiles(count, block);
    const c10::cuda::CUDAGuard guard(input.device());
    const auto stream = at::cuda::getCurrentCUDAStream(input.get_device());
    if (aligned4(source) && aligned4(target) && count % 4 == 0 && block % 4 == 0) {
        ipc_copy_kernel<Words4, false><<<tiles, kThreads, 0, stream.stream()>>>(
            reinterpret_cast<const Words4*>(source), reinterpret_cast<Words4*>(target), count / 4,
            block / 4);
    } else {
        ipc_copy_kernel<uint32_t, false>
            <<<tiles, kThreads, 0, stream.stream()>>>(source, target, count, block);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void ipc_stage_indirect(const at::Tensor& input, const at::Tensor& destination, int64_t block) {
    check_words(input);
    TORCH_CHECK(destination.device() == input.device() && destination.numel() == 1 &&
                    destination.scalar_type() == at::kLong,
                "IPC stage needs one device pointer");
    const auto count = input.numel();
    const auto tiles = num_tiles(count, block);
    const c10::cuda::CUDAGuard guard(input.device());
    const auto stream = at::cuda::getCurrentCUDAStream(input.get_device());
    const auto* source = input.data_ptr<int32_t>();
    auto* target = destination.data_ptr<int64_t>();
    // Both payload slots are 16-byte aligned by IpcPeerBuffer.
    if (aligned4(source) && count % 4 == 0 && block % 4 == 0) {
        ipc_copy_kernel<Words4, false, true><<<tiles, kThreads, 0, stream.stream()>>>(
            reinterpret_cast<const Words4*>(source), target,
            count / 4, block / 4);
    } else {
        ipc_copy_kernel<uint32_t, false, true><<<tiles, kThreads, 0, stream.stream()>>>(
            reinterpret_cast<const uint32_t*>(source), target,
            count, block);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void ipc_all_gather_pull(const at::Tensor& peers, const at::Tensor& output, int64_t slot_words,
                         int64_t words, int64_t block, int64_t local_rank, int64_t row_words,
                         bool expand_bf16) {
    check_words(output);
    const auto ranks = peers.numel();
    TORCH_CHECK(peers.device() == output.device() && peers.is_contiguous() && peers.dim() == 1 &&
                    peers.scalar_type() == at::kLong && (ranks == 2 || ranks == 4 || ranks == 8) &&
                    local_rank >= 0 && local_rank < ranks,
                "Invalid IPC peer addresses or rank");
    TORCH_CHECK(slot_words >= 0 && words > 0 && row_words >= 0 &&
                    output.numel() / (ranks * (expand_bf16 ? 2 : 1)) == words &&
                    output.numel() % (ranks * (expand_bf16 ? 2 : 1)) == 0 &&
                    (!expand_bf16 || row_words > 0) && (!row_words || words % row_words == 0),
                "Invalid IPC output layout");
    const auto tiles = num_tiles(words, block);
    const c10::cuda::CUDAGuard guard(output.device());
    const auto stream = at::cuda::getCurrentCUDAStream(output.get_device());
    auto* target = reinterpret_cast<uint32_t*>(output.data_ptr<int32_t>());
    const auto* sources = peers.data_ptr<int64_t>();
    const dim3 grid(ranks, tiles);
    const bool vector = aligned4(target) && slot_words % 4 == 0 && words % 4 == 0 &&
                        row_words % 4 == 0 && block % 4 == 0;
    if (vector && expand_bf16) {
        ipc_all_gather_pull_kernel<Words4, true>
            <<<grid, kThreads, 0, stream.stream()>>>(sources, target, slot_words / 4, words / 4,
                                                     row_words / 4, local_rank, ranks, block / 4);
    } else if (vector) {
        ipc_all_gather_pull_kernel<Words4, false>
            <<<grid, kThreads, 0, stream.stream()>>>(sources, target, slot_words / 4, words / 4,
                                                     row_words / 4, local_rank, ranks, block / 4);
    } else if (expand_bf16) {
        ipc_all_gather_pull_kernel<uint32_t, true><<<grid, kThreads, 0, stream.stream()>>>(
            sources, target, slot_words, words, row_words, local_rank, ranks, block);
    } else {
        ipc_all_gather_pull_kernel<uint32_t, false><<<grid, kThreads, 0, stream.stream()>>>(
            sources, target, slot_words, words, row_words, local_rank, ranks, block);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void ipc_copy_quantized(const at::Tensor& peers, const at::Tensor& values,
                        const at::Tensor& scales, int64_t rank, bool pull) {
    const auto ranks = peers.numel();
    TORCH_CHECK(peers.is_cuda() && peers.scalar_type() == at::kLong && peers.dim() == 1 &&
                    peers.is_contiguous() && (ranks == 2 || ranks == 4 || ranks == 8) &&
                    rank >= 0 && rank < ranks, "Invalid IPC peers");
    TORCH_CHECK(values.device() == peers.device() && scales.device() == peers.device() &&
                    values.is_contiguous() && scales.is_contiguous() &&
                    values.scalar_type() == at::kChar && scales.scalar_type() == at::kFloat &&
                    values.dim() == 2 && values.size(1) > 0 && values.size(1) % 4 == 0 &&
                    values.size(0) > 0 && values.size(0) == scales.numel() &&
                    (!pull || values.size(0) % ranks == 0), "Invalid IPC quantized rows");
    const auto rows = values.size(0) / (pull ? ranks : 1);
    const auto bytes = rows * values.size(1);
    const auto tiles = num_tiles(bytes, 8192);
    TORCH_CHECK(tiles < 65535, "IPC quantized operand exceeds the grid limit");
    const c10::cuda::CUDAGuard guard(values.device());
    const auto stream = at::cuda::getCurrentCUDAStream(values.get_device());
    const dim3 grid(pull ? ranks : 1, tiles + 1);
    auto launch = [&](auto* data) {
        using T = std::remove_pointer_t<decltype(data)>;
        auto* scales_ptr = reinterpret_cast<uint32_t*>(scales.data_ptr<float>());
        const auto* ptrs = peers.data_ptr<int64_t>();
        if (pull) {
            ipc_pair_kernel<T, true><<<grid, kThreads, 0, stream.stream()>>>(
                ptrs, data, scales_ptr, bytes / sizeof(T), rows, rank, ranks);
        } else {
            ipc_pair_kernel<T, false><<<grid, kThreads, 0, stream.stream()>>>(
                ptrs, data, scales_ptr, bytes / sizeof(T), rows, rank, ranks);
        }
    };
    auto* data = values.data_ptr<int8_t>();
    if (aligned4(data) && bytes % sizeof(Words4) == 0) {
        launch(reinterpret_cast<Words4*>(data));
    } else {
        launch(data);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void ipc_copy_local(int64_t local_address, const at::Tensor& output) {
    check_words(output);
    TORCH_CHECK(local_address > 0 && local_address % 4 == 0, "Invalid IPC local address");
    constexpr int block = 2048;
    const auto count = output.numel();
    const auto tiles = num_tiles(count, block);
    const auto* source = reinterpret_cast<const uint32_t*>(local_address);
    auto* target = reinterpret_cast<uint32_t*>(output.data_ptr<int32_t>());
    const c10::cuda::CUDAGuard guard(output.device());
    const auto stream = at::cuda::getCurrentCUDAStream(output.get_device());
    if (aligned4(source) && aligned4(target) && count % 4 == 0) {
        ipc_copy_kernel<Words4, true><<<tiles, kThreads, 0, stream.stream()>>>(
            reinterpret_cast<const Words4*>(source), reinterpret_cast<Words4*>(target), count / 4,
            block / 4);
    } else {
        ipc_copy_kernel<uint32_t, true>
            <<<tiles, kThreads, 0, stream.stream()>>>(source, target, count, block);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace lightop::communication
