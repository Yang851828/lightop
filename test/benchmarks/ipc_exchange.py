# SPDX-License-Identifier: Apache-2.0
"""torchrun --standalone --nproc-per-node=4 test/benchmarks/ipc_exchange.py"""

import os
import statistics

import torch
import torch.distributed as dist

from lightop.communication import IpcPeerBuffer


def measure(name, tensors, reference, candidate):
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    graphs, outputs = [], []
    for fn in (reference, candidate):
        with torch.cuda.stream(stream):
            for _ in range(3):
                fn(*tensors)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            outputs.append(fn(*tensors))
        graphs.append(graph)
    torch.cuda.synchronize()
    times = [[], []]
    for repeat in range(9):
        for x in tensors:
            if x.dtype == torch.int8:
                x.random_(-127, 128)
            else:
                x.normal_()
        for i in (repeat % 2, 1 - repeat % 2):
            dist.barrier()
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(101):
                graphs[i].replay()
            end.record()
            end.synchronize()
            us = torch.tensor(start.elapsed_time(end) * 1000 / 101, device="cuda")
            dist.all_reduce(us, op=dist.ReduceOp.MAX)
            times[i].append(us.item())
        for ref, got in zip(outputs[0], outputs[1], strict=True):
            assert torch.equal(ref.view(torch.uint8), got.view(torch.uint8))
    if dist.get_rank() == 0:
        print(name, list(tensors[0].shape), *map(statistics.median, times), flush=True)
    for graph in graphs:
        graph.reset()


def main():
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl")
    world = dist.get_world_size()
    torch.manual_seed(781 + rank)
    buffer = IpcPeerBuffer(
        dist.group.WORLD, 4 << 20, torch.device("cuda", rank),
        dist.new_group(backend="gloo"), peer_sync=True,
    )

    double = IpcPeerBuffer(
        dist.group.WORLD, buffer.size, buffer.device, buffer.control_group,
        peer_sync=True, double_buffer=True,
    )

    def gather(x):
        out = x.new_empty((world * x.size(0), x.size(1)))
        dist.all_gather_into_tensor(out, x)
        return out

    def ipc_gather(x, channel=buffer):
        out = x.new_empty((world * x.size(0), x.size(1)))
        channel.all_gather(out.view(torch.int32), x.view(torch.int32))
        return (out,)

    def exchange(x):
        parts = torch.empty_like(x)
        dist.all_to_all_single(parts, x)
        return (parts.view(world, -1, x.size(1)).transpose(0, 1).flatten(1),)

    if rank == 0:
        print("operation local_shape reference_us candidate_us")
    for rows in (6, 12, 24, 48):
        x = torch.zeros(rows, 7168, device="cuda", dtype=torch.bfloat16)
        q = torch.zeros_like(x, dtype=torch.int8)
        scale = torch.ones(rows, 1, device="cuda")
        heads = x.new_zeros((rows * world, 12288 // world))
        measure("gather", (x,), lambda v: (gather(v),), ipc_gather)
        measure("heads", (heads,), exchange, lambda v: (buffer.exchange_heads(v),))
        measure(
            "pair", (q, scale), lambda v, s: (gather(v), gather(s)),
            buffer.all_gather_quantized,
        )
        measure("gather_single_vs_double", (x,), ipc_gather, lambda v: ipc_gather(v, double))
        measure("heads_single_vs_double", (heads,), lambda v: (buffer.exchange_heads(v),),
                lambda v: (double.exchange_heads(v),))
        measure("pair_single_vs_double", (q, scale), buffer.all_gather_quantized,
                double.all_gather_quantized)
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
