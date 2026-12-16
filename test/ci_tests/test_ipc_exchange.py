# SPDX-License-Identifier: Apache-2.0
"""torchrun --standalone --nproc-per-node=4 -m pytest -q test_ipc_exchange.py"""

import os

import pytest
import torch
import torch.distributed as dist


def test_ipc_exchange():
    if int(os.getenv("WORLD_SIZE", 1)) not in (2, 4, 8) or torch.version.hip is None:
        pytest.skip("requires a single host with peer-connected HCU ranks")
    from lightop.communication import IpcPeerBuffer

    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    if not dist.is_initialized():
        dist.init_process_group("nccl")
    world = dist.get_world_size()
    control = dist.new_group(backend="gloo")
    peer = IpcPeerBuffer(
        dist.group.WORLD, 4 << 20, torch.device("cuda", rank), control, peer_sync=True
    )
    torch.manual_seed(567 + rank)
    stream = torch.cuda.Stream()
    graphs = []
    for rows, width in [(3, 14), (24, 3072), (7, 256)]:
        heads = torch.empty((world * rows, width + 1), dtype=torch.bfloat16, device="cuda")[:, 1:]
        q = torch.empty((rows, width * 2), dtype=torch.int8, device="cuda")
        scale = torch.empty((rows, 1), dtype=torch.float32, device="cuda")
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            peer.exchange_heads(heads)
            peer.all_gather_quantized(q, scale)
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            result = peer.exchange_heads(heads)
            values, factors = peer.all_gather_quantized(q, scale)
            # An odd number of exchanges must not leave a stale slot.
            again = peer.exchange_heads(heads)
        graphs.append((graph, heads, q, scale, result, values, factors, again))

    for step in range(36):
        graph, heads, q, scale, result, values, factors, again = graphs[step % len(graphs)]
        heads.normal_()
        q.random_(-127, 128)
        scale.normal_()
        graph.replay()
        parts = torch.empty_like(heads, memory_format=torch.contiguous_format)
        dist.all_to_all_single(parts, heads.contiguous())
        expected = parts.view(world, -1, heads.size(1)).transpose(0, 1).flatten(1)
        for actual in (result, again):
            assert torch.equal(actual.view(torch.uint8), expected.view(torch.uint8))
        for local, actual in ((q, values), (scale, factors)):
            reference = torch.empty_like(actual)
            dist.all_gather_into_tensor(reference, local)
            assert torch.equal(actual.view(torch.uint8), reference.view(torch.uint8))

    for graph, *_ in graphs:
        graph.reset()
    with pytest.raises(ValueError):
        peer.exchange_heads(heads[:, :-1])
    with pytest.raises(ValueError):
        peer.all_gather_quantized(q, scale[:-1])
    dist.barrier()

    # An export error on just one rank must not leave peers in a collective.
    class FailedExport(IpcPeerBuffer):
        def _check(self, code):
            super()._check(code)
            if self.rank == 0:
                raise RuntimeError("injected HIP error")

    with pytest.raises(RuntimeError, match="export"):
        FailedExport(dist.group.WORLD, 4096, torch.device("cuda", rank), control)
    dist.barrier()
