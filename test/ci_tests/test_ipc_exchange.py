# SPDX-License-Identifier: Apache-2.0
"""torchrun --standalone --nproc-per-node=4 -m pytest -q test_ipc_exchange.py"""

import os

import pytest
import torch
import torch.distributed as dist


@pytest.mark.parametrize("double_buffer", [False, True])
def test_ipc_exchange(double_buffer):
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
        dist.group.WORLD, (4 << 20) + 4, torch.device("cuda", rank), control,
        peer_sync=True, double_buffer=double_buffer,
    )
    assert peer.double_buffer == double_buffer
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

    marker = torch.tensor([rank], device="cuda", dtype=torch.int32)
    collected = marker.new_empty(world)
    original = peer.peers.clone()
    for step in range(36):
        graph, heads, q, scale, result, values, factors, again = graphs[step % len(graphs)]
        heads.normal_()
        q.random_(-127, 128)
        scale.normal_()
        # Mix odd graphs, consecutive replays, eager calls and non-IPC work.
        if step % 4 == 1:
            marker.fill_(step * world + rank)
            peer.all_gather(collected, marker)
            assert torch.equal(collected, torch.arange(world, device="cuda") + step * world)
        if double_buffer:
            before = peer._write.clone()
        graph.replay()
        if double_buffer:
            assert torch.equal(peer._read, before)
            assert not torch.equal(peer._write, before)
            assert torch.equal(peer.peers, original)
        parts = torch.empty_like(heads, memory_format=torch.contiguous_format)
        dist.all_to_all_single(parts, heads.contiguous())
        expected = parts.view(world, -1, heads.size(1)).transpose(0, 1).flatten(1)
        for actual in (result, again):
            assert torch.equal(actual.view(torch.uint8), expected.view(torch.uint8))
        for local, actual in ((q, values), (scale, factors)):
            reference = torch.empty_like(actual)
            dist.all_gather_into_tensor(reference, local)
            assert torch.equal(actual.view(torch.uint8), reference.view(torch.uint8))

    # Replay without any host checks or intervening rank synchronization.
    # Every graph publishes three times. Vary the graph order, include
    # consecutive identical buckets and change payloads at every boundary.
    errors = torch.zeros((), device="cuda", dtype=torch.int64)
    for step in range(120):
        idx = (step // 2 + step // 5) % len(graphs)
        graph, heads, q, scale, result, values, factors, again = graphs[idx]
        token = step - 60
        heads.fill_(token + rank)
        q.fill_(token - rank)
        scale.fill_(token + rank)
        graph.replay()
        for src in range(world):
            for actual in (result, again):
                part = actual.view(actual.size(0), world, -1)[:, src]
                errors.add_((part != token + src).sum())
            errors.add_((values.view(world, -1)[src] != token - src).sum())
            errors.add_((factors.view(world, -1)[src] != token + src).sum())
    assert errors.item() == 0
    for graph, *_ in graphs:
        graph.reset()
    with pytest.raises(ValueError):
        peer.exchange_heads(heads[:, :-1])
    with pytest.raises(ValueError):
        peer.all_gather_quantized(q, scale[:-1])
    dist.barrier()

    if double_buffer:
        # Fail before mapping if a peer uses a different stride.
        with pytest.raises(ValueError, match="compatible buffer"):
            IpcPeerBuffer(
                dist.group.WORLD, 4096 + 16 * rank, torch.device("cuda", rank),
                control, peer_sync=True, double_buffer=True,
            )

    # An export error on just one rank must not leave peers in a collective.
    class FailedExport(IpcPeerBuffer):
        def _check(self, code):
            super()._check(code)
            if self.rank == 0:
                raise RuntimeError("injected HIP error")

    with pytest.raises(RuntimeError, match="export"):
        FailedExport(dist.group.WORLD, 4096, torch.device("cuda", rank), control)
    dist.barrier()
