# Single-host peer exchange

Create one `lightop.communication.IpcPeerBuffer` per model group, before graph capture.
The CPU control group and device group need the same members in the same order.
The native barrier uses fine-grained HIP IPC memory on peer-connected HCU devices.

```python
from lightop.communication import IpcPeerBuffer

buffer = IpcPeerBuffer(
    device_group, capacity_bytes, device, control_group=cpu_group,
    peer_sync=True, double_buffer=False,
)
full_rows = buffer.exchange_heads(local_heads)
values, scales = buffer.all_gather_quantized(local_int8, local_scale)
```

Use equal padded shapes and the same collective order on every rank. Keep the buffer
alive through graph destruction. Serialize replays and eager calls on one model
stream. With a single slot, the device publishes staged data before reads
and waits for the last reader before reuse.

With `peer_sync=True`, `native_sync=True` and `double_buffer=True`, the
buffer reserves two slots, each rounded up to 16 bytes. The device swaps
the write and read address rows in the publication barrier. Each rank
finishes reading publication N before publishing N+1. All peers therefore
finish reading N before its slot is reused for N+2. Gather, head exchange
and paired quantized gather share this sequence. Only actual publications
advance it, including across odd-length graphs and eager calls. Do not
run concurrent replays on this buffer.

Check `IpcPeerBuffer.supports_graph_double_buffer()` on every worker and
select one mode for the whole group before construction. If native peer
synchronization is disabled, the buffer uses the single-slot protocol.

- For group size P, each rank passes [P × rows, local columns] to `exchange_heads`.
  Each owner receives [rows, P × local columns], ordered by source rank. Each row
  must contain a whole number of 32-bit words. The input must fit the buffer.
- For `all_gather_quantized`, supply [rows, width] INT8 values and one FP32 scale
  per row. Width must be divisible by four. Reserve at least rows × (width + 4)
  bytes. Outputs are dense [P × rows, width] and [P × rows, 1] in rank order.
  This operator performs no quantization or conversion.

Build the communication kernels and Python package together. The new quantized
method needs `lightop.op.ipc_copy_quantized`. Select a fallback collectively before
capture if any rank lacks the required entry points or IPC support.

```bash
torchrun --standalone --nproc-per-node=4 -m pytest -q test/ci_tests/test_ipc_exchange.py
torchrun --standalone --nproc-per-node=4 test/benchmarks/ipc_exchange.py
```
