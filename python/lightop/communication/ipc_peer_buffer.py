# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Opt-in, single-host peer buffers for HCU communication."""

import ctypes
import socket

import torch
import torch.distributed as dist

from .. import op


class IpcPeerBuffer:
    """Manage a single-host HIP IPC workspace with size bytes per slot.

    Pass a CPU control group with matching ranks to exchange IPC handles.
    Double buffering requires native peer synchronization. Serialize calls
    and graph replays on one stream, in the same order across ranks.
    """

    @staticmethod
    def supports_graph_double_buffer() -> bool:
        return callable(getattr(op, "ipc_stage_indirect", None)) and callable(
            getattr(op, "ipc_rotate_barrier", None)
        )

    def __init__(
        self,
        group,
        size: int,
        device: torch.device,
        control_group=None,
        *,
        peer_sync: bool = False,
        data_fine_grained: bool = False,
        double_buffer: bool = False,
        native_sync: bool = True,
    ) -> None:
        self.group = group
        self.control_group = control_group if control_group is not None else group
        self.rank = group.rank()
        if group.size() not in (2, 4, 8) or size <= 0 or size % 4:
            raise ValueError(
                "HIP IPC requires 2, 4, or 8 ranks and a positive word-aligned capacity"
            )
        self.size = size
        self.device = device
        self.double_buffer = double_buffer and peer_sync and native_sync
        # A local failure must not strand other ranks in handle exchange.
        # Retain the hostname-only handshake with older single-slot workers.
        identity = socket.gethostname()
        if self.double_buffer:
            identity = (identity, size) if self.supports_graph_double_buffer() else None
        hosts = [None] * group.size()
        dist.all_gather_object(hosts, identity, group=self.control_group)
        if None in hosts or len(set(hosts)) != 1:
            raise ValueError("HIP IPC requires one host and compatible buffer settings")

        self.hip = ctypes.CDLL("libamdhip64.so")
        # Use one export for payload and native flags. Mapping a second
        # allocation could otherwise fail after the first was opened.
        stride = (size + 15) & ~15
        payload = 2 * stride if self.double_buffer else size
        flag_offset = (payload + 127) & ~127
        use_flags = peer_sync and native_sync
        self.storage, self.peers = self._allocate(
            flag_offset + 128 if use_flags else payload,
            fine_grained=(peer_sync or data_fine_grained),
        )
        self.local = self.peers[self.rank : self.rank + 1]
        self._write = self._read = self.peers
        if self.double_buffer:
            # The table stays at a fixed graph address. Only the GPU swaps
            # entries, so capture does not advance the slot or freeze parity.
            self._slots = torch.stack((self.peers, self.peers + stride))
            self._write, self._read = self._slots.unbind()
            self._destination = self._write[self.rank : self.rank + 1]
        self.flags = None
        if use_flags:
            self.flag_storage = ctypes.c_void_p(self.storage.value + flag_offset)
            self.flags = self.peers + flag_offset
        else:
            self.fence = torch.zeros(1, dtype=torch.int32, device=device)
        self.completed = torch.cuda.Event()
        self.completed.record()

    def _allocate(self, size, *, fine_grained=False):
        storage = ctypes.c_void_p()
        local_handle = _HipIpcHandle()
        try:
            if fine_grained:
                # System-scope atomics require fine-grained memory.
                self._check(
                    self.hip.hipExtMallocWithFlags(
                        ctypes.byref(storage), ctypes.c_size_t(size), ctypes.c_uint(1)
                    )
                )
                self._check(self.hip.hipMemset(storage, 0, ctypes.c_size_t(size)))
                self._check(self.hip.hipDeviceSynchronize())
            else:
                self._check(self.hip.hipMalloc(ctypes.byref(storage), ctypes.c_size_t(size)))
            self._check(self.hip.hipIpcGetMemHandle(ctypes.byref(local_handle), storage))
            handle = bytes(local_handle)
        except RuntimeError:
            handle = None

        # Even a rank that failed to export must participate: peers cannot
        # enter the next handle exchange or start reading a partial mapping.
        handles = [None] * self.group.size()
        dist.all_gather_object(handles, handle, group=self.control_group)
        mapped = []
        try:
            if None in handles:
                raise RuntimeError("Could not export HIP IPC storage on every rank")
            pointers = []
            try:
                for rank, handle in enumerate(handles):
                    if rank == self.rank:
                        pointers.append(storage.value)
                    else:
                        peer = ctypes.c_void_p()
                        self._check(
                            self.hip.hipIpcOpenMemHandle(
                                ctypes.byref(peer), _HipIpcHandle.from_buffer_copy(handle),
                                ctypes.c_uint(1),
                            )
                        )
                        mapped.append(peer)
                        pointers.append(peer.value)
                table = torch.tensor(pointers, dtype=torch.int64, device=self.device)
                ready = True
            except RuntimeError:
                ready = False
            status = [None] * self.group.size()
            dist.all_gather_object(status, ready, group=self.control_group)
            if not all(status):
                raise RuntimeError("Could not import HIP IPC storage on every rank")
        except Exception:
            for peer in mapped:
                self.hip.hipIpcCloseMemHandle(peer)
            if storage.value:
                self.hip.hipFree(storage)
            raise
        return storage, table

    def _check(self, code):
        if code:
            raise RuntimeError(f"HIP IPC operation failed with HIP status {code}")

    def start(self) -> None:
        self.completed.wait()

    def finish(self) -> None:
        self.completed.record()

    def barrier(self) -> None:
        # Publish the copy before peer reads and prevent the next collective
        # from reusing the same staging bytes until all peer reads have finished.
        if self.flags is None:
            dist.all_reduce(self.fence, group=self.group)
        else:
            op.ipc_barrier(self.flags, self.flag_storage.value, self.rank)

    def _stage(self, words, block):
        if self.double_buffer:
            op.ipc_stage_indirect(words, self._destination, block)
        else:
            op.ipc_all_gather_stage(words, self.storage.value, 0, block)

    def _publish(self):
        if self.double_buffer:
            # Before any rank can reuse slot N, all peers have published
            # N+1, which follows their reads of N on the same stream.
            op.ipc_rotate_barrier(self.flags, self.flag_storage.value, self.rank, self._slots)
        else:
            self.barrier()

    def _complete(self):
        if not self.double_buffer:
            self.barrier()
        self.finish()

    def all_gather(
        self,
        output: torch.Tensor,
        input: torch.Tensor,
        block: int = 2048,
        *,
        row_words: int = 0,
        expand_bf16: bool = False,
    ) -> None:
        """Gather int32 storage views into output on the current stream.

        A nonzero row_words interleaves rows across ranks. With expand_bf16
        each packed pair is converted to two FP32 values during the copy.
        """
        words = input.numel()
        size = self.group.size()
        if (
            input.dtype != torch.int32
            or output.dtype != torch.int32
            or input.device != self.device
            or output.device != self.device
            or not input.is_contiguous()
            or not output.is_contiguous()
            or block <= 0
            or row_words < 0
            or not 0 < words * 4 <= self.size
            or output.numel() != words * size * (2 if expand_bf16 else 1)
            or (expand_bf16 and not row_words)
            or (row_words and words % row_words)
        ):
            raise ValueError("Invalid word layout for the HIP IPC buffer")
        self.start()
        self._stage(input, block)
        self._publish()
        op.ipc_all_gather_pull(
            self._read, output, 0, words, block, self.rank, row_words, expand_bf16
        )
        self._complete()

    gather = all_gather

    def exchange_heads(self, input: torch.Tensor, block: int = 2048) -> torch.Tensor:
        """Pull this owner's rows from each peer into token-major column order.

        Each rank stages [owners * rows, local_columns]. All ranks must use
        equal shapes and dtypes, and replay collectives in the same order.
        """
        ranks = self.group.size()
        if (
            input.ndim != 2
            or input.device != self.device
            or input.size(0) % ranks
            or input.size(1) * input.element_size() % 4
            or not 0 < input.nbytes <= self.size
            or block <= 0
        ):
            raise ValueError("Expected word-aligned IPC head partitions")
        if not input.is_contiguous() or input.storage_offset():
            input = input.clone(memory_format=torch.contiguous_format)
        rows, cols = input.shape
        output = input.new_empty((rows // ranks, cols * ranks))
        words = input.nbytes // (4 * ranks)
        row_words = cols * input.element_size() // 4
        self.start()
        self._stage(input.view(torch.int32), block)
        self._publish()
        # The offset skips all preceding owners. Interleaving these rows
        # writes adjacent head slices without gathering the other owners.
        op.ipc_all_gather_pull(
            self._read, output.view(torch.int32), self.rank * words,
            words, block, self.rank, row_words, False,
        )
        self._complete()
        return output

    def all_gather_quantized(self, values: torch.Tensor, scales: torch.Tensor):
        """Gather symmetric INT8 rows and exact FP32 scales in one publication."""
        ranks = self.group.size()
        if (
            values.device != self.device
            or scales.device != self.device
            or values.dtype != torch.int8
            or scales.dtype != torch.float32
            or values.ndim != 2
            or not values.numel()
            or values.size(1) % 4
            or scales.numel() != values.size(0)
            or values.nbytes + scales.nbytes > self.size
        ):
            raise ValueError("Invalid IPC INT8 operand or FP32 scales")
        rows, width = values.shape
        gathered = values.new_empty((ranks * rows, width))
        factors = scales.new_empty((ranks * rows, 1))
        self.start()
        op.ipc_copy_quantized(
            self._write, values.contiguous(), scales.contiguous(), self.rank, False
        )
        self._publish()
        op.ipc_copy_quantized(self._read, gathered, factors, self.rank, True)
        self._complete()
        return gathered, factors


class _HipIpcHandle(ctypes.Structure):
    _fields_ = [("opaque", ctypes.c_char * 64)]
