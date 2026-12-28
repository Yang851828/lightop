# SPDX-License-Identifier: Apache-2.0
"""Local iHC post/finish does not require an IPC group or a registered pool."""

import unittest
from unittest.mock import patch

import torch

from lightop.verify import ihc_local as op


def operands(rows, device):
    def ones(*shape, dtype=torch.float32):
        return torch.ones(shape, device=device, dtype=dtype)

    return (
        ones(rows, 7168, dtype=torch.bfloat16),
        ones(rows, 28672, dtype=torch.bfloat16),
        ones(rows, 4),
        ones(8, 28672).zero_(),
        ones(2),
        ones(8).zero_(),
        ones(7168, dtype=torch.bfloat16),
        1e-6,
        0.0,
        2.0,
        1e-6,
    )


class TestLocalPostFinish(unittest.TestCase):
    def test_local_shapes_and_limits(self):
        with (
            patch.object(op, "gfx938", return_value=True),
            patch.object(torch.cuda, "device"),
            patch.object(op, "_kernel"),
            patch.object(op, "launch") as launch,
        ):
            counts = torch.zeros(10, dtype=torch.int32)
            for cu in (64, 72):

                def run(*args, tp=1):
                    return op._local_post_finish(
                        *args, attn_tp_size=tp, counts=counts, cus=cu
                    )

                for rows in range(1, 65):
                    args = operands(rows, "cpu")
                    result = run(*args)
                    if rows > cu // 7:
                        self.assertIsNone(result)
                        launch.assert_not_called()
                        continue
                    self.assertEqual(result[0].shape, args[1].shape)
                    self.assertEqual(result[1].shape, args[0].shape)
                    self.assertEqual(result[2].shape, args[2].shape)
                    self.assertEqual(result[3].dtype, torch.int8)
                    self.assertEqual(result[4].shape, (rows, 1))
                    launch.assert_called_once()
                    groups = min(
                        g for g in range(1, 5) if rows * ((28 + g - 1) // g) <= cu
                    )
                    self.assertEqual(launch.call_args.args[-6:-4], (rows, groups))
                    launch.reset_mock()
                args = operands(4, "cpu")
                for size in (None, 0, True, 2, 4, 32):
                    self.assertIsNone(run(*args, tp=size))
                self.assertIsNone(run(*operands(0, "cpu")))
                self.assertIsNone(run(args[0][:2], *args[1:]))
                self.assertIsNone(run(*args[:-1], float("inf")))
                launch.assert_not_called()
            self.assertIsNone(op._groups(4, 63))

    def test_no_initialization_in_capture(self):
        with (
            patch.object(torch.cuda, "device"),
            patch.object(torch.cuda, "is_current_stream_capturing", return_value=True),
            patch.object(torch, "zeros") as allocate,
        ):
            self.assertIsNone(op.bind_local(torch.device("cuda", 0)))
            allocate.assert_not_called()

    @unittest.skipUnless(
        torch.version.hip and torch.cuda.is_available(), "HIP required"
    )
    def test_replay(self):
        dev = torch.device("cuda", torch.cuda.current_device())
        if not op.gfx938(torch.empty(1, device=dev)):
            self.skipTest("gfx938 required")
        fn = op.prepare()(dev)
        if fn is None:
            self.skipTest("requires at least 64 CUs")
        with torch.cuda.stream(torch.cuda.Stream()):
            for rows in range(1, fn.max_rows + 1):
                args = operands(rows, dev)
                fn(*args, attn_tp_size=1)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
                    updated, x, gate, q, scales = fn(*args, attn_tp_size=1)
                for value in (1, -1, -3):
                    args[0].fill_(value)
                    graph.replay()
                    sign = (value + 1) // 2
                    self.assertTrue(torch.all(updated == (1 + value)).item())
                    self.assertTrue(torch.all(x == sign).item())
                    self.assertTrue(torch.all(gate == 1).item())
                    self.assertTrue(torch.all(q == sign * 127).item())
                    reference = max(abs(sign), 1.0e-10) / 127.0
                    torch.testing.assert_close(
                        scales,
                        torch.full_like(scales, reference),
                        rtol=1.0e-6,
                        atol=0.0,
                    )


if __name__ == "__main__":
    unittest.main()
