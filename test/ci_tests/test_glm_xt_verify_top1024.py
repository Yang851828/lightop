# SPDX-License-Identifier: Apache-2.0
"""Verify long-row compaction and exact index order with a CPU sort oracle."""
import unittest

import torch

from lightop.verify.csa_top1024 import _score_span, csa_top1024


class TestVerifyLongCandidates(unittest.TestCase):
    def setUp(self):
        if not torch.version.hip or not torch.cuda.is_available():
            self.skipTest("requires HIP")
        device = torch.device("cuda", torch.cuda.current_device())
        if torch.cuda.get_device_properties(device).gcnArchName.split(":")[0] != "gfx938":
            self.skipTest("requires gfx938")
        self.device = device

    def test_wide_tile_replay(self):
        # Four row pairs: 3 waves of wide tiles vs 4 of regular tiles.
        d = self.device
        cu = torch.cuda.get_device_properties(d).multi_processor_count
        width = 1920 * cu
        if width <= 65535:
            self.skipTest("not enough CUs for long-row geometry")
        self.assertEqual(_score_span(8, width, cu), 2560)
        self.assertEqual(_score_span(4, 2 * width, cu), 2048)
        pages = width // 32
        q = torch.ones(8, 64, 128, device=d).to(torch.float8_e4m3fn)
        w = torch.full((8, 64), 1 / 8192, device=d)
        flat = torch.empty(pages, 4224, dtype=torch.uint8, device=d)
        flat[:, :4096].view(torch.float8_e4m3fn).fill_(1)
        cache = flat.view(pages, 32, 1, 132)
        table = torch.arange(pages, device=d, dtype=torch.int32)[None]
        counts = torch.full((8,), width, device=d, dtype=torch.int32)
        scales = flat[:, 4096:].view(torch.float32)
        scales.fill_(1)
        dest = csa_top1024(q, cache, w, counts, table, width)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            csa_top1024(q, cache, w, counts, table, width, out=dest)

        # Keep all padding competitive and vary both halves of a packed bin.
        lengths = [0, 1024, 2559, 2560, 2561, 65537, width - 1, width]
        scores = torch.arange(width, dtype=torch.float32)
        for reverse in (False, True):
            if reverse:
                scores = scores.flip(0)
                lengths.reverse()
            counts.copy_(torch.tensor(lengths, dtype=torch.int32))
            scales.copy_(scores.view(pages, 32))
            graph.replay()
            expected = torch.full((8, 1024), -1, dtype=torch.int32)
            for row, n in enumerate(lengths):
                size = min(n, 1024)
                start = 0 if reverse else n - size
                expected[row, :size] = torch.arange(start, start + size)
            self.assertTrue(torch.equal(dest.cpu(), expected))

    def test_adaptive_pair_replay(self):
        # Reuse the graph with both halves of a pair on opposite sides of
        # a tiling threshold. Padding stays competitive throughout replay.
        d = self.device
        cu = torch.cuda.get_device_properties(d).multi_processor_count
        for steps, width in ((6, 139264), (8, 135168), (8, 139264)):
            rows = steps * 2
            pages = width // 32
            span = _score_span(rows, width, cu)
            after = (5 * cu // steps + 1) * span
            through = (3 * cu // steps) * (2 * span - 256)
            wide = (7 * cu // steps + 1) * span
            lengths = [0, width, 1024, 1025, 131072, 131073]
            for edge in (after, through, wide, 4864 * (3 * cu // steps)):
                lengths.extend((edge - 1, edge, edge + 1))
            lengths = [min(width, max(0, x)) for x in lengths]
            q = torch.ones(rows, 64, 128, device=d).to(torch.float8_e4m3fn)
            w = torch.full((rows, 64), 1 / 8192, device=d)
            data = torch.empty(pages, 4224, dtype=torch.uint8, device=d)
            data[:, :4096].view(q.dtype).fill_(1)
            cache = data.view(pages, 32, 1, 132)
            table = torch.arange(pages, device=d, dtype=torch.int32).repeat(2, 1)
            counts = torch.full((rows,), width, device=d, dtype=torch.int32)
            scales = data[:, 4096:].view(torch.float32)
            scales.fill_(1)
            dest = csa_top1024(q, cache, w, counts, table, width)
            self.assertIsNotNone(dest)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                csa_top1024(q, cache, w, counts, table, width, out=dest)

            # Alternate a uniform long batch with a mixed batch. A switch
            # must not leave the previous tile size in an unused bin.
            for turn in range(8):
                if turn % 2:
                    live = [131072, 131073] * steps
                else:
                    offset = 5 * (turn // 2)
                    live = [lengths[(i + offset) % len(lengths)] for i in range(rows)]
                counts.copy_(torch.tensor(live, dtype=torch.int32))
                tied = turn in (3, 4)
                if tied:
                    # A single bin stresses the packed 16-bit partial sums.
                    scales.fill_(1)
                else:
                    scales.copy_(torch.arange(width, device=d).view(pages, 32))
                graph.replay()
                expected = torch.full((rows, 1024), -1, dtype=torch.int32)
                for row, n in enumerate(live):
                    k = min(n, 1024)
                    start = 0 if tied else n - k
                    expected[row, :k] = torch.arange(start, start + k)
                self.assertTrue(torch.equal(dest.cpu(), expected), (steps, width, turn))

    def test_packed_gate_range(self):
        # With strictly increasing scales, overflowing a rescaled gate
        # would tie all scores and select the wrong end of the row.
        d = self.device
        width = 131104
        pages = width // 32
        data = torch.empty(pages, 4224, dtype=torch.uint8, device=d)
        keys = data[:, :4096].view(torch.float8_e4m3fn)
        data[:, 4096:].view(torch.float32).copy_(
            torch.arange(1, width + 1, device=d).view(pages, 32)
        )
        cache = data.view(pages, 32, 1, 132)
        table = torch.arange(pages, device=d, dtype=torch.int32).repeat(2, 1)
        for steps in (6, 8):
            rows = 2 * steps
            counts = torch.full((rows,), width, device=d, dtype=torch.int32)
            w = torch.zeros(rows, 64, device=d)
            for value, gate in (
                (448, 1.0),
                (2**-9, 1.0),
                (1, (1.0 - 2**-24) * 2.0**103),
                (1, 2.0**103),
                (1, -(2.0**103)),
            ):
                keys.fill_(value)
                q = torch.full((rows, 64, 128), float(value), device=d).to(keys.dtype)
                w[:, 0] = gate
                out = csa_top1024(q, cache, w, counts, table, width)
                self.assertIsNotNone(out)
                start = width - 1024 if gate > 0 else 0
                expected = torch.arange(start, start + 1024, dtype=torch.int32)
                self.assertTrue(
                    torch.equal(out.cpu(), expected.expand(rows, -1)),
                    (steps, value, gate),
                )

    def test_nonfinite_dot(self):
        # A NaN in any feature makes the dot a NaN. Its ReLU contribution
        # must be +0, so a poisoned prefix cannot outrank the finite suffix.
        d = self.device
        width = 65568
        pages = width // 32
        q = torch.ones(2, 64, 128, device=d).to(torch.float8_e4m3fn)
        w = torch.full((2, 64), 1 / 8192, device=d)
        cache = torch.empty(pages, 4224, device=d, dtype=torch.uint8)
        cache[:, :4096].view(torch.float8_e4m3fn).fill_(1)
        cache[:, 4096:].view(torch.float32).fill_(1)
        keys = cache[:, :4096].view(pages, 32, 128)
        keys[:-32, ::2, 0] = 0x7F
        keys[:-32, 1::2, 0] = 0xFF
        counts = torch.full((2,), width, device=d, dtype=torch.int32)
        table = torch.arange(pages, device=d, dtype=torch.int32)[None]
        expected = torch.arange(width - 1024, width, dtype=torch.int32)
        out = csa_top1024(q, cache.view(pages, 32, 1, 132), w, counts, table, width)
        self.assertIsNotNone(out)
        self.assertTrue(torch.equal(out.cpu(), expected.expand(2, -1)))

    def test_page_pipeline(self):
        # Every page has a different scale pattern. The two queries use
        # opposite signs, so a stale page, scale or row bound changes the IDs.
        d = self.device
        q = torch.zeros(2, 64, 128, device=d)
        q[0, 0, 0], q[1, 0, 0] = 1, -1
        q = q.to(torch.float8_e4m3fn)
        w = torch.zeros(2, 64, device=d)
        w[:, 0] = 1
        rng = torch.Generator().manual_seed(29)
        for width in (4124, 67588):
            pages = (width + 31) // 32
            x = torch.arange(pages * 32)
            keys = torch.zeros(pages * 32, 128)
            keys[:, 0] = torch.where(x % 2 == 0, 1.0, -1.0)
            keys[::13, 0] = -0.0
            scales = (x + 1).float().view(pages, 32)
            cache = torch.empty(pages, 4240, dtype=torch.uint8, device=d)
            cache[:, :4096].copy_(
                keys.to(torch.float8_e4m3fn).view(torch.uint8).view(pages, -1)
            )
            cache[:, 4096:4224].view(torch.float32).copy_(scales)
            cache = cache[:, :4224].view(pages, 32, 1, 132)
            table = torch.empty(1, pages, dtype=torch.int32, device=d)
            counts = torch.empty(2, dtype=torch.int32, device=d)
            for lengths in ((width - 3, 2049), (1057, width - 1), (2048, 2047)):
                ids = torch.randperm(pages, generator=rng)
                # Missing pages between valid ones must not stop prefetch.
                ids[5], ids[6], ids[31], ids[32] = -1, pages, -1, pages
                table[0].copy_(ids)
                counts.copy_(torch.tensor(lengths, dtype=torch.int32))
                out = csa_top1024(q, cache, w, counts, table, width)
                self.assertIsNotNone(out)
                logical = ids.clamp(0, pages - 1)
                dots = keys[:, 0].view(pages, 32)[logical]
                for row, n in enumerate(lengths):
                    scores = (dots if row == 0 else -dots).relu() * scales[logical]
                    scores[(ids < 0) | (ids >= pages)] = 0
                    order = scores.flatten()[:n].argsort(descending=True, stable=True)
                    expected = order[:1024].sort().values
                    self.assertTrue(torch.equal(out[row].cpu(), expected), lengths)

    def test_long_candidates(self):
        device = self.device
        # A single nonzero head makes the FP32 score exactly +/- the scale.
        # Include a partial vector, partial final tile and multiple bitmap windows.
        width = 163876
        pages = (width + 31) // 32
        q = torch.ones(2, 64, 128, device=device).to(torch.float8_e4m3fn)
        w = torch.zeros(2, 64, device=device)
        w[0, 0], w[1, 0] = 1 / 128, -1 / 128
        lens = (131107, 131105)
        counts = torch.tensor(lens, device=device, dtype=torch.int32)
        table = torch.arange(pages, dtype=torch.int32, device=device)[None]
        flat = torch.empty(pages, 4224, device=device, dtype=torch.uint8)
        flat[:, :4096].view(torch.float8_e4m3fn).fill_(1)
        cache = flat.view(pages, 32, 1, 132)
        rng = torch.Generator().manual_seed(17)
        order = torch.randperm(min(lens), generator=rng)
        dest = torch.empty((2, 1024), device=device, dtype=torch.int32)

        def check(scores):
            flat[:, 4096:].view(torch.float32).copy_(scores.view(pages, 32))
            ids = csa_top1024(q, cache, w, counts, table, width)
            self.assertIsNotNone(ids)
            dest.fill_(-1)
            direct = csa_top1024(q, cache, w, counts, table, width, out=dest)
            self.assertIs(direct, dest)
            self.assertTrue(torch.equal(direct, ids))
            for row, n in enumerate(lens):
                ref = torch.argsort(scores[:n], descending=row == 0, stable=True)
                self.assertTrue(torch.equal(ids[row].cpu(), ref[:1024].sort().values))

        scores = torch.empty(pages * 32)
        # Two rows keep the 2048-column tile. Exercise mixed and all-zero
        # first tiles at limit=64, then the capacity and tile-count fallbacks.
        cu = torch.cuda.get_device_properties(device).multi_processor_count
        self.assertEqual(_score_span(2, width, cu), 2048)
        original_lens = lens
        for lens, start, step in (
            ((131072, 131071), 0, 1),
            ((131072, 131071), 2048, 1),
            ((131072, 131071), 0, 4096),
            ((131073, 131072), 0, 1),
        ):
            counts.copy_(torch.tensor(lens, dtype=torch.int32))
            scores.zero_()
            scores[1::2] = -0.0
            scores[lens[0] - 97 : lens[0]] = 1
            scores[lens[0] - 51 : lens[0] : 2] = -1
            scores[start : start + 30 * step : step] = 2
            scores[lens[0] :] = 4
            check(scores)

        # All higher scores must count against the capacity too. Exercise
        # exact fit, one over and a full winning bucket with no radix pass.
        lens = original_lens
        counts.copy_(torch.tensor(lens, dtype=torch.int32))
        for size in (1024, 5119, 5120, 5121, 18000):
            scores.fill_(1)
            scores[order[:size]] = 2
            scores[order[:37]] = 3
            scores[order[-size:]] = 0.5
            scores[order[-37:]] = 0.25
            scores[max(lens):] = 16
            check(scores)
        # Sample the large equal group in the first wave. A winner
        # one ULP higher must displace a tie. Then force a pivot miss
        # with more than K higher keys in the very same coarse bucket.
        for sign in (1, -1):
            scores.fill_(sign)
            scores[order[:8192]] = 2 * sign
            scores[:64] = 2 * sign
            check(scores)
            better = torch.nextafter(torch.tensor(2.0 * sign), torch.tensor(3.0 * sign))
            scores[lens[1] - 1] = better
            check(scores)
            scores[65536:66560] = better
            check(scores)

        # A clipped bucket must narrow before compaction. Both signs, both
        # tails and signed zeros use the same stable tie policy.
        for factor in (2.0**-24, 2.0**-12, 1.0, 2.0**12, 2.0**24):
            scores.uniform_(0.5, 2.0, generator=rng).mul_(factor)
            check(scores)
        # Straddle both new clipping boundaries by one FP32 ULP. Positive
        # and negative rows must take exactly the same low-index ties.
        for bits in (897 << 20, 1150 << 20):
            boundary = torch.tensor(bits, dtype=torch.int32).view(torch.float32)
            scores.fill_(boundary)
            scores[order[:1023]] = torch.nextafter(boundary, torch.tensor(torch.inf))
            scores[order[-1023:]] = torch.nextafter(boundary, torch.tensor(0.0))
            check(scores)
        scores.zero_()
        scores[1::2] = -0.0
        scores[65536:66036] = 1
        check(scores)

        # Keep the allocation fixed while the two live prefixes straddle a
        # wave, a group of four reads, and the next 65536-column window.
        # Poison the suffix so masking errors would displace a real winner.
        # 32768 scores per register mask scan, 163840 per single bitmap.
        for boundary in (16384, 32768, 65536, 65600, 69632, 131072, 163840):
            lens = (boundary - 1, boundary + 1)
            counts.copy_(torch.tensor(lens, dtype=torch.int32))
            scores.fill_(1)
            scores[boundary - 1023 : boundary + 1] = 2
            scores[boundary + 1 :] = 4
            check(scores)
            scores[: boundary + 1].uniform_(0.5, 2.0, generator=rng)
            check(scores)

        # Force all 32 bits of a lane mask, including its high bit. Include
        # the last word on each side of the single-bitmap limit, then split
        # an equal-score group across that boundary. Reverse the scores to
        # exercise both directions of the raw-bit comparison.
        lens = (163840, 163841)
        counts.copy_(torch.tensor(lens, dtype=torch.int32))
        stripe = torch.arange(8)[:, None] * 4096 + torch.arange(128)
        for sign in (1, -1):
            scores.fill_(sign)
            scores[stripe] = 2 * sign
            scores[163839:163841] = 3 * sign
            check(scores)
            scores[stripe[-1, -2:]] = sign
            check(scores)

        # A small signed-zero bucket fits in LDS. Both signs must be kept
        # ahead of the negative background, with ties in ascending order.
        scores.fill_(-1)
        scores[stripe] = -0.0
        scores[stripe[:, ::2]] = 0.0
        scores[163839:163841] = 1
        check(scores)
