# SPDX-License-Identifier: Apache-2.0
"""Single-device references for fused draft operators. No peer setup required."""

import pytest
import torch


def _supported():
    return (
        torch.version.hip is not None
        and torch.cuda.is_available()
        and torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] == "gfx938"
    )


pytestmark = pytest.mark.skipif(not _supported(), reason="requires gfx938")


def _sample(*shape):
    return torch.randn(*shape, device="cuda", dtype=torch.bfloat16)


def _i32(values):
    return torch.tensor(values, device="cuda", dtype=torch.int32)


@pytest.fixture(scope="module")
def local():
    from lightop.verify import draft_extend

    return draft_extend.prepare(local_test=True)


def _run(fn, *args):
    raw = [t.data_ptr() if isinstance(t, torch.Tensor) else t for t in args]
    assert fn(*raw, torch.cuda.current_stream().cuda_stream) == 0


@pytest.mark.parametrize("width,groups", [(4608, 12), (6144, 8)])
def test_post_add_rms(width, groups):
    import lightop
    from lightop.verify.draft_norm import try_post_add_rms

    x = _sample(6, width)
    snapshot = x.clone()
    taps = _sample(2, 3, 4, groups)[:, :, 2:]
    base = _sample(2, width)
    residual = _sample(*x.shape)
    weight = _sample(width)
    expected_skip = residual.clone()
    # Each batch starts with an implicit zero predecessor.
    rows = x.float().view(2, 3, width)
    previous = torch.zeros_like(rows)
    previous[:, 1:] = rows[:, :-1]
    w = taps.float().repeat_interleave(width // groups, -1) + base.float()
    expected = (
        torch.addcmul(rows * w[:, :, 0], previous, w[:, :, 1]).bfloat16().view_as(x)
    )
    lightop.op.fused_add_rms_norm_opt(expected, expected_skip, weight, 1e-5)
    y, updated = try_post_add_rms(x, taps, base, residual, weight, 1e-5)
    assert updated is residual
    assert torch.equal(x, snapshot)
    assert torch.equal(updated, expected_skip)
    assert torch.equal(y, expected)
    assert try_post_add_rms(x, taps, base, x, weight, 1e-5) is None


def test_gather_and_stage():
    from lightop.verify.draft_replay import draft_previous, next_seed, write_tokens

    x = _sample(9, 1032)
    stage = torch.empty_like(x)
    indices = _i32([2, -1, 0])
    lengths = _i32([1, 4, 0])
    selected = draft_previous(x, indices, lengths, stage=stage)
    assert torch.equal(stage, x)
    assert torch.equal(selected, x[indices].masked_fill(lengths[:, None] == 0, 0))
    assert draft_previous(x, indices, lengths, stage=x) is None
    routes = torch.arange(90, device="cuda", dtype=torch.int32).reshape(9, 10)
    scores = routes[:3, :5]
    dst = torch.empty(3, 5, device="cuda", dtype=torch.int32)
    write_tokens(scores, lengths, dst)
    assert torch.equal(dst, scores.masked_fill(lengths[:, None] == 0, 0))
    first = _i32([7, 3, 2]).view(-1, 1)
    route, ids, prob = next_seed(routes, indices, first)
    assert torch.equal(route, routes[indices])
    assert torch.equal(ids, first) and ids.data_ptr() != first.data_ptr()
    assert torch.all(prob == 1)


@pytest.mark.parametrize("alias", ["tokens", "padded_tokens", "lengths"])
def test_write_tokens_overlapping_output(alias, monkeypatch):
    from lightop.verify import draft_replay

    rows, width = 1024, 7
    size = rows * width
    stride = 2 * width if alias == "padded_tokens" else width
    buf = torch.arange(3 * size, device="cuda", dtype=torch.long)
    tokens = buf.as_strided((rows, width), (stride, 1))
    if alias == "lengths":
        out = buf[size : 2 * size].view_as(tokens)
        lengths = out.view(torch.int32).flatten()[:rows]
    else:
        # Start inside the last rows, beyond tokens.nbytes for padded rows.
        offset = (rows - 128) * stride
        out = buf[offset : offset + size].view_as(tokens)
        lengths = torch.ones(rows, device="cuda", dtype=torch.int32)
    lengths[::3] = 0
    expected = tokens.masked_fill(lengths[:, None] == 0, 0)
    # A racing kernel can return the right result by chance.
    monkeypatch.setattr(draft_replay, "masked_tokens", None)
    draft_replay.write_tokens(tokens, lengths, out)
    assert torch.equal(out, expected)


def test_copy_fields():
    from lightop.verify.draft_replay import extend_inputs

    src = (_i32(range(7)), _i32([-1, 1, 0]))
    dst = tuple(torch.empty_like(s) for s in src)
    mapping = _i32([5, 6, 7, 8])
    slots = torch.empty_like(src[1])
    counter = _i32([0])
    totals = (_i32([0, 0]), _i32([0, 0]))
    extend_inputs[(3,)](
        src,
        dst,
        3,
        7,
        5,
        counter,
        totals,
        mapping,
        slots,
        4,
        2,
        64,
        TOKEN_FIELDS=1,
        MAP_FIELD=1,
        num_warps=1,
    )
    assert all(torch.equal(x, y) for x, y in zip(src, dst))
    assert torch.equal(slots, mapping[src[1]])
    assert counter.item() == 5
    assert torch.all(totals[0] == 7) and torch.all(totals[1] == 3)


def test_split_attention():
    from lightop.verify.draft_attention import merge_splits

    q = _sample(2, 3, 512)
    keys = _sample(2, 512)
    ids = torch.full((2, 1040), -1, device="cuda", dtype=torch.int32)
    ids[1, 1024:1026] = _i32([0, 1])
    counts = _i32([0, 1026])
    values = _sample(2, 8, 3, 512)
    lse = _sample(2, 8, 3).float()
    lse[0] = float("inf")
    values[0] = float("nan")
    sink = _sample(3).float()
    out = torch.empty_like(q)
    scale = 512**-0.5
    merge_splits[(6,)](
        q, keys, ids, counts, values, lse, sink, out, scale, 3, num_warps=1
    )
    logits = torch.cat(
        (
            lse[1].T,
            (q[1].float() * keys[0].float()).sum(-1, keepdim=True) * scale,
            (q[1].float() * keys[1].float()).sum(-1, keepdim=True) * scale,
            sink[:, None],
        ),
        1,
    )
    v = torch.cat((values[1].transpose(0, 1), keys.expand(3, -1, -1)), dim=1)
    expected = (v.float() * logits.softmax(1)[:, :-1, None]).sum(1)
    assert torch.all(out[0] == 0)
    torch.testing.assert_close(out[1].float(), expected, rtol=0.005, atol=2e-5)


@pytest.mark.parametrize("ranks", [2, 4])
def test_rank_selection(ranks):
    from lightop.verify.draft_select import gather_select, prepare, select_final

    fn, _ = prepare(local_test=True)
    pairs = torch.zeros((ranks, 3, 2), device="cuda", dtype=torch.int32)
    pairs[0, :, 1] = 9
    pairs[1, :, 1] = 3
    pairs[1, 1, 0].view(torch.float32).fill_(1.0)
    emb, projected = _sample(12, 96), _sample(3, 2, 96)
    code = torch.empty_like(projected[:, 0]).contiguous()
    ids = torch.full((3, 3), 2, device="cuda", dtype=torch.int64)
    lengths = _i32([1, 2, 0])
    gather_select(fn, None, pairs, ranks, emb, projected, code, ids, 1)
    assert torch.equal(code, emb[_i32([9, 3, 9])] * projected[:, 1])
    expected = ids.clone()
    expected[:, -1] = _i32([9, 3, 9])
    expected[-1].zero_()
    triton_ids = ids.clone()
    gather_select(fn, None, pairs, ranks, emb, projected, code, ids, 2, lengths=lengths)
    select_final[(3,)](
        pairs.view(torch.float32),
        None,
        None,
        lengths,
        triton_ids,
        3,
        0,
        2,
        ranks,
        0,
        1,
        4,
        num_warps=1,
    )
    assert torch.equal(ids, expected)
    assert torch.equal(triton_ids, expected)


def test_vote_and_add(local):
    pairs = torch.zeros((4, 2, 13, 2), device="cuda", dtype=torch.int32)
    pairs[..., 1] = 8
    pairs[3, 1, :, 1] = 1
    pairs[0, 0, 0, 0].view(torch.float32).fill_(1.0)
    ids = torch.empty(13, dtype=torch.int64, device="cuda")
    pool = torch.empty_like(pairs)
    _run(local.test_vote, pairs, pool, ids, 13, 1)
    assert torch.equal(pool, pairs)
    assert ids[0] == 8 and torch.all(ids[1:] == 1)
    x, skip = _sample(4, 3072), _sample(4, 3072)
    stage, out = torch.empty_like(x), torch.empty_like(x)
    _run(local.test_gather, x, skip, stage, out, x.size(1) // 8)
    assert torch.equal(out, x + skip)


def test_page_map(local):
    pages = _i32(range(40)).view(1, 40)
    pages[0, 1] = -1
    owners = _i32([0, 0, 0, 0]).long()
    positions = _i32([0, 3, 2100, -1]).long()
    ids = _i32(range(1024)).repeat(4, 1)
    ids[2, :4] = _i32([96, 32, 1050, -1])
    keys = torch.empty(4, 1030, device="cuda", dtype=torch.int32)
    sizes = torch.empty_like(owners, dtype=torch.int32)
    _run(
        local.test_map,
        pages,
        owners,
        positions,
        _i32([1] * 4),
        _i32([0]),
        keys,
        sizes,
        ids,
        4,
        1,
        40,
        4096,
        1280,
        keys.size(1),
    )
    assert torch.equal(sizes, _i32([1, 4, 1027, 0]))
    assert keys[0, 0] == 1280 and torch.all(keys[0, 1:] == -1)
    assert torch.equal(keys[1, :4], _i32([1283, 1284, 0, 1]))
    assert torch.equal(keys[2, :7], _i32([1286, 1287, 1288, 96, -1, -1, -1]))
    assert torch.all(keys[2, 1027:] == -1)
    assert torch.all(keys[3] == -1)


def test_fp8_cache_and_append():
    from lightop.verify.draft_cache import pack_fp8
    from lightop.verify.draft_norm import try_norm_append

    # Select from nonconsecutive pages. Drop invalid IDs without changing
    # the order of the live entries. The next request has no history.
    cache = _sample(64, 512).to(torch.float8_e4m3fn).view(torch.uint8)
    ring = _sample(3, 3, 512)
    table = _i32([64] * 32 + [0] * 32).repeat(2, 1)
    picks = _i32([0, 2, -1, 16, 31, 32] + [-1] * 10).repeat(2, 1)
    weight = _sample(512)
    bank, raw, offset, ids, sizes = pack_fp8(
        cache,
        ring,
        table,
        weight,
        _i32([63, 0]),
        picks,
        _i32([1, 0]),
        _i32([0, 1]),
        eps=1e-5,
        page_size=32,
        steps=2,
    )
    assert torch.equal(offset, _i32([3, 0]))
    assert torch.equal(sizes, _i32([8, 8, 2, 2]))
    assert torch.equal(bank[0, :3].view(torch.uint8), cache[_i32([32, 34, 0])])
    assert torch.equal(ids[0, :8], _i32([0, 1, 2, 36, 37, 38, 3, 4]))
    assert torch.equal(ids[1, 3:6], _i32([39, 40, 41]))
    assert torch.equal(ids[2, :2], _i32([18, 19]))
    assert torch.all(ids[2, 2:] == -1)
    assert torch.equal(raw[0], raw[1])
    assert torch.all(raw[2:] == 0)
    q, kv = _sample(2, 2, 3, 512), _sample(2, 2, 512)
    scale = torch.ones((), device="cuda")
    reference = torch.empty(bank.shape, dtype=torch.bfloat16, device="cuda")

    def append(dst):
        return try_norm_append(q, kv, dst, offset, scale, False, weight, 1e-5, 1e-5)

    y, _ = append(bank)
    expected, _ = append(reference)
    assert torch.equal(y, expected)
    for b, start in enumerate([3, 0]):
        tail = slice(start, start + 2)
        assert torch.equal(bank[b, tail].bfloat16(), reference[b, tail])


def test_local_final_with_partial_tile():
    from lightop.verify.draft_select import select_final

    scores = _i32([[4, 4, 1], [1, 2, 5], [3, 4, 1]]).float()
    indices = _i32([[7, 2, 1], [6, 1, 9], [3, 4, 5]])
    out = torch.full((3, 3), 8, device="cuda", dtype=torch.int64)
    select_final[(3,)](
        None, scores, indices, _i32([1, 0, 2]), out, 3, 10, 2, 1, 3, 4, 4, num_warps=1
    )
    assert torch.equal(out, _i32([[8, 8, 17], [0, 0, 0], [8, 8, 14]]).long())


def test_scatter_and_last(local):
    import lightop
    from lightop.verify.draft_extend import last_norm

    width = 6144
    shards = _sample(4, 8, width)
    x = _sample(8, width)
    gamma = _sample(width)
    y, residual = torch.empty_like(x), torch.empty_like(x)
    _run(local.test_scatter, shards, x, gamma, y, residual, 2, width, 1e-5)
    total = torch.empty_like(x)
    for rank in range(4):
        rows = slice(rank * 2, rank * 2 + 2)
        acc = shards[rank, rows].float()
        for other in range(1, 4):
            acc += shards[(rank + other) % 4, rows].float()
        total[rows] = acc
    ref = x.clone()
    lightop.op.fused_add_rms_norm_opt(total, ref, gamma, 1e-5)
    assert torch.equal(total, y) and torch.equal(ref, residual)
    idx = _i32([1, 3, -1]).long()
    clamped = (torch.tanh(x.float() / 16) * 16).bfloat16()
    ref = lightop.rms_norm(clamped, gamma, 1e-5, out=torch.empty_like(x))
    got = last_norm(local, x, idx, gamma, 1e-5, softcap=16.0)
    torch.testing.assert_close(got, ref[idx], rtol=0.01, atol=1e-5)
