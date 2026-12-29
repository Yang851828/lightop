# SPDX-License-Identifier: Apache-2.0
"""FP8 scorer port: direct FP32 dot/ReLU/weighted-head oracle, no service imports."""

from unittest.mock import patch

import pytest
import torch


@pytest.fixture(scope="module")
def api():
    if not torch.version.hip or not torch.cuda.is_available():
        pytest.skip("requires HCU")
    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    if not props.gcnArchName.startswith("gfx938"):
        pytest.skip("requires gfx938")
    from lightop.attention import glm_xt_mqa_prefill_logits

    return glm_xt_mqa_prefill_logits


def inputs(b=1, m=64, n=256, device="cuda"):
    gen = torch.Generator(device=device).manual_seed(135)
    q = torch.randn(b, m, 64, 128, device=device, generator=gen).to(torch.float8_e4m3fn)
    k = torch.randn(b, n, 128, device=device, generator=gen).to(torch.float8_e4m3fn)
    w = torch.randn(b, m, 64, device=device, generator=gen) * 0.02
    scale = torch.rand(b, n, device=device, generator=gen) * 0.1
    return q, k, w, scale


def reference(q, k, w, scale):
    dot = torch.einsum("bmhd,bnd->bmhn", q.float(), k.float())
    return (dot.clamp_min(0) * w[:, :, :, None]).sum(2) * scale[:, None]


@pytest.mark.parametrize("b,m,n", [(1, 64, 256), (2, 128, 512), (4, 64, 256)])
@pytest.mark.parametrize("extreme", [False, True])
def test_native_and_fallback(api, b, m, n, extreme):
    from lightop import op

    args = list(inputs(b, m, n))
    if extreme:
        args[2][:, ::2] *= 1e31
        args[2][:, 1::2] *= 1e-30
    expected = reference(*args)
    with patch.object(
        op, "glm_xt_mqa_prefill_logits", wraps=op.glm_xt_mqa_prefill_logits
    ) as called:
        base = api(*args, prefix=2 * n, tail=m)
        assert called.call_count == 0
        actual = api(*args, prefix=2 * n, tail=m, native=True)
        assert called.call_count == 1
    torch.testing.assert_close(base, expected, rtol=2e-5, atol=1e-5)
    torch.testing.assert_close(actual, expected, rtol=3e-4, atol=2e-5)


def test_128k_compact_tail(api):
    args = inputs(1, 6592, 65536)
    out = api(*args, prefix=124518, tail=6554, native=True)
    assert out.shape == (1, 6554, 65536) and out.stride(-2) == 66048
    # Cover the first strip, a middle strip and the special 26-row final tile.
    for row in [0, 1023, 6528, 6553]:
        limit = min((124518 + row + 1) // 2, 65536)
        ids = torch.tensor([0, 1, 31, 255, 4095, limit - 2, limit - 1], device="cuda")
        expected = reference(
            args[0][:, row : row + 1],
            args[1][:, ids],
            args[2][:, row : row + 1],
            args[3][:, ids],
        )
        torch.testing.assert_close(
            out[:, row : row + 1, ids], expected, rtol=3e-4, atol=2e-5
        )


def test_graph_and_errors(api, monkeypatch):
    from lightop import op

    args = inputs()
    for _ in range(3):
        api(*args, prefix=512, native=True)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = api(*args, prefix=512, native=True)
    args[2].normal_()
    graph.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(out, reference(*args), rtol=3e-4, atol=2e-4)
    native = op.glm_xt_mqa_prefill_logits
    monkeypatch.delattr(op, "glm_xt_mqa_prefill_logits")
    with pytest.raises(RuntimeError, match="rebuild"):
        api(*args, native=True)

    def broken(*args):
        raise RuntimeError("launch sentinel")

    monkeypatch.setattr(op, "glm_xt_mqa_prefill_logits", broken, raising=False)
    with pytest.raises(RuntimeError, match="launch sentinel"):
        api(*args, native=True)
    monkeypatch.setattr(op, "glm_xt_mqa_prefill_logits", native)


def test_cpu_fallback():
    from lightop.attention import glm_xt_mqa_prefill_logits

    q = torch.randn(1, 3, 2, 128, requires_grad=True)
    k = torch.randn(1, 17, 128)
    w = torch.randn(1, 3, 2)
    scale = torch.rand(1, 17)
    out = glm_xt_mqa_prefill_logits(q, k, w, scale, native=True)
    torch.testing.assert_close(out, reference(q, k, w, scale))
    out.sum().backward()
    assert q.grad is not None
    with pytest.raises(ValueError):
        glm_xt_mqa_prefill_logits(q, k, w.half(), scale)


def test_other_device_stream(api):
    if torch.cuda.device_count() < 2:
        pytest.skip("requires two visible devices")
    current = torch.cuda.current_device()
    other = (current + 1) % torch.cuda.device_count()
    args = inputs(device=f"cuda:{other}")
    stream = torch.cuda.Stream(device=other)
    stream.wait_stream(torch.cuda.current_stream(other))
    with torch.cuda.stream(stream):
        out = api(*args, prefix=512, native=True)
    stream.synchronize()
    assert torch.cuda.current_device() == current
    torch.testing.assert_close(out, reference(*args), rtol=3e-4, atol=2e-5)


@pytest.mark.parametrize("n", [130816, 131072])
def test_256k_prefill_weight_layout(api, n):
    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    if props.multi_processor_count != 64:
        pytest.skip("requires the 64 CU prefill specialization")
    m = 192
    q, k, w, scale = inputs(b=2, m=m, n=n)
    # Only the second 64-row tile in batch zero needs unscaled weights.
    w[0, 64, 63] = 1e31
    w[1, 31, 0] = -1e-30
    args = q, k, w, scale
    # For prefix 2*n-1, even row zero sees all n keys. This runs the
    # original causal layout with exactly the same defined output.
    ref = api(*args, prefix=2 * n - 1, tail=m - 3, native=True)
    actual = api(*args, prefix=2 * n, tail=m - 3, native=True)
    assert actual.shape == (2, m - 3, n)
    assert actual.stride() == (m * (n + 512), n + 512, 1)
    assert torch.equal(actual, ref)

    rows = [0, 15, 16, 31, 32, 47, 48, 63, 64, 95, 127, 128, m - 4]
    cols = [0, 3, 16, 255, 256, n - 2, n - 1]
    expected = reference(
        q.float()[:, rows], k.float()[:, cols], w[:, rows], scale[:, cols]
    )
    torch.testing.assert_close(actual[:, rows][:, :, cols], expected, rtol=3e-4, atol=2e-5)


def test_256k_prefill_graph(api):
    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    if props.multi_processor_count != 64:
        pytest.skip("requires the 64 CU prefill specialization")
    m, n = 128, 131072
    args = inputs(m=m, n=n)
    for _ in range(3):
        api(*args, prefix=2 * n, native=True)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        actual = api(*args, prefix=2 * n, native=True)
    args[2].normal_()
    graph.replay()
    expected = api(*args, prefix=2 * n - 1, native=True)
    assert torch.equal(actual, expected)


@pytest.mark.parametrize(
    "m,n,prefix,tail,cp_stride",
    [
        # Compact causal scheduler (total_active < q_tiles * k_tiles)
        (256, 1024, 0, 256, 1),
        (256, 1024, 0, 256, 8),
        (256, 1024, 512, 245, 8),
        (128, 1024, 1024, 128, 8),
        # Full-grid fallback (total_active == q_tiles * k_tiles) across CP2/4/8/16 & odd prefix
        (64, 1024, 1280, 64, 1),
        (64, 1024, 1280, 64, 8),
        (128, 1024, 1280, 128, 8),
        (64, 512, 0, 64, 16),
        (64, 512, 128, 53, 8),
        (64, 512, 384, 64, 4),
        (64, 512, 400, 64, 2),
        (64, 512, 401, 61, 2),
        (64, 16384, 32000, 64, 8),
        (64, 16384, 32007, 64, 8),
    ],
)
def test_cp_stride_causal_full_matrix(api, m, n, prefix, tail, cp_stride):
    # Pre-poison allocator buffer to catch any omitted tile write inside valid causal range.
    poison = torch.full((1, m, n + 512), -12345.0, device="cuda")
    del poison
    args = inputs(1, m, n)
    out = api(*args, prefix=prefix, tail=tail, native=True, cp_stride=cp_stride)
    ref = reference(*args)[:, :tail]
    widths = ((prefix + torch.arange(tail, device="cuda") * cp_stride + 1) // 2).clamp(max=n)
    valid = torch.arange(n, device="cuda")[None, :] < widths[:, None]
    assert valid.any()
    torch.testing.assert_close(
        out[0][valid],
        ref[0][valid],
        rtol=3e-4,
        atol=2e-5,
    )
