# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Native NoPE C8 writes must preserve scale bytes and page gaps on replay."""

from types import SimpleNamespace

import pytest
import torch
import torch_npu  # noqa: F401

from vllm_ascend.attention import sfa_v1


@pytest.mark.parametrize("capture", [False, True])
@pytest.mark.parametrize("slot_dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("layers", [1, 2])
def test_nope_int8_scatter(monkeypatch, capture, slot_dtype, layers):
    rows, pages, block, width = 5, 4, 128, 528
    impl = SimpleNamespace(
        enable_sparse_sfa_c8=True,
        use_pcp=False,
        is_pcp_decode_sharded=False,
        qk_rope_head_dim=0,
        sfa_qsfa_packed_kv_head_dim=width,
    )
    metadata = SimpleNamespace(pcp_partitioned=False)
    raw = torch.full((pages, layers, block, 1, width), -7, dtype=torch.int8, device="npu")
    cache = raw[:, -1]
    latent = raw.new_zeros((rows, 1, 1, 512))
    scales = raw.new_zeros((rows, 1, 1, 16))
    rope = raw.new_empty((rows, 1, 1, 0))
    # The extra slot belongs to unused graph capacity.
    slots = torch.full((rows + 1,), -1, dtype=slot_dtype, device="npu")

    def unexpected_fallback(*args):
        pytest.fail("Eligible NoPE rows should bypass the packed cache writer")

    monkeypatch.setattr(sfa_v1, "_write_paged_cache", unexpected_fallback)

    def forward():
        sfa_v1.AscendSFAImpl._store_packed_kv_cache(impl, rope, latent, scales, (cache,), slots, metadata)

    graph = None
    try:
        forward()
        torch.npu.synchronize()
        if capture:
            graph = torch.npu.NPUGraph()
            with torch.npu.graph(graph):
                forward()
        for step, mapping in enumerate(([257, -1, 0, 128, 511, 3], [511, 127, 256, -1, 1, 4])):
            values = (torch.arange(rows * 512) + step).to(torch.int8).reshape(rows, 512)
            scale_bytes = (torch.arange(rows * 4, dtype=torch.float32) + 0.5 + step).reshape(rows, 4).view(torch.int8)
            packed = torch.cat([values, scale_bytes], dim=-1)
            raw.fill_(-7)
            latent.copy_(values.view_as(latent))
            scales.copy_(scale_bytes.view_as(scales))
            slots.copy_(torch.tensor(mapping, dtype=slot_dtype))
            if graph is None:
                forward()
            else:
                graph.replay()
            torch.npu.synchronize()
            expected = torch.full(raw.shape, -7, dtype=torch.int8)
            for row, slot in enumerate(mapping[:rows]):
                if slot >= 0:
                    expected[slot // block, -1, slot % block, 0] = packed[row]
            torch.testing.assert_close(raw.cpu(), expected, rtol=0, atol=0)
    finally:
        torch.npu.synchronize()
        if graph is not None:
            graph.reset()
