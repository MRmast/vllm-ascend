# SPDX-License-Identifier: Apache-2.0
"""Direct NoPE INT8 latent-KV and scale writes for sparse MLA caches."""

import torch
from vllm.triton_utils import tl, triton


@triton.jit(do_not_specialize=["num_tokens"])
def _scatter_nope_int8_kv_kernel(
    cache_ptr,
    slots_ptr,
    key_ptr,
    scale_ptr,
    num_tokens,
    KEY_STRIDE: tl.constexpr,
    SCALE_STRIDE: tl.constexpr,
    CACHE_STRIDE: tl.constexpr,
    KEY_DIM: tl.constexpr,
    SCALE_BYTES: tl.constexpr,
    BLOCK_KEY: tl.constexpr,
    BLOCK_SCALE: tl.constexpr,
):
    key_cols = tl.arange(0, BLOCK_KEY)
    scale_cols = tl.arange(0, BLOCK_SCALE)
    for row in range(tl.program_id(0), num_tokens, tl.num_programs(0)):
        slot = tl.load(slots_ptr + row).to(tl.int64)
        valid = slot >= 0
        safe_slot = tl.where(valid, slot, 0)
        key_mask = valid & (key_cols < KEY_DIM)
        key = tl.load(key_ptr + row * KEY_STRIDE + key_cols, mask=key_mask, other=0)
        tl.store(cache_ptr + safe_slot * CACHE_STRIDE + key_cols, key, mask=key_mask)
        scale_mask = valid & (scale_cols < SCALE_BYTES)
        scale = tl.load(scale_ptr + row * SCALE_STRIDE + scale_cols, mask=scale_mask, other=0)
        tl.store(cache_ptr + safe_slot * CACHE_STRIDE + KEY_DIM + scale_cols, scale, mask=scale_mask)


def scatter_nope_int8_kv(
    cache: torch.Tensor,
    slots: torch.Tensor,
    key: torch.Tensor,
    scale: torch.Tensor,
) -> None:
    """Write NoPE INT8 key payload and scale bytes directly to cache slots."""
    if key.numel() == 0:
        return
    assert cache.ndim == 2 and key.ndim == 2 and scale.ndim == 2
    assert cache.shape[1] == key.shape[1] + scale.shape[1]
    assert slots.numel() >= key.shape[0]
    if key.device.type != "npu":
        valid = slots[: key.shape[0]].to(torch.int64) >= 0
        if bool(valid.any()):
            cache[slots[: key.shape[0]].to(torch.int64)[valid]] = torch.cat((key[valid], scale[valid]), dim=-1)
        return
    _scatter_nope_int8_kv_kernel[(min(key.shape[0], 256),)](
        cache,
        slots,
        key,
        scale,
        key.shape[0],
        key.stride(0),
        scale.stride(0),
        cache.stride(0),
        key.shape[1],
        scale.shape[1],
        triton.next_power_of_2(key.shape[1]),
        triton.next_power_of_2(scale.shape[1]),
    )
