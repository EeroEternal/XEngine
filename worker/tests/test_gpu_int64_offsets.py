# Copyright (c) 2026 xengine Contributors
# SPDX-License-Identifier: MIT

"""Exercise real folded element offsets, including products beyond signed int32."""

import pytest


def test_remote_slot_and_injection_addresses():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0):
        pytest.skip("requires SM120")
    if torch.cuda.mem_get_info()[0] < 10 * 1024**3:
        pytest.skip("requires 10 GiB free for sparse strides")

    from evokernels.sm120.dsv41_native_ops import all_causal_slots_sm120
    from evokernels.sm120.qwen4_ops import _hc_down_gemv_260cta_kernel

    stride = 2**30 + 256
    slots = torch.empty_strided((3, 130), (stride, 1), device="cuda", dtype=torch.int32)
    slots.fill_(-11)
    pages = torch.tensor([[1], [2], [3]], device="cuda", dtype=torch.int32)
    all_causal_slots_sm120(
        pages, torch.arange(3, device="cuda", dtype=torch.int32),
        torch.ones(3, device="cuda", dtype=torch.int32), slots,
        compress_ratio=1, lat_pp=2, mla_arena_base=0,
    )
    assert slots[:, 127:].tolist() == [[-11, 2, 3], [-11, 4, 5], [-11, 6, 7]]
    del slots
    opts = {"device": "cuda", "dtype": torch.bfloat16}
    col = 2**23 + 8
    target = torch.empty_strided((1, 260), (1, col), **opts)
    target.fill_(-7)
    h = torch.ones((1, 8192), **opts)
    w = torch.ones((260, 8192), **opts)
    low = torch.empty((1, 256), **opts)
    inj = torch.empty((1, 4), **opts)
    _hc_down_gemv_260cta_kernel[(260,)](
        h, w, target, low, inj, 1, 8192, 8192, 1, 256, 4,
        HAS_INJECT=True, MAX_M=1, DI_COL_STRIDE=col, num_warps=8,
    )
    assert target[0, 255:].tolist() == [-7, 8192, 8192, 8192, 8192]
    assert torch.equal(target[:, 256:], inj)
