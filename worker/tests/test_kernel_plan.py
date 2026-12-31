# Copyright (c) 2026 xengine Contributors
# SPDX-License-Identifier: MIT

import pytest

from xengine_worker.models._kernel_plan import AttentionPrologue, KernelPlan


def test_kernel_plan_rejects_unregistered_backend_or_page_geometry():
    calls = []
    plan = KernelPlan(
        prologue=AttentionPrologue(calls.append, calls.append),
        decode=calls.append,
        prefill=calls.append,
    )
    registry = {("test", 16): plan}
    assert KernelPlan.select(registry, backend="test", page_block_tokens=16) is plan
    for backend, size in (("other", 16), ("test", 32)):
        with pytest.raises(ValueError, match="No attention kernels"):
            KernelPlan.select(registry, backend=backend, page_block_tokens=size)
    assert not calls
