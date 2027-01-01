# Copyright (c) 2026 xengine Contributors
# SPDX-License-Identifier: MIT

"""C-ABI launch-status checking for `libxengine_ascend_ops.so` (#160).

Pure-Python (no PyTorch dependency) helpers that negotiate the ABI version of
`libxengine_ascend_ops.so` and attach `restype = ctypes.c_uint32` + `errcheck`
to every `xengine_launch_*` ctypes binding so non-zero ACL launch/registration
codes raise `AscendKernelLaunchError` (a `RuntimeError` subclass) instead of
being silently dropped.

Legacy prebuilt `.so` images (ABI v1, without `xengine_ascend_ops_abi_version`)
have `void xengine_launch_*` signatures; reading `c_uint32` from a `void` C
function would inspect uninitialized return registers (`w0`/`eax`). For those
legacy `.so` images we preserve `restype = None` and emit a one-time warning
until the library is rebuilt.
"""

from __future__ import annotations

from contextlib import suppress
import ctypes
import sys
from typing import Any

ASCEND_OPS_LAUNCH_STATUS_ABI: int = 2

_WARNED_LEGACY_ABI_HANDLES: set[int] = set()


class AscendKernelLaunchError(RuntimeError):
    """Raised when an Ascend C C-ABI kernel launcher returns a non-zero ACL error code."""

    def __init__(self, symbol_name: str, acl_error: int) -> None:
        self.symbol_name = symbol_name
        self.acl_error = int(acl_error)
        super().__init__(
            f"Ascend C kernel launch failed: {symbol_name} returned "
            f"aclError={self.acl_error} (0x{self.acl_error:x})"
        )


def detect_launch_status_abi(lib: Any) -> int:
    """Return the C-ABI version of `lib` (`>= 2` returns `uint32_t` status, `1` is legacy `void`)."""
    abi_fn = getattr(lib, "xengine_ascend_ops_abi_version", None)
    if abi_fn is None:
        lib_key = int(getattr(lib, "_handle", id(lib)))
        if lib_key not in _WARNED_LEGACY_ABI_HANDLES:
            _WARNED_LEGACY_ABI_HANDLES.add(lib_key)
            print(
                "[xengine_ascend_ops] WARNING: loaded legacy libxengine_ascend_ops.so "
                "without xengine_ascend_ops_abi_version (ABI v1); C-ABI launch status "
                "checking is disabled until the library is rebuilt.",
                file=sys.stderr,
            )
        return 1
    abi_fn.argtypes = []
    abi_fn.restype = ctypes.c_uint32
    return int(abi_fn())


def get_registration_status(lib: Any) -> int | None:
    """Return CANN binary registration status (`0` = ok, non-zero = ACL error, `None` = legacy)."""
    reg_fn = getattr(lib, "xengine_ascend_ops_registration_status", None)
    if reg_fn is None:
        return None
    reg_fn.argtypes = []
    reg_fn.restype = ctypes.c_uint32
    return int(reg_fn())


def bind_launch_restype(fn: Any, symbol_name: str, *, abi_version: int) -> None:
    """Configure `restype` and `errcheck` on a `ctypes` `xengine_launch_*` function."""
    if abi_version >= ASCEND_OPS_LAUNCH_STATUS_ABI:
        fn.restype = ctypes.c_uint32

        def _check_launch_status(result: int, _func: Any, _arguments: Any) -> int:
            rc = int(result)
            if rc != 0:
                raise AscendKernelLaunchError(symbol_name, rc)
            return 0

        fn.errcheck = _check_launch_status
    else:
        fn.restype = None
        with suppress(AttributeError):
            del fn.errcheck
