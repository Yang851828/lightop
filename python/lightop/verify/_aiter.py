# SPDX-License-Identifier: Apache-2.0
"""Build only the requested IPC specialization against the active AITER headers."""

from pathlib import Path

from ._jit import SRC, library


def ipc_library(source):
    from aiter.jit.core import AITER_CSRC_DIR, CK_DIR

    header = Path(AITER_CSRC_DIR) / "include/custom_all_reduce.cuh"
    headers = (SRC / "ihc_math.cuh", header)
    if source == "ipc_post.hip":
        headers += (SRC / "ipc_post_finish.cuh",)
    return library(
        SRC / source,
        headers,
        (
            f"-I{header.parent}",
            f"-I{CK_DIR}/include",
            "-std=c++20",
            "-DUSE_ROCM",
            "-DDTK_ENV",
        ),
    )
