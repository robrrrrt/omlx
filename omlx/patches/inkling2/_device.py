# SPDX-License-Identifier: Apache-2.0
"""Whether Inkling 2's Metal kernels can run on the default device."""

import mlx.core as mx


def on_metal() -> bool:
    """True on a Metal GPU. On CUDA (and CPU) the kernels take their MLX
    reference paths instead, which are written to match the kernels' rounding."""
    return mx.default_device() == mx.gpu and mx.metal.is_available()
