"""The patches padded up to the NPU vision model's size with copies of the image's own 2x2 windows instead of zeros.

The NPU model runs 1,024 / 4,096 / 8,192 patches and has no attention mask; with zero patches every real patch also
attends to them and the output drifts the more the more padding there is (cosine 0.75-0.83 against the CPU for 4,400-
6,400 patches padded to 8,192). A copy of a whole window has the same pixels, position embedding and rotary
cos / sin as its original and computes exactly the same in every layer, so the only change is that the copied windows
count twice in the softmax; the copies are spread evenly over the image. pad_index is a graph input added by
vision_convert.py (add_copy_padding) and read by the Gather nodes in front of the model's DynamicPad nodes.
"""
from __future__ import annotations

import numpy as np

SIZES = (1024, 4096, 8192)


def copy_index(n: int, sizes=SIZES) -> np.ndarray:
    """int64 [size]: the n patches in order, then copies of whole windows (4 patches) picked evenly; size is the
    smallest of `sizes` that holds n (n itself above the largest)"""
    size = next((s for s in sizes if s >= n), n)
    nw, extra = n // 4, (size - n) // 4
    reps = np.full(nw, extra // nw, np.int64)
    rest = extra % nw
    i = np.arange(nw)
    reps += ((i + 1) * rest // nw > i * rest // nw).astype(np.int64)    # `rest` windows spread evenly get one more
    win = np.repeat(np.arange(nw), reps)
    copies = (4 * win[:, None] + np.arange(4)[None, :]).reshape(-1)
    return np.concatenate([np.arange(n, dtype=np.int64), copies.astype(np.int64)])
