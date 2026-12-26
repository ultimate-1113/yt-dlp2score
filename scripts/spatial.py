"""Short stereo and mono checks on unnormalised, sample-aligned float PCM."""

import numpy as np

from song import RATE

WIDTH = RATE // 20
HOP = WIDTH // 2
FIELDS = ["rms_dbfs", "peak_dbfs", "right_minus_left_db", "mono_fold_db", "side_dbfs"]


def power_db(p):
    # A finite display floor, not an activity decision.
    return 10 * np.log10(np.maximum(p, 1e-16))


def rms(x):
    if not len(x):
        return None
    return round(float(power_db(np.mean(np.square(x, dtype="d")))), 4)


def windows(x):
    """50 ms with 50% overlap and an end-aligned window. Do not borrow from the next bar."""
    n = min(len(x), WIDTH)
    start = np.arange(0, len(x) - n + 1, HOP)
    if start[-1] + n < len(x):
        start = np.append(start, len(x) - n)
    y = np.lib.stride_tricks.sliding_window_view(x, n, axis=0)[start]
    left, right = y[:, 0], y[:, 1]
    l, r = np.mean(np.square(y, dtype="d"), axis=2).T
    level = power_db((l + r) / 2)
    peak = power_db(np.max(np.abs(y), axis=(1, 2)).astype("d") ** 2)
    mid = power_db(np.mean(np.square(left + right, dtype="d"), axis=1) / 4)
    side = power_db(np.mean(np.square(left - right, dtype="d"), axis=1) / 4)
    return start, np.column_stack([level, peak, power_db(r) - power_db(l), mid - level, side])
