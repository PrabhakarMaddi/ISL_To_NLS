"""Filling frames where MediaPipe missed a hand (Fig 4: "Interpolation:
Polynomial (degree 2)").

Plain-language summary
----------------------
MediaPipe sometimes loses a hand for a few frames (motion blur, the hand
leaving the picture). Fig 4 shows these gaps being filled by fitting a
degree-2 polynomial through the detected values, one coordinate at a time.
Before the first and after the last detection nothing is invented: those
frames are set to 0, as in Fig 4's plots.

The paper's wording matches pandas' ``interpolate(method="polynomial",
order=2)``, which we use with ``limit_area="inside"``. With fewer than three
detections a degree-2 fit is impossible; then we fall back to straight-line
filling (two detections) or leave the frames at 0 (one or none). OURS.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd


def interpolate_missing(x: np.ndarray, order: int = 2, fill_value: float = 0.0) -> np.ndarray:
    """x: T x ... array with NaN where values are missing. Each column (all
    trailing dimensions flattened) is filled independently along time."""
    shape = x.shape
    flat = np.asarray(x, dtype=np.float64).reshape(shape[0], -1)
    out = flat.copy()
    for j in range(flat.shape[1]):
        col = flat[:, j]
        valid = ~np.isnan(col)
        n = int(valid.sum())
        if n == 0 or n == len(col):
            continue
        s = pd.Series(col)
        if n > order:
            method = {"method": "polynomial", "order": order}
        elif n >= 2:
            method = {"method": "linear"}
        else:
            continue
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            out[:, j] = s.interpolate(limit_area="inside", **method).to_numpy()
    out = np.where(np.isnan(out), fill_value, out)
    return out.reshape(shape).astype(np.float32)
