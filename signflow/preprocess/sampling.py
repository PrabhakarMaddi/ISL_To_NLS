"""Frame sampling (paper Sec VI.B.1.a-b p.8, Sec V.C p.6, Fig 5 p.7).

Plain-language summary
----------------------
The videos are recorded at 25 frames per second, but neighbouring frames are
almost identical. The paper keeps only a few frames per second:

* Training: pick a target rate between 5 and 8 fps, cut the video into
  equal segments (25 / target frames each) and take ONE RANDOM frame from
  each segment. A new rate and new frames are drawn every time the video is
  used, so the model sees the same sentence at different speeds.
* Inference: always 6 fps, and from each segment take the "most similar"
  frame instead of a random one, so the result is repeatable.
* A video recorded below 6 fps is rejected at inference (Fig 5 caption).
"""

from __future__ import annotations

from typing import List, Sequence, Tuple

import cv2
import numpy as np


class LowFrameRateError(ValueError):
    """Raised when a video is below the minimum frame rate (Fig 5)."""


def num_segments(num_frames: int, src_fps: float, target_fps: float) -> int:
    """How many frames the downsampled video has.

    Segments are "based on the actual and required frame rates" (Sec
    VI.B.1.b): each segment covers src_fps / target_fps original frames.
    Never more segments than frames, never fewer than one.
    """
    if num_frames <= 0:
        raise ValueError("Video has no frames")
    if src_fps <= 0 or target_fps <= 0:
        raise ValueError("Frame rates must be positive")
    n = int(round(num_frames * target_fps / src_fps))
    return int(min(max(n, 1), num_frames))


def segment_bounds(num_frames: int, n_segments: int) -> List[Tuple[int, int]]:
    """Split [0, num_frames) into n_segments contiguous, non-empty,
    almost-equal pieces. Returns (start, end) pairs, end exclusive."""
    edges = np.linspace(0, num_frames, n_segments + 1).round().astype(int)
    bounds = [(int(a), int(b)) for a, b in zip(edges[:-1], edges[1:])]
    assert all(b > a for a, b in bounds), bounds
    return bounds


def draw_train_fps(rng: np.random.Generator, fps_range=(5, 8), integer: bool = False) -> float:
    lo, hi = fps_range
    if integer:
        return float(rng.integers(int(lo), int(hi) + 1))
    return float(rng.uniform(lo, hi))


def sample_train_indices(num_frames: int, src_fps: float, rng: np.random.Generator,
                         fps_range=(5, 8), integer: bool = False) -> Tuple[np.ndarray, float]:
    """Random rate in fps_range, one random frame per segment.

    Returns (sorted frame indices, the rate used)."""
    target = draw_train_fps(rng, fps_range, integer)
    bounds = segment_bounds(num_frames, num_segments(num_frames, src_fps, target))
    idx = np.array([rng.integers(a, b) for a, b in bounds], dtype=np.int64)
    return idx, target


def _thumbs(frames: Sequence[np.ndarray], size: int) -> np.ndarray:
    out = []
    for f in frames:
        g = f if f.ndim == 2 else cv2.cvtColor(f, cv2.COLOR_RGB2GRAY)
        out.append(cv2.resize(g, (size, size), interpolation=cv2.INTER_AREA).astype(np.float32).ravel())
    return np.stack(out)


def most_similar_in_segment(thumbs: np.ndarray) -> int:
    """Index (within the segment) of the frame most similar to the segment
    as a whole: highest cosine similarity to the mean thumbnail. OURS, the
    paper does not define its similarity metric. Ties go to the earliest
    frame, so the choice is deterministic."""
    mean_thumb = thumbs.mean(axis=0)
    num = thumbs @ mean_thumb
    den = np.linalg.norm(thumbs, axis=1) * (np.linalg.norm(mean_thumb) + 1e-8) + 1e-8
    return int(np.argmax(num / den))


def check_min_fps(src_fps: float, min_fps: float = 6.0) -> None:
    if src_fps < min_fps:
        raise LowFrameRateError(
            f"Video is {src_fps:.2f} fps, below the minimum {min_fps} fps; the paper asks for a retake (Fig 5)."
        )


def sample_inference_indices(frames: Sequence[np.ndarray], src_fps: float, target_fps: float = 6.0,
                             thumb_size: int = 32, min_fps: float = 6.0) -> np.ndarray:
    """6 fps, most similar frame per segment (Sec V.C, Fig 5)."""
    check_min_fps(src_fps, min_fps)
    thumbs = _thumbs(frames, thumb_size)
    bounds = segment_bounds(len(frames), num_segments(len(frames), src_fps, target_fps))
    return np.array([a + most_similar_in_segment(thumbs[a:b]) for a, b in bounds], dtype=np.int64)
