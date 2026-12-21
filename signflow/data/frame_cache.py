"""On-disk cache of aligned 112 x 112 frames (one .npz per video).

Every decoded frame is kept (25 fps), already alignment-corrected and
resized, so the expensive decode + MediaPipe step runs once. The random
frame sampling and the augmentations still run fresh every epoch on top of
the cache, which keeps the training procedure the same as the paper's.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pandas as pd

INDEX_FILE = "index.csv"
FRAMES_DIR = "frames"
CACHE_MARKER = "signflow_frame_cache.json"


def cache_key(video_relpath: str) -> str:
    return hashlib.sha1(video_relpath.replace("\\", "/").encode("utf-8")).hexdigest()[:16]


def frame_file(cache_dir: Path, video_relpath: str) -> Path:
    return Path(cache_dir) / FRAMES_DIR / f"{cache_key(video_relpath)}.npz"


def write_frames(cache_dir: Path, video_relpath: str, frames: np.ndarray, fps: float,
                 meta: Dict, compress: bool = True) -> Path:
    """Write one video's frames. Refuses to overwrite an existing file;
    writes to a temporary name first so an interrupted run never leaves a
    half-written cache entry."""
    if frames.dtype != np.uint8 or frames.ndim != 4 or frames.shape[-1] != 3:
        raise ValueError(f"frames must be T x H x W x 3 uint8, got {frames.shape} {frames.dtype}")
    path = frame_file(cache_dir, video_relpath)
    if path.exists():
        raise FileExistsError(f"Cache entry already exists: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".tmp.npz")
    saver = np.savez_compressed if compress else np.savez
    saver(tmp, frames=frames, fps=np.float64(fps), video=np.array(video_relpath),
          meta=np.array(json.dumps(meta)))
    os.replace(tmp, path)
    return path


def read_frames(cache_dir: Path, video_relpath: str):
    """Returns (frames uint8 T x 112 x 112 x 3 RGB, fps)."""
    path = frame_file(cache_dir, video_relpath)
    with np.load(path, allow_pickle=False) as z:
        stored = str(z["video"])
        if stored != video_relpath.replace("\\", "/") and stored != video_relpath:
            raise ValueError(f"Cache file {path} belongs to {stored!r}, not {video_relpath!r}")
        return z["frames"], float(z["fps"])


def load_index(cache_dir: Path) -> pd.DataFrame:
    path = Path(cache_dir) / INDEX_FILE
    if not path.exists():
        raise FileNotFoundError(f"No {INDEX_FILE} in {cache_dir}; run scripts/phase2_cache_frames.py first")
    return pd.read_csv(path)


def is_cache_dir(path: Path) -> bool:
    return (Path(path) / CACHE_MARKER).exists()
