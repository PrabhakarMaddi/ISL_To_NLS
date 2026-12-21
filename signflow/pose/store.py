"""On-disk layout of the Phase 3 pose cache (one .npz per video)."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ..data.frame_cache import cache_key
from .features import Landmarks

MARKER = "signflow_pose_cache.json"
LANDMARK_DIR = "landmarks"


def landmark_file(out: Path, video: str) -> Path:
    return Path(out) / LANDMARK_DIR / f"{cache_key(video)}.npz"


def save_landmarks(out: Path, video: str, lm: Landmarks, feats: np.ndarray) -> Path:
    path = landmark_file(out, video)
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez_compressed(tmp, pose=lm.pose, left=lm.left, right=lm.right, features=feats,
                        video=np.array(video))
    tmp.replace(path)
    return path


def load_landmarks(out: Path, video: str):
    """Returns (Landmarks with NaN gaps, features T x F)."""
    path = landmark_file(out, video)
    with np.load(path, allow_pickle=False) as z:
        if str(z["video"]) != video:
            raise ValueError(f"{path} belongs to {z['video']}")
        return Landmarks(z["pose"], z["left"], z["right"]), z["features"]
