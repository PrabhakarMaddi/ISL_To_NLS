"""Running MediaPipe Holistic over a video (Fig 4, top).

mediapipe >= 0.10.30 dropped the legacy ``mp.solutions.holistic``; the
Tasks ``HolisticLandmarker`` is the same model family. It runs in VIDEO
mode so hands and body are tracked from frame to frame, like the legacy
solution's default. Each video gets a fresh landmarker because VIDEO mode
needs increasing timestamps.

Holistic runs on the alignment-corrected 720 x 960 frame (Sec IV), so the
coordinates live in the same aligned space as the RGB input of the CNN.
"""

from __future__ import annotations

import urllib.request
from pathlib import Path
from typing import Iterable

import numpy as np

from ..config import PoseConfig
from .features import Landmarks
from .skeleton import NUM_HAND, NUM_POSE


def ensure_holistic_model(cfg: PoseConfig, root: Path | None = None) -> Path:
    path = Path(cfg.holistic_model_path)
    if root is not None and not path.is_absolute():
        path = Path(root) / path
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".part")
        urllib.request.urlretrieve(cfg.holistic_model_url, tmp)
        tmp.rename(path)
    return path


def _to_array(landmarks, n: int, with_visibility: bool) -> np.ndarray:
    width = 4 if with_visibility else 3
    out = np.full((n, width), np.nan, dtype=np.float32)
    if not landmarks:
        return out
    if len(landmarks) != n:
        raise ValueError(f"Expected {n} landmarks, got {len(landmarks)}")
    for i, p in enumerate(landmarks):
        out[i, :3] = (p.x, p.y, p.z)
        if with_visibility:
            v = getattr(p, "visibility", None)
            out[i, 3] = np.nan if v is None else v
    return out


class HolisticExtractor:
    def __init__(self, model_path: str | Path, cfg: PoseConfig):
        self.model_path = str(model_path)
        self.cfg = cfg

    def _create(self):
        from mediapipe.tasks.python import BaseOptions, vision

        options = vision.HolisticLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=self.model_path),
            running_mode=vision.RunningMode.VIDEO,
            min_pose_detection_confidence=self.cfg.min_pose_detection_confidence,
            min_hand_landmarks_confidence=self.cfg.min_hand_landmarks_confidence,
        )
        return vision.HolisticLandmarker.create_from_options(options)

    def run(self, frames_rgb: Iterable[np.ndarray], fps: float) -> Landmarks:
        """frames_rgb: uint8 H x W x 3 RGB frames in time order."""
        import mediapipe as mp

        pose, left, right = [], [], []
        landmarker = self._create()
        try:
            for i, frame in enumerate(frames_rgb):
                ts = int(round(i * 1000.0 / fps))
                r = landmarker.detect_for_video(
                    mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(frame)), ts)
                pose.append(_to_array(r.pose_landmarks, NUM_POSE, True))
                left.append(_to_array(r.left_hand_landmarks, NUM_HAND, False))
                right.append(_to_array(r.right_hand_landmarks, NUM_HAND, False))
        finally:
            try:
                landmarker.close()
            except Exception:
                pass
        if not pose:
            raise ValueError("No frames given")
        return Landmarks(np.stack(pose), np.stack(left), np.stack(right))
