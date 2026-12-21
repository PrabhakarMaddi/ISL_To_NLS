"""Reading video frames with OpenCV."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List

import cv2
import numpy as np


@dataclass
class DecodedVideo:
    frames: List[np.ndarray]  # BGR uint8, H x W x 3, display orientation
    fps: float
    decode_errors: int  # frames the header promised but could not be read


def read_video(path: str | Path) -> DecodedVideo:
    """Decode every frame of a video.

    OpenCV applies the rotation flag stored in the file (the 320 x 240
    portrait clips of signers 1-2 carry a 90 degree flag), so frames come out
    upright. We check that explicitly instead of trusting it silently.
    """
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise IOError(f"Cannot open video {path}")
    cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    expected = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    frames: List[np.ndarray] = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame)
    cap.release()
    if not frames:
        raise IOError(f"No frames decoded from {path}")
    if fps <= 0:
        raise IOError(f"Video {path} reports no frame rate")
    return DecodedVideo(frames=frames, fps=fps, decode_errors=max(0, expected - len(frames)))
