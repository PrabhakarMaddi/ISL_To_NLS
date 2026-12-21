"""Alignment correction (paper Sec IV, Fig 1, p.3-4).

Plain-language summary
----------------------
Signers do not always stand in the middle of the picture, and they stand at
different distances from the camera. The paper fixes this before anything
else:

1. MediaPipe pose finds both ears. Their midpoint is "the signer's centre"
   and their distance tells us how big the signer appears.
2. The picture is shifted so the signer's centre lands on a fixed point of
   the output frame, and scaled ("scale value" in Fig 1).
3. The result is a 4:3 frame of 720 x 960 pixels, which is then shrunk to
   112 x 112 for the CNN.

We build one affine transform (shift + uniform scale) per video from the
median ear positions over a few frames, and apply it to every frame. Doing
it per video keeps the signer's own head and body motion intact. Details the
paper leaves open are marked OURS in ``AlignmentConfig``.
"""

from __future__ import annotations

import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import List, Optional, Sequence

import cv2
import numpy as np

from ..config import AlignmentConfig

LEFT_EAR, RIGHT_EAR = 7, 8  # MediaPipe pose landmark indices


@dataclass
class EarObservation:
    mid_x: float  # pixels, in the frame given to the detector
    mid_y: float
    distance: float  # pixels


@dataclass
class AlignmentEstimate:
    frame_width: int
    frame_height: int
    mid_x: float
    mid_y: float
    ear_distance: float
    probed: int
    detected: int
    status: str  # "ok" or "fallback_center"
    scale: float = 0.0
    shift_x: float = 0.0
    shift_y: float = 0.0

    def to_dict(self) -> dict:
        return asdict(self)


def ensure_pose_model(cfg: AlignmentConfig, root: Path | None = None) -> Path:
    """Return the local path of the MediaPipe pose model, downloading it the
    first time."""
    path = Path(cfg.pose_model_path)
    if root is not None and not path.is_absolute():
        path = Path(root) / path
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".part")
        urllib.request.urlretrieve(cfg.pose_model_url, tmp)
        tmp.rename(path)
    return path


class EarDetector:
    """Thin wrapper around the MediaPipe Tasks PoseLandmarker."""

    def __init__(self, model_path: str | Path, min_visibility: float = 0.5):
        from mediapipe.tasks.python import BaseOptions, vision

        options = vision.PoseLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(model_path)),
            running_mode=vision.RunningMode.IMAGE,
            num_poses=1,
        )
        self._landmarker = vision.PoseLandmarker.create_from_options(options)
        self.min_visibility = min_visibility

    def __call__(self, frame_bgr: np.ndarray) -> Optional[EarObservation]:
        import mediapipe as mp

        h, w = frame_bgr.shape[:2]
        rgb = np.ascontiguousarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
        result = self._landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
        if not result.pose_landmarks:
            return None
        lm = result.pose_landmarks[0]
        e1, e2 = lm[LEFT_EAR], lm[RIGHT_EAR]
        vis = [getattr(e, "visibility", 1.0) for e in (e1, e2)]
        if min(v if v is not None else 1.0 for v in vis) < self.min_visibility:
            return None
        x1, y1, x2, y2 = e1.x * w, e1.y * h, e2.x * w, e2.y * h
        return EarObservation(mid_x=(x1 + x2) / 2, mid_y=(y1 + y2) / 2,
                              distance=float(np.hypot(x1 - x2, y1 - y2)))

    def close(self) -> None:
        try:
            self._landmarker.close()
        except Exception:
            pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def probe_indices(num_frames: int, count: int) -> List[int]:
    """Evenly spaced frame indices (all frames if the video is short)."""
    if num_frames <= count:
        return list(range(num_frames))
    return sorted(set(np.linspace(0, num_frames - 1, count).round().astype(int).tolist()))


def estimate_alignment(frames: Sequence[np.ndarray], detector, cfg: AlignmentConfig) -> AlignmentEstimate:
    """Median ear midpoint and ear distance over a few frames of one video.

    ``detector`` is any callable frame -> EarObservation | None, so tests can
    pass a fake one.
    """
    h, w = frames[0].shape[:2]
    idx = probe_indices(len(frames), cfg.probe_frames)
    obs = [o for o in (detector(frames[i]) for i in idx) if o is not None and o.distance > 1.0]
    if len(obs) < min(cfg.min_detections, len(idx)):
        est = AlignmentEstimate(w, h, w / 2.0, h * cfg.target_y_frac, 0.0, len(idx), len(obs), "fallback_center")
    else:
        est = AlignmentEstimate(
            w, h,
            float(np.median([o.mid_x for o in obs])),
            float(np.median([o.mid_y for o in obs])),
            float(np.median([o.distance for o in obs])),
            len(idx), len(obs), "ok",
        )
    m = alignment_matrix(est, cfg)
    est.scale, est.shift_x, est.shift_y = float(m[0, 0]), float(m[0, 2]), float(m[1, 2])
    return est


def alignment_matrix(est: AlignmentEstimate, cfg: AlignmentConfig) -> np.ndarray:
    """2 x 3 affine matrix from the original frame to the 720 x 960 canvas.

    canvas = scale * frame + shift, with the ear midpoint mapped to
    (target_x_frac * width, target_y_frac * height).
    """
    if cfg.scale_mode == "ear_distance" and est.status == "ok" and est.ear_distance > 0:
        scale = cfg.target_ear_distance_frac * cfg.canvas_height / est.ear_distance
    elif cfg.scale_mode in ("height", "ear_distance"):
        # "height" mode, and the fallback when no ears were found: keep the
        # aspect ratio and make the frame 720 px tall.
        scale = cfg.canvas_height / est.frame_height
    else:
        raise ValueError(f"Unknown scale_mode {cfg.scale_mode!r}")
    tx = cfg.target_x_frac * cfg.canvas_width - scale * est.mid_x
    ty = cfg.target_y_frac * cfg.canvas_height - scale * est.mid_y
    return np.array([[scale, 0.0, tx], [0.0, scale, ty]], dtype=np.float64)


def align_frame(frame: np.ndarray, matrix: np.ndarray, cfg: AlignmentConfig) -> np.ndarray:
    """Warp one frame onto the 720 x 960 canvas, then resize to 112 x 112.

    Two steps on purpose: the warp keeps detail at canvas resolution, and
    INTER_AREA gives a clean (non-aliased) shrink to 112 x 112. The 4:3
    canvas is squeezed into a square, as the paper resizes "directly to
    112 x 112" (Sec IV p.4).
    """
    canvas = cv2.warpAffine(
        frame, matrix, (cfg.canvas_width, cfg.canvas_height),
        flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
        borderValue=(cfg.pad_value,) * 3,
    )
    return cv2.resize(canvas, (cfg.output_size, cfg.output_size), interpolation=cv2.INTER_AREA)


def align_video(frames: Sequence[np.ndarray], detector, cfg: AlignmentConfig):
    """Align every frame. Returns (uint8 array T x 112 x 112 x 3 RGB, estimate)."""
    est = estimate_alignment(frames, detector, cfg)
    m = alignment_matrix(est, cfg)
    out = np.empty((len(frames), cfg.output_size, cfg.output_size, 3), dtype=np.uint8)
    for i, f in enumerate(frames):
        out[i] = cv2.cvtColor(align_frame(f, m, cfg), cv2.COLOR_BGR2RGB)
    return out, est
