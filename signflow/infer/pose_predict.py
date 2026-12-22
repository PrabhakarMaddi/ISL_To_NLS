"""Video -> ordered gloss list with the pose model (Phase 4 checkpoint).

Plain-language summary
----------------------
The same steps as training, for one new video:

1. decode the video and refuse it if it is below 6 fps (Sec VI.B.1.b);
2. find the ears and compute the alignment (Sec IV, Fig 1);
3. choose the 6 fps "most similar" frames on the aligned 112 x 112 frames
   (Sec VI.B.1.b), exactly as the dev / test videos were sampled;
4. run MediaPipe Holistic on the aligned 720 x 960 canvas of every frame
   (VIDEO mode needs the frames in order), fill gaps, compute the 455 pose
   and hand values per frame (Sec V.B), and keep the chosen frames;
5. Transformer -> per-frame gloss scores -> greedy CTC decoding -> glosses.

This is the pose-only model (Phase 4). The paper's final model uses RGB
(Phase 6); this predictor exists so the pipeline can be shown end to end
with the model that currently works best on our data.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

import cv2
import numpy as np
import torch

from ..config import SignFlowConfig, load_config
from ..eval.beam import beam_decode
from ..eval.decode import ctc_greedy_decode
from ..models.transformer import SignTransformer
from ..pose.extract import HolisticExtractor, ensure_holistic_model
from ..pose.features import Landmarks, compute_features, fill_missing
from ..preprocess.alignment import EarDetector, align_video, ensure_pose_model
from ..preprocess.sampling import check_min_fps, sample_inference_indices
from ..preprocess.video_io import read_video

REPO_ROOT = Path(__file__).resolve().parents[2]


@dataclass
class Prediction:
    glosses: List[str]
    fps: float
    frames: int
    steps: int  # frames given to the model (6 fps)
    hands_detected: float  # share of frames with at least one hand found
    frame_indices: List[int] = field(default_factory=list)


def canvas_frames(frames_bgr, est: dict, cfg: SignFlowConfig):
    """Aligned 720 x 960 RGB canvas of every frame (as Phase 3 used for MediaPipe)."""
    a = cfg.alignment
    m = np.array([[est["scale"], 0.0, est["shift_x"]], [0.0, est["scale"], est["shift_y"]]])
    for f in frames_bgr:
        c = cv2.warpAffine(f, m, (a.canvas_width, a.canvas_height), flags=cv2.INTER_LINEAR,
                           borderMode=cv2.BORDER_CONSTANT, borderValue=(a.pad_value,) * 3)
        yield cv2.cvtColor(c, cv2.COLOR_BGR2RGB)


class PosePredictor:
    def __init__(self, checkpoint: str | Path, device: str = "cpu"):
        ck = torch.load(Path(checkpoint), map_location="cpu", weights_only=False)
        self.cfg: SignFlowConfig = load_config(ck["config"])
        self.itos: List[str] = list(ck["vocab"])
        self.model = SignTransformer(ck["feature_dim"], len(self.itos), self.cfg.transformer,
                                     max_len=self.cfg.sampling.max_sequence_length)
        self.model.load_state_dict(ck["model"])
        self.model.to(device).eval()
        self.device = device
        norm = ck.get("feature_norm")
        self.norm = None if norm is None else [np.asarray(a, dtype=np.float32) for a in norm]
        self.dev_metrics = ck.get("dev", {})
        self.epoch = ck.get("epoch")
        self.beam_size, self.alpha = None, 0.0

    def log_probs(self, feats: np.ndarray) -> np.ndarray:
        """(T x 455) features at the 6 fps frames -> (T x classes) CTC log-probabilities."""
        if self.norm is not None:
            feats = (feats - self.norm[0]) / self.norm[1]
        x = torch.from_numpy(np.ascontiguousarray(feats, dtype=np.float32)).unsqueeze(0).to(self.device)
        with torch.no_grad():
            logits = self.model(x, torch.zeros(1, x.shape[1], dtype=torch.bool, device=self.device))
        return logits[0].float().log_softmax(-1).cpu().numpy()

    def decode_log_probs(self, lp: np.ndarray) -> List[str]:
        if self.beam_size is None:
            ids = ctc_greedy_decode(torch.from_numpy(lp).unsqueeze(0), torch.tensor([lp.shape[0]]))[0]
        else:
            ids = beam_decode(lp, self.beam_size, self.alpha)
        return [self.itos[i] for i in ids]

    def decode_features(self, feats: np.ndarray) -> List[str]:
        """(T x 455) features at the 6 fps frames -> gloss list."""
        return self.decode_log_probs(self.log_probs(feats))

    def set_decoder(self, beam_size: int | None = None, alpha: float = 0.0) -> None:
        """None = greedy (as in training); otherwise CTC beam search (Phase 7)."""
        self.beam_size, self.alpha = beam_size, float(alpha)

    def predict_landmarks(self, lm: Landmarks, indices) -> List[str]:
        """Use landmarks already extracted in Phase 3 (fast; no MediaPipe)."""
        feats = compute_features(fill_missing(lm, self.cfg.pose), self.cfg.pose, interpolate=False)
        return self.decode_features(feats[np.asarray(indices)])

    def predict_video(self, path: str | Path) -> Prediction:
        cfg = self.cfg
        dec = read_video(path)
        check_min_fps(dec.fps, cfg.sampling.min_input_fps)
        with EarDetector(ensure_pose_model(cfg.alignment, root=REPO_ROOT), cfg.alignment.min_ear_visibility) as d:
            aligned, est = align_video(dec.frames, d, cfg.alignment)
        s = cfg.sampling
        idx = sample_inference_indices(aligned, dec.fps, s.inference_fps, s.similarity_thumb_size, s.min_input_fps)
        holistic = ensure_holistic_model(cfg.pose, root=REPO_ROOT)
        lm = HolisticExtractor(holistic, cfg.pose).run(canvas_frames(dec.frames, est.to_dict(), cfg), dec.fps)
        det = lm.detected()
        glosses = self.predict_landmarks(lm, idx)
        return Prediction(glosses, float(dec.fps), len(dec.frames), len(idx),
                          float((det[:, 1] | det[:, 2]).mean()), [int(i) for i in idx])
