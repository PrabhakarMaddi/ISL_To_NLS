"""Pose-feature sequences for Transformer pretraining (Phase 4).

Same frame sampling as the RGB pipeline: training draws a new 5-8 fps
sample every epoch (Sec VI.B.1.a-b); dev / test use 6 fps with the most
similar frame per segment, chosen on the cached RGB frames so pose and RGB
pick the very same frames (Sec V.C, Fig 5).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Sequence

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from ..config import SignFlowConfig
from ..pose.features import compute_features, fill_missing
from ..pose.store import load_landmarks
from ..preprocess.sampling import sample_inference_indices, sample_train_indices
from .dataset import CTCLengthError
from .frame_cache import read_frames
from .glosses import Vocabulary, ctc_min_input_length


def inference_indices_for(frame_cache: Path, video: str, cfg: SignFlowConfig) -> np.ndarray:
    """The 6 fps "most similar frame" indices, chosen on the cached RGB frames."""
    s = cfg.sampling
    frames, fps = read_frames(frame_cache, video)
    return sample_inference_indices(frames, fps, s.inference_fps, s.similarity_thumb_size, s.min_input_fps)


class PoseSequenceDataset(Dataset):
    def __init__(self, manifest: pd.DataFrame, split: str, vocab: Vocabulary, pose_dir: Path,
                 cfg: SignFlowConfig, mode: str = "train", frame_cache: Optional[Path] = None,
                 seed: int = 0, mirror: Optional[bool] = None, eval_indices: Optional[dict] = None):
        if mode not in ("train", "eval"):
            raise ValueError("mode must be 'train' or 'eval'")
        rows = manifest[(manifest["split"] == split) & manifest["usable"].astype(bool)]
        if rows.empty:
            raise ValueError(f"No usable videos in split {split!r}")
        self.rows = rows.reset_index(drop=True)
        self.cfg, self.mode, self.seed, self.epoch = cfg, mode, seed, 0
        self.p_mirror = (cfg.pose_pretrain.p_mirror if mode == "train" else 0.0) if mirror is None else float(mirror)
        self.targets = [vocab.encode(str(g).split()) for g in self.rows["gloss"]]
        self.features, self.mirrored, self.fps, self.eval_idx = [], [], [], []
        s = cfg.sampling
        for _, row in self.rows.iterrows():
            lm, _ = load_landmarks(pose_dir, row["video"])
            filled = fill_missing(lm, cfg.pose)
            self.features.append(compute_features(filled, cfg.pose, interpolate=False))
            self.mirrored.append(compute_features(filled.mirrored(), cfg.pose, interpolate=False)
                                 if self.p_mirror > 0 else None)
            fps = float(row["fps"])
            self.fps.append(fps)
            if mode == "eval":
                if eval_indices is not None:
                    idx = np.asarray(eval_indices[row["video"]], dtype=np.int64)
                elif frame_cache is not None:
                    idx = inference_indices_for(frame_cache, row["video"], cfg)
                else:
                    raise ValueError("eval mode needs the Phase 2 frame cache or precomputed eval_indices "
                                     "to pick the 6 fps frames")
                if idx.max() >= lm.num_frames:
                    raise ValueError(f"{row['video']}: frame index {idx.max()} beyond {lm.num_frames} pose frames")
                self.eval_idx.append(idx)
        self.feature_dim = self.features[0].shape[1]
        self.norm = None  # (mean, std) applied in __getitem__ when set

    def feature_stats(self):
        """Mean and std of every feature over all training frames."""
        allf = np.concatenate(self.features)
        std = allf.std(0)
        return allf.mean(0).astype(np.float32), np.where(std < 1e-6, 1.0, std).astype(np.float32)

    def __len__(self) -> int:
        return len(self.rows)

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __getitem__(self, i: int) -> Dict:
        s = self.cfg.sampling
        if self.mode == "train":
            rng = np.random.default_rng([self.seed, self.epoch, i])
            idx, rate = sample_train_indices(len(self.features[i]), self.fps[i], rng, s.train_fps_range,
                                             s.train_fps_integer)
            use_mirror = self.mirrored[i] is not None and rng.random() < self.p_mirror
        else:
            idx, rate, use_mirror = self.eval_idx[i], float(s.inference_fps), False
        feats = (self.mirrored[i] if use_mirror else self.features[i])[idx]
        if self.norm is not None:
            feats = (feats - self.norm[0]) / self.norm[1]
        target = self.targets[i]
        if len(idx) > s.max_sequence_length:
            raise ValueError(f"{self.rows.loc[i, 'video']}: {len(idx)} steps > {s.max_sequence_length}")
        if len(idx) < ctc_min_input_length(target):
            raise CTCLengthError(f"{self.rows.loc[i, 'video']}: {len(idx)} steps too short for CTC")
        return {"x": torch.from_numpy(np.ascontiguousarray(feats)), "target": torch.tensor(target),
                "length": len(idx), "video_id": self.rows.loc[i, "video"], "mirrored": use_mirror,
                "fps_used": rate}


@dataclass
class PoseCollator:
    pad_mode: str = "fixed"
    max_len: int = 250
    blank_index: int = 0

    def __call__(self, batch: Sequence[Dict]) -> Dict:
        lengths = torch.tensor([b["length"] for b in batch])
        T = self.max_len if self.pad_mode == "fixed" else int(lengths.max())
        if self.pad_mode not in ("fixed", "longest"):
            raise ValueError(self.pad_mode)
        if int(lengths.max()) > T:
            raise ValueError("Clip longer than max_len")
        F = batch[0]["x"].shape[1]
        x = torch.zeros(len(batch), T, F)
        mask = torch.ones(len(batch), T, dtype=torch.bool)
        for i, b in enumerate(batch):
            x[i, : b["length"]] = b["x"]
            mask[i, : b["length"]] = False
        targets = [b["target"] for b in batch]
        flat = torch.cat(targets)
        if (flat == self.blank_index).any():
            raise ValueError("Targets must not contain the blank")
        for b in batch:
            if b["length"] < ctc_min_input_length(b["target"].tolist()):
                raise CTCLengthError(b["video_id"])
        return {"x": x, "padding_mask": mask, "input_lengths": lengths, "targets": flat,
                "target_lengths": torch.tensor([len(t) for t in targets]),
                "video_ids": [b["video_id"] for b in batch]}
