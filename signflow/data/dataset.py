"""PyTorch Dataset and collate function for continuous sign videos.

What one item contains
----------------------
* ``video``: float tensor 3 x T x 112 x 112 (channels first, the layout
  torchvision's mc3_18 expects), normalised with the Kinetics mean / std.
* ``target``: the gloss ids of the sentence (no blank).
* ``length``: T, the number of real frames.

``collate`` pads a batch to 250 frames (paper Sec VI.B.1.d) or to the
longest clip, and returns the masks and lengths CTC needs.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from ..config import SignFlowConfig
from ..preprocess.augment import VideoAugmenter
from ..preprocess.sampling import sample_inference_indices, sample_train_indices
from .frame_cache import read_frames
from .glosses import Vocabulary, ctc_min_input_length


class CTCLengthError(ValueError):
    """A clip has fewer time steps than CTC needs for its gloss sequence."""


def load_split_manifest(manifest_csv: Path, split_csv: Optional[Path] = None) -> pd.DataFrame:
    """Phase 1 manifest, with the split column optionally replaced by a
    split file (e.g. one of the leave-one-signer-out folds)."""
    m = pd.read_csv(manifest_csv)
    if split_csv is not None:
        s = pd.read_csv(split_csv)[["video", "split"]]
        m = m.drop(columns=["split"]).merge(s, on="video", how="left")
        m["split"] = m["split"].fillna("excluded")
    return m


class SignVideoDataset(Dataset):
    """Reads aligned frames from the Phase 2 cache.

    mode="train": random rate in [5, 8] fps, random frame per segment,
    augmentations on. mode="eval": 6 fps, most similar frame per segment,
    no augmentation (Sec VI.B.1.b).
    """

    def __init__(self, manifest: pd.DataFrame, split: str, vocab: Vocabulary, cache_dir: Path,
                 cfg: SignFlowConfig, mode: str = "train", seed: int = 0,
                 augment: Optional[bool] = None):
        if mode not in ("train", "eval"):
            raise ValueError("mode must be 'train' or 'eval'")
        rows = manifest[(manifest["split"] == split) & (manifest["usable"].astype(bool))]
        if rows.empty:
            raise ValueError(f"No usable videos in split {split!r}")
        self.rows = rows.reset_index(drop=True)
        self.vocab = vocab
        self.cache_dir = Path(cache_dir)
        self.cfg = cfg
        self.mode = mode
        self.seed = seed
        self.epoch = 0
        use_aug = (mode == "train") if augment is None else augment
        self.augmenter = VideoAugmenter(cfg.augment, seed=seed) if use_aug and cfg.augment.enabled else None
        self._mean = torch.tensor(cfg.loader.mean, dtype=torch.float32).view(3, 1, 1, 1)
        self._std = torch.tensor(cfg.loader.std, dtype=torch.float32).view(3, 1, 1, 1)
        # Encode every label now so a bad gloss fails at start-up, not mid-epoch.
        self.targets = [vocab.encode(str(g).split()) for g in self.rows["gloss"]]
        for t, g in zip(self.targets, self.rows["gloss"]):
            if not t:
                raise ValueError(f"Empty gloss sequence: {g!r}")

    def __len__(self) -> int:
        return len(self.rows)

    def set_epoch(self, epoch: int) -> None:
        """Call once per epoch so the random frame choice changes each epoch
        while staying reproducible."""
        self.epoch = epoch

    def _rng(self, index: int) -> np.random.Generator:
        return np.random.default_rng([self.seed, self.epoch, index])

    def select_frames(self, frames: np.ndarray, fps: float, index: int):
        s = self.cfg.sampling
        if self.mode == "train":
            idx, rate = sample_train_indices(len(frames), fps, self._rng(index), s.train_fps_range,
                                             s.train_fps_integer)
        else:
            idx = sample_inference_indices(frames, fps, s.inference_fps, s.similarity_thumb_size,
                                           s.min_input_fps)
            rate = float(s.inference_fps)
        return idx, rate

    def __getitem__(self, index: int) -> Dict:
        row = self.rows.iloc[index]
        frames, fps = read_frames(self.cache_dir, row["video"])
        idx, rate = self.select_frames(frames, fps, index)
        clip = frames[idx]
        if self.augmenter is not None:
            self.augmenter.reseed(int(self._rng(index).integers(2**31 - 1)))
            clip = self.augmenter(clip)
        T = clip.shape[0]
        max_len = self.cfg.sampling.max_sequence_length
        if T > max_len:
            raise ValueError(f"{row['video']}: {T} frames after sampling exceeds the maximum {max_len}")
        target = self.targets[index]
        need = ctc_min_input_length(target)
        if T < need:
            raise CTCLengthError(
                f"{row['video']}: {T} frames but CTC needs at least {need} for {len(target)} glosses")
        video = torch.from_numpy(np.ascontiguousarray(clip)).permute(3, 0, 1, 2).float().div_(255.0)
        video = (video - self._mean) / self._std
        return {
            "video": video,  # 3 x T x H x W
            "target": torch.tensor(target, dtype=torch.long),
            "length": T,
            "fps_used": rate,
            "frame_indices": torch.from_numpy(idx),
            "video_id": row["video"],
            "signer": int(row["signer"]),
        }


@dataclass
class Collator:
    """Pads a list of items into one batch.

    pad_mode "fixed" pads to max_len (250, Sec VI.B.1.d) with dummy frames;
    "longest" pads to the longest clip in the batch. Either way
    ``padding_mask`` marks the dummy frames so the Transformer and CTC ignore
    them.
    """

    pad_mode: str = "fixed"
    max_len: int = 250
    pad_value: float = 0.0
    blank_index: int = 0

    def __call__(self, batch: Sequence[Dict]) -> Dict:
        if not batch:
            raise ValueError("Empty batch")
        lengths = torch.tensor([b["length"] for b in batch], dtype=torch.long)
        longest = int(lengths.max())
        if longest > self.max_len:
            raise ValueError(f"Clip of {longest} frames exceeds max_len {self.max_len}")
        if self.pad_mode == "fixed":
            T = self.max_len
        elif self.pad_mode == "longest":
            T = longest
        else:
            raise ValueError(f"Unknown pad_mode {self.pad_mode!r}")
        C, _, H, W = batch[0]["video"].shape
        videos = torch.full((len(batch), C, T, H, W), self.pad_value, dtype=batch[0]["video"].dtype)
        mask = torch.ones(len(batch), T, dtype=torch.bool)  # True = padding
        for i, b in enumerate(batch):
            v = b["video"]
            if v.shape[0] != C or v.shape[2:] != (H, W):
                raise ValueError(f"Inconsistent frame shape {tuple(v.shape)} in batch")
            videos[i, :, : v.shape[1]] = v
            mask[i, : v.shape[1]] = False
        targets = [b["target"] for b in batch]
        target_lengths = torch.tensor([len(t) for t in targets], dtype=torch.long)
        if (target_lengths == 0).any():
            raise ValueError("Empty target in batch")
        flat = torch.cat(targets)
        if (flat == self.blank_index).any():
            raise ValueError("Targets must not contain the CTC blank")
        for b, L in zip(batch, lengths.tolist()):
            need = ctc_min_input_length(b["target"].tolist())
            if L < need:
                raise CTCLengthError(f"{b['video_id']}: {L} frames < {need} needed by CTC")
        padded_targets = torch.full((len(batch), int(target_lengths.max())), self.blank_index, dtype=torch.long)
        for i, t in enumerate(targets):
            padded_targets[i, : len(t)] = t
        return {
            "videos": videos,  # B x 3 x T x H x W
            "padding_mask": mask,  # B x T, True on dummy frames
            "input_lengths": lengths,  # real frames per clip
            "targets": flat,  # concatenated, the 1-D form torch CTC accepts
            "padded_targets": padded_targets,  # B x S, blank-padded
            "target_lengths": target_lengths,
            "video_ids": [b["video_id"] for b in batch],
            "signers": torch.tensor([b["signer"] for b in batch], dtype=torch.long),
            "fps_used": torch.tensor([b["fps_used"] for b in batch], dtype=torch.float32),
        }


def worker_init_fn(worker_id: int) -> None:
    """Different but reproducible augmentation streams per DataLoader worker.
    The per-item seeding in __getitem__ already makes results independent of
    the number of workers; this only re-seeds global generators."""
    seed = torch.initial_seed() % 2**32
    np.random.seed(seed)
    import random

    random.seed(seed)
