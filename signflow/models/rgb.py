"""The RGB part of SignFlow: MC3_18 turns sampled frames into one 512-value
feature vector per frame (Sec V.A p.4, Sec V.C p.5, Fig 2, Fig 6).

Plain-language summary
----------------------
MC3_18 is a video CNN. Its first two stages use 3D convolutions, which look
at a few neighbouring frames together (short motion). The last three stages
use 2D convolutions on each frame. We remove its action-classification head
and average each frame's 7 x 7 feature map, so T frames in give T vectors of
512 values out. The Transformer then reads that sequence.

MC3_18 does not shrink the time axis (checked by ``tests/test_mc3_shape.py``),
so the per-frame vectors line up with the per-frame pose features.

Starting weights
----------------
The paper starts from weights "pre-trained on an action recognition dataset"
(Sec V.A) and then pretrains on isolated signs. ISL-CSLRT has no isolated
signs, so by default we use torchvision's Kinetics-400 weights and let
Phase 6 fine-tune them (``RGBConfig``).

Padding
-------
The 3D stages look up to 5 frames to each side, so dummy frames after a
clip would change the features of its last real frames, and the result
would depend on how much padding a batch has. ``encode_batch`` therefore
runs the CNN on each clip's real frames only and pads the features
afterwards. The features are then the same whether a batch is padded to
250 frames (the paper, Sec VI.B.1.d) or to its longest clip
(``tests/test_rgb_encoder.py``).
"""

from __future__ import annotations

from pathlib import Path

import torch
from torch import nn

from ..config import RGBConfig

FEATURE_DIM = 512


def _build_backbone(cfg: RGBConfig) -> nn.Module:
    from torchvision.models.video import MC3_18_Weights, mc3_18

    if cfg.backbone != "mc3_18":
        raise ValueError(f"Unsupported backbone {cfg.backbone!r}; only mc3_18 is implemented (Sec V.A).")
    if cfg.weights == "kinetics400":
        return mc3_18(weights=MC3_18_Weights.KINETICS400_V1)
    if cfg.weights == "none":
        return mc3_18(weights=None)
    path = Path(cfg.weights)
    if not path.is_file():
        raise FileNotFoundError(f"RGB encoder weights not found: {path}")
    model = mc3_18(weights=None)
    state = torch.load(path, map_location="cpu", weights_only=True)
    state = state.get("rgb_encoder", state)
    missing, unexpected = model.load_state_dict(state, strict=False)
    # Only the classifier head may be missing or extra.
    bad = [k for k in list(missing) + list(unexpected) if not k.startswith("fc.")]
    if bad:
        raise ValueError(f"Weights file {path} does not match mc3_18: {bad[:5]}")
    return model


class RGBEncoder(nn.Module):
    """(B, 3, T, 112, 112) normalised frames -> (B, T, 512) features."""

    def __init__(self, cfg: RGBConfig):
        super().__init__()
        m = _build_backbone(cfg)
        self.stem, self.layer1, self.layer2, self.layer3, self.layer4 = (
            m.stem, m.layer1, m.layer2, m.layer3, m.layer4)
        self.set_frozen(cfg.freeze)

    def set_frozen(self, frozen: bool) -> None:
        """Freeze (no weight updates, BatchNorm statistics fixed) or unfreeze."""
        self.frozen = frozen
        for p in self.parameters():
            p.requires_grad_(not frozen)
        if frozen:
            super().train(False)

    def train(self, mode: bool = True):
        # A frozen encoder also keeps its BatchNorm statistics fixed.
        return super().train(mode and not self.frozen)

    def forward(self, video: torch.Tensor) -> torch.Tensor:
        if video.dim() != 5 or video.shape[1] != 3:
            raise ValueError(f"Expected (B, 3, T, H, W), got {tuple(video.shape)}")
        T = video.shape[2]
        h = self.stem(video)
        for layer in (self.layer1, self.layer2, self.layer3, self.layer4):
            h = layer(h)
        if h.shape[2] != T:
            raise RuntimeError(f"mc3_18 changed the time axis: {T} -> {h.shape[2]}")
        # "2D pooling is applied to the final layers" (Sec V.C): average over
        # height and width only, keeping one vector per frame.
        return h.mean(dim=(3, 4)).transpose(1, 2).contiguous()

    def encode_batch(self, video: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        """(B, 3, T, H, W) padded frames + real lengths -> (B, T, 512),
        computed clip by clip on the real frames; padded steps are zero."""
        B, _, T = video.shape[:3]
        out = video.new_zeros(B, T, FEATURE_DIM)
        for i, L in enumerate(lengths.tolist()):
            if not 0 < L <= T:
                raise ValueError(f"Clip {i}: length {L} outside 1..{T}")
            out[i, :L] = self(video[i : i + 1, :, :L])[0]
        return out
