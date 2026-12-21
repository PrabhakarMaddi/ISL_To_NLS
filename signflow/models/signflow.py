"""The full SignFlow network used for training and prediction (Sec V.C p.5,
Fig 6 p.8).

Plain-language summary
----------------------
video frames -> MC3_18 (one 512-value vector per frame) -> linear layer ->
Transformer encoder -> per-frame gloss scores -> CTC.

Pose is NOT an input here. In the paper, pose is used only to pretrain the
Transformer (Sec V.B, Fig 4). The pretrained encoder layers are then copied
into this model and fine-tuned on RGB features (Sec V.B: "the saved
checkpoint corresponds to a pre-trained transformer model that is
subsequently used for fine-tuning the proposed model"). At prediction time
the model needs only the video (Fig 6).
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional

import torch
from torch import nn

from ..config import SignFlowConfig
from .rgb import FEATURE_DIM, RGBEncoder
from .transformer import SignTransformer

# Settings that must match between the pose-pretrained Transformer and this
# model for the encoder weights to be reusable.
_SHAPE_KEYS = ("d_model", "num_layers", "num_heads", "dim_feedforward", "norm_first")


class SignFlow(nn.Module):
    def __init__(self, num_classes: int, cfg: SignFlowConfig):
        super().__init__()
        self.cfg = cfg
        self.rgb = RGBEncoder(cfg.rgb)
        self.seq = SignTransformer(FEATURE_DIM, num_classes, cfg.transformer,
                                   max_len=cfg.sampling.max_sequence_length)

    def forward(self, videos: torch.Tensor, padding_mask: torch.Tensor,
                input_lengths: torch.Tensor) -> torch.Tensor:
        """videos B x 3 x T x H x W -> logits B x T x num_classes."""
        feats = self.rgb.encode_batch(videos, input_lengths)
        return self.seq(feats, padding_mask)

    def cnn_parameters(self):
        return self.rgb.parameters()

    def sequence_parameters(self):
        return self.seq.parameters()

    def load_pose_pretrained(self, path: Path, vocab_itos, load_head: bool = True) -> Dict[str, int]:
        """Copy the Phase 4 Transformer encoder (and, if the vocabularies are
        the same, its output layer) into this model. The pose input layer is
        not copied: its input size (455) differs from the CNN's (512).

        Returns how many tensors were copied, per part."""
        ck = torch.load(Path(path), map_location="cpu", weights_only=False)
        pre_t = ck["config"]["transformer"]
        mine = self.cfg.transformer
        diff = {k: (pre_t[k], getattr(mine, k)) for k in _SHAPE_KEYS if pre_t[k] != getattr(mine, k)}
        if diff:
            raise ValueError(f"Pose checkpoint {path} has a different Transformer shape: {diff}")
        state = ck["model"]
        enc = {k[len("encoder."):]: v for k, v in state.items() if k.startswith("encoder.")}
        if not enc:
            raise ValueError(f"No encoder weights in {path}")
        self.seq.encoder.load_state_dict(enc, strict=True)
        copied = {"encoder": len(enc), "head": 0}
        if load_head:
            if list(ck["vocab"]) != list(vocab_itos):
                raise ValueError("Pose checkpoint vocabulary differs; set load_pretrained_head False")
            head = {k[len("classifier."):]: v for k, v in state.items() if k.startswith("classifier.")}
            self.seq.classifier.load_state_dict(head, strict=True)
            copied["head"] = len(head)
        return copied
