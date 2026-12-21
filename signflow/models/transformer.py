"""The sequence part of SignFlow: input projection, optional positional
encoding, Transformer encoder, per-frame gloss scores for CTC
(Sec V.C, Sec VI.B.2, Fig 4, Fig 6). The paper uses 8 layers of width 512;
the project default is 2 layers of width 128 (see ``TransformerConfig``).

Plain-language summary
----------------------
Each sampled frame arrives as a feature vector (455 pose values here, 512
CNN values in Phase 6). A linear layer turns it into a d_model-wide vector, the
Transformer lets every frame look at every other frame of the clip, and a
final linear layer gives, for every frame, a score for each gloss plus the
CTC "blank". CTC then learns which frames belong to which gloss without
frame-level labels.
"""

from __future__ import annotations

import math
from typing import Optional

import torch
from torch import nn

from ..config import TransformerConfig


class SinusoidalPositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 1000):
        super().__init__()
        pos = torch.arange(max_len).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe = torch.zeros(max_len, d_model)
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[1] > self.pe.shape[0]:
            raise ValueError(f"Sequence of {x.shape[1]} exceeds positional table {self.pe.shape[0]}")
        return x + self.pe[: x.shape[1]].unsqueeze(0).to(x.dtype)


class SignTransformer(nn.Module):
    """input_dim -> d_model -> Transformer encoder -> num_classes (blank = 0).

    forward(x: B x T x input_dim, padding_mask: B x T, True = padding)
    returns logits B x T x num_classes.
    """

    def __init__(self, input_dim: int, num_classes: int, cfg: TransformerConfig, max_len: int = 1000):
        super().__init__()
        self.cfg = cfg
        self.input_proj = nn.Linear(input_dim, cfg.d_model)  # Fig 4 "Linear layer"
        if cfg.positional_encoding == "sinusoidal":
            self.pos = SinusoidalPositionalEncoding(cfg.d_model, max_len)
        elif cfg.positional_encoding == "none":
            self.pos = None
        else:
            raise ValueError(f"Unknown positional_encoding {cfg.positional_encoding!r}")
        self.dropout = nn.Dropout(cfg.dropout)  # "dropout ... across all layers and embeddings"
        layer = nn.TransformerEncoderLayer(cfg.d_model, cfg.num_heads, cfg.dim_feedforward, cfg.dropout,
                                           batch_first=True, norm_first=cfg.norm_first)
        self.encoder = nn.TransformerEncoder(layer, cfg.num_layers, enable_nested_tensor=False)
        self.classifier = nn.Linear(cfg.d_model, num_classes)
        if cfg.xavier_init:
            for p in self.parameters():
                if p.dim() > 1:
                    nn.init.xavier_uniform_(p)

    def encode(self, x: torch.Tensor, padding_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        h = self.input_proj(x)
        if self.pos is not None:
            h = self.pos(h)
        h = self.dropout(h)
        return self.encoder(h, src_key_padding_mask=padding_mask)

    def forward(self, x: torch.Tensor, padding_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        return self.classifier(self.encode(x, padding_mask))

    def encoder_state_dict(self) -> dict:
        """Weights reused when fine-tuning (Phase 6): the encoder layers and
        positional settings, not the pose-specific input layer or the head."""
        return {k: v for k, v in self.state_dict().items() if k.startswith("encoder.")}
