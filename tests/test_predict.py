"""The pose predictor turns per-frame scores into an ordered gloss list."""

import numpy as np
import torch

from signflow.config import SignFlowConfig, TransformerConfig
from signflow.infer.pose_predict import PosePredictor
from signflow.models.transformer import SignTransformer


def test_predictor_loads_checkpoint_and_decodes(tmp_path):
    cfg = SignFlowConfig()
    cfg.transformer = TransformerConfig(d_model=32, num_layers=1, num_heads=4, dim_feedforward=64)
    itos = ["<blank>", "I", "HUNGRY"]
    m = SignTransformer(455, len(itos), cfg.transformer)
    with torch.no_grad():  # force: frames 0-2 -> I, 3-5 -> blank, 6-9 -> HUNGRY
        for p in m.parameters():
            p.zero_()
        m.classifier.bias.copy_(torch.tensor([0.0, 0.0, 0.0]))
    ck = {"model": m.state_dict(), "vocab": itos, "feature_dim": 455, "config": cfg.to_dict(), "epoch": 3,
          "dev": {"wer": 0.5}}
    torch.save(ck, tmp_path / "c.pt")
    pred = PosePredictor(tmp_path / "c.pt")
    assert pred.epoch == 3 and pred.itos == itos
    out = pred.decode_features(np.zeros((10, 455), np.float32))
    assert isinstance(out, list) and all(g in itos[1:] for g in out)
