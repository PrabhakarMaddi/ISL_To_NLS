"""Phase 6: SignFlow model, pose-pretrained initialisation, training loop
with resume. Random CNN weights (no download) and a tiny synthetic cache."""

import json

import numpy as np
import pandas as pd
import pytest
import torch

from signflow.config import SignFlowConfig, TransformerConfig
from signflow.data import frame_cache as fc
from signflow.data.glosses import Vocabulary
from signflow.models.signflow import SignFlow
from signflow.train.end_to_end import train

VOCAB = Vocabulary(["I", "HUNGRY", "YOU", "FREE", "TODAY"])


def _cfg():
    cfg = SignFlowConfig()
    cfg.rgb.weights = "none"
    cfg.transformer = TransformerConfig(d_model=32, num_layers=2, num_heads=4, dim_feedforward=64)
    cfg.loader.pad_mode = "longest"
    cfg.augment.enabled = False
    cfg.end_to_end.cnn_frozen_epochs = 0
    return cfg


def _pose_ckpt(path, cfg, vocab=VOCAB, **tf):
    t = TransformerConfig(**{**cfg.transformer.__dict__, **tf})
    from signflow.models.transformer import SignTransformer
    m = SignTransformer(455, len(vocab), t)
    c = SignFlowConfig()
    c.transformer = t
    torch.save({"model": m.state_dict(), "vocab": vocab.itos, "config": c.to_dict()}, path)
    return m


def test_forward_shape():
    cfg = _cfg()
    m = SignFlow(len(VOCAB), cfg).eval()
    v = torch.randn(2, 3, 9, 112, 112)
    mask = torch.zeros(2, 9, dtype=torch.bool)
    mask[1, 6:] = True
    with torch.no_grad():
        out = m(v, mask, torch.tensor([9, 6]))
    assert out.shape == (2, 9, len(VOCAB))


def test_pose_pretrained_encoder_and_head_are_copied(tmp_path):
    cfg = _cfg()
    src = _pose_ckpt(tmp_path / "p.pt", cfg)
    m = SignFlow(len(VOCAB), cfg)
    copied = m.load_pose_pretrained(tmp_path / "p.pt", VOCAB.itos)
    assert copied["encoder"] > 0 and copied["head"] == 2
    for k, v in src.encoder.state_dict().items():
        torch.testing.assert_close(m.seq.encoder.state_dict()[k], v)
    torch.testing.assert_close(m.seq.classifier.weight, src.classifier.weight)
    assert m.seq.input_proj.weight.shape[1] == 512  # CNN input, not the 455 pose values


def test_pose_checkpoint_mismatch_is_refused(tmp_path):
    cfg = _cfg()
    _pose_ckpt(tmp_path / "wide.pt", cfg, d_model=64, dim_feedforward=128)
    with pytest.raises(ValueError, match="different Transformer shape"):
        SignFlow(len(VOCAB), cfg).load_pose_pretrained(tmp_path / "wide.pt", VOCAB.itos)
    other = Vocabulary(["A", "B", "C", "D", "E"])
    _pose_ckpt(tmp_path / "voc.pt", cfg, vocab=other)
    with pytest.raises(ValueError, match="vocabulary"):
        SignFlow(len(VOCAB), cfg).load_pose_pretrained(tmp_path / "voc.pt", VOCAB.itos)


@pytest.fixture()
def tiny_cache(tmp_path):
    rng = np.random.default_rng(0)
    rows = []
    for i, (split, gloss) in enumerate([("train", "I HUNGRY"), ("train", "YOU FREE"), ("dev", "I HUNGRY")]):
        name = f"v{i}.mp4"
        fc.write_frames(tmp_path / "frames", name, rng.integers(0, 255, (40, 112, 112, 3), dtype=np.uint8), 25.0, {})
        rows.append({"video": name, "signer": i + 1, "split": split, "gloss": gloss, "usable": True})
    return tmp_path, pd.DataFrame(rows)


def test_training_runs_and_resumes(tiny_cache, tmp_path):
    root, m = tiny_cache
    cfg = _cfg()
    _pose_ckpt(root / "p.pt", cfg)
    cfg.end_to_end.pose_checkpoint = str(root / "p.pt")
    run = tmp_path / "run"
    run.mkdir()
    quiet = lambda *_: None
    s = train(cfg, m, VOCAB, root / "frames", run, "cpu", max_epochs=1, num_workers=0, log=quiet)
    assert s["epochs_run"] == 1 and (run / "state_latest.pt").exists()
    assert (run / "checkpoints" / "best_epoch000.pt").exists()
    s = train(cfg, m, VOCAB, root / "frames", run, "cpu", max_epochs=2, resume=True, num_workers=0, log=quiet)
    log = pd.read_csv(run / "log.csv")
    assert s["epochs_run"] == 2 and log["epoch"].tolist() == [0, 1]
    assert np.isfinite(log["train_loss"]).all() and log["lr_cnn"].iloc[0] == cfg.rgb.learning_rate
    assert json.loads((run / "summary.json").read_text())["pose_checkpoint"] == str(root / "p.pt")


def test_cnn_warm_up_freezes_weights_and_batchnorm(tiny_cache, tmp_path):
    from signflow.config import RGBConfig
    from signflow.models.rgb import RGBEncoder

    root, m = tiny_cache
    cfg = _cfg()
    start = RGBEncoder(RGBConfig(weights="none")).state_dict()
    torch.save({"rgb_encoder": start}, root / "cnn.pt")
    cfg.rgb.weights = str(root / "cnn.pt")
    cfg.end_to_end.cnn_frozen_epochs = 1
    run = tmp_path / "run"
    run.mkdir()
    msgs = []
    train(cfg, m, VOCAB, root / "frames", run, "cpu", max_epochs=1, num_workers=0, log=msgs.append)
    st = torch.load(run / "state_latest.pt", weights_only=False)["model"]
    for k, v in start.items():  # weights and BatchNorm running stats untouched
        torch.testing.assert_close(st["rgb." + k], v)
    assert any("frozen (warm-up)" in str(x) for x in msgs)
    assert pd.read_csv(run / "log.csv")["lr_cnn"].iloc[0] == 0.0
    train(cfg, m, VOCAB, root / "frames", run, "cpu", max_epochs=2, resume=True, num_workers=0, log=msgs.append)
    st = torch.load(run / "state_latest.pt", weights_only=False)["model"]
    assert not torch.equal(st["rgb.stem.0.weight"], start["stem.0.weight"])  # fine-tuned after warm-up
