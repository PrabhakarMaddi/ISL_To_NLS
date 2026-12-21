import json

import numpy as np
import pandas as pd
import pytest
import torch

from signflow.config import SignFlowConfig, TransformerConfig
from signflow.data import frame_cache as fc
from signflow.data.glosses import Vocabulary
from signflow.data.pose_dataset import PoseCollator, PoseSequenceDataset
from signflow.eval.decode import ctc_greedy_decode
from signflow.eval.metrics import corpus_wer, detection_rate, edit_ops
from signflow.models.transformer import SignTransformer
from signflow.pose.features import Landmarks
from signflow.pose.store import save_landmarks
from signflow.train.pose_pretrain import train


def test_wer_and_detection_rate():
    assert edit_ops("a b c".split(), "a x c d".split()) == (1, 0, 1)
    w = corpus_wer([["I", "HUNGRY"], ["YOU", "FREE", "TODAY"]], [["I"], ["TODAY", "FREE", "YOU"]])
    assert w["ref_words"] == 5 and w["wer"] == pytest.approx(3 / 5)
    # order is ignored by the detection rate (eq. 3)
    assert detection_rate([["YOU", "FREE", "TODAY"]], [["TODAY", "FREE", "YOU"]]) == 1.0
    assert detection_rate([["I", "I"]], [["I"]]) == 0.5


def test_greedy_decode_merges_repeats_and_drops_blank():
    seq = [0, 2, 2, 0, 2, 3, 3, 0, 1]
    lp = torch.full((1, len(seq), 4), -10.0)
    lp[0, torch.arange(len(seq)), torch.tensor(seq)] = 0
    assert ctc_greedy_decode(lp, torch.tensor([len(seq)])) == [[2, 2, 3, 1]]
    assert ctc_greedy_decode(lp, torch.tensor([3])) == [[2]]


def test_transformer_shapes_and_padding_invariance():
    cfg = TransformerConfig(d_model=32, num_layers=2, num_heads=4, dim_feedforward=64)
    m = SignTransformer(455, 10, cfg, max_len=250).eval()
    x = torch.randn(2, 20, 455)
    mask = torch.zeros(2, 20, dtype=torch.bool)
    mask[1, 12:] = True
    out = m(x, mask)
    assert out.shape == (2, 20, 10)
    longer = torch.cat([x, torch.zeros(2, 30, 455)], 1)
    mask2 = torch.cat([mask, torch.ones(2, 30, dtype=torch.bool)], 1)
    torch.testing.assert_close(m(longer, mask2)[:, :12], out[:, :12], atol=1e-4, rtol=1e-4)
    # The paper's size (Table 3) can still be built from the config.
    paper = TransformerConfig(d_model=512, num_layers=8, num_heads=8, dim_feedforward=2048)
    full = SignTransformer(455, 169, paper)
    assert len(full.encoder.layers) == 8 and full.encoder.layers[0].self_attn.num_heads == 8
    assert not full.encoder.layers[0].norm_first
    small = SignTransformer(455, 169, TransformerConfig())  # project default (Phase 4 decision)
    assert len(small.encoder.layers) == 2 and small.encoder.layers[0].self_attn.embed_dim == 128
    none = SignTransformer(455, 10, TransformerConfig(d_model=32, num_layers=1, num_heads=4,
                                                      positional_encoding="none"))
    assert none.pos is None


@pytest.fixture()
def pose_setup(tmp_path):
    rng = np.random.default_rng(0)
    vocab = Vocabulary(["I", "HUNGRY", "YOU", "FREE", "TODAY"])
    rows = []
    for k in range(10):
        video = f"v{k}.mp4"
        T = 50 + 5 * k
        lm = Landmarks(rng.random((T, 33, 4)).astype(np.float32), rng.random((T, 21, 3)).astype(np.float32),
                       rng.random((T, 21, 3)).astype(np.float32))
        lm.left[5:9] = np.nan
        save_landmarks(tmp_path / "pose", video, lm, np.zeros((T, 455), np.float32))
        fc.write_frames(tmp_path / "frames", video, rng.integers(0, 255, (T, 112, 112, 3), dtype=np.uint8), 25.0, {})
        rows.append({"video": video, "signer": k % 3, "split": "dev" if k >= 7 else "train", "usable": True,
                     "fps": 25.0, "gloss": "I HUNGRY" if k % 2 else "YOU FREE TODAY"})
    return tmp_path, pd.DataFrame(rows), vocab


def test_pose_dataset_and_collate(pose_setup):
    root, m, vocab = pose_setup
    cfg = SignFlowConfig()
    ds = PoseSequenceDataset(m, "train", vocab, root / "pose", cfg, "train", seed=1)
    item = ds[0]
    assert item["x"].shape == (item["length"], 455) and torch.isfinite(item["x"]).all()
    assert ds.feature_dim == 455
    ev = PoseSequenceDataset(m, "dev", vocab, root / "pose", cfg, "eval", frame_cache=root / "frames")
    assert ev[0]["length"] == round(85 * 6 / 25) and not ev[0]["mirrored"]
    b = PoseCollator("fixed", 250)([ds[0], ds[1]])
    assert b["x"].shape == (2, 250, 455) and b["padding_mask"][0, item["length"]:].all()
    with pytest.raises(ValueError):
        PoseSequenceDataset(m, "dev", vocab, root / "pose", cfg, "eval")  # needs the frame cache


def test_training_loop_runs_and_learns(pose_setup, tmp_path):
    root, m, vocab = pose_setup
    cfg = SignFlowConfig()
    cfg.transformer = TransformerConfig(d_model=32, num_layers=2, num_heads=4, dim_feedforward=64)
    cfg.loader.pad_mode = "longest"
    run = tmp_path / "run"
    run.mkdir()
    s = train(cfg, m, vocab, root / "pose", root / "frames", run, "cpu", max_epochs=3, log=lambda *_: None)
    assert s["epochs_run"] == 3 and s["train_videos"] == 7 and s["dev_videos"] == 3
    log = pd.read_csv(run / "log.csv")
    assert len(log) == 3 and np.isfinite(log["train_loss"]).all()
    assert log["train_loss"].iloc[-1] < log["train_loss"].iloc[0]
    assert any((run / "checkpoints").iterdir())
    ck = torch.load(next((run / "checkpoints").iterdir()), weights_only=False)
    assert ck["feature_dim"] == 455 and ck["vocab"] == vocab.itos
    assert json.loads((run / "dev_predictions_best.json").read_text())
    # The best checkpoint is picked by dev WER, ties broken by dev loss.
    best = min(range(3), key=lambda e: (log["dev_wer"].iloc[e], log["dev_loss"].iloc[e]))
    assert s["checkpoint_metric"] == "dev_wer" and s["best_epoch"] == best
    assert (run / "checkpoints" / f"best_epoch{best:03d}.pt").exists()


def test_precomputed_eval_indices_match_frame_cache(pose_setup):
    from signflow.data.pose_dataset import inference_indices_for

    root, m, vocab = pose_setup
    cfg = SignFlowConfig()
    idx = {v: inference_indices_for(root / "frames", v, cfg).tolist() for v in m["video"]}
    a = PoseSequenceDataset(m, "dev", vocab, root / "pose", cfg, "eval", frame_cache=root / "frames")
    b = PoseSequenceDataset(m, "dev", vocab, root / "pose", cfg, "eval", eval_indices=idx)
    for i in range(len(a)):
        torch.testing.assert_close(a[i]["x"], b[i]["x"])
