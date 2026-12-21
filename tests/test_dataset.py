import numpy as np
import pandas as pd
import pytest
import torch

from signflow.config import SignFlowConfig
from signflow.data import frame_cache as fc
from signflow.data.dataset import Collator, CTCLengthError, SignVideoDataset
from signflow.data.glosses import Vocabulary


@pytest.fixture()
def cache(tmp_path):
    rows = []
    rng = np.random.default_rng(0)
    specs = [("a.mp4", 1, "train", "I HUNGRY", 100), ("b.mp4", 2, "train", "YOU FREE TODAY", 60),
             ("c.mp4", 3, "test", "I I HUNGRY", 50)]
    for name, signer, split, gloss, n in specs:
        frames = rng.integers(0, 255, (n, 112, 112, 3), dtype=np.uint8)
        fc.write_frames(tmp_path, name, frames, 25.0, {})
        rows.append({"video": name, "signer": signer, "split": split, "gloss": gloss, "usable": True})
    rows.append({"video": "x.mp4", "signer": 1, "split": "train", "gloss": "I", "usable": False})
    vocab = Vocabulary(["I", "HUNGRY", "YOU", "FREE", "TODAY"])
    return tmp_path, pd.DataFrame(rows), vocab


def test_cache_refuses_overwrite_and_checks_owner(tmp_path):
    f = np.zeros((2, 112, 112, 3), np.uint8)
    fc.write_frames(tmp_path, "v.mp4", f, 25.0, {})
    with pytest.raises(FileExistsError):
        fc.write_frames(tmp_path, "v.mp4", f, 25.0, {})
    frames, fps = fc.read_frames(tmp_path, "v.mp4")
    assert frames.shape == (2, 112, 112, 3) and fps == 25.0
    with pytest.raises(ValueError):
        fc.write_frames(tmp_path, "w.mp4", f.astype(np.float32), 25.0, {})


def test_train_item_shapes_and_sampling(cache):
    root, m, vocab = cache
    ds = SignVideoDataset(m, "train", vocab, root, SignFlowConfig(), mode="train", seed=1)
    assert len(ds) == 2  # unusable row dropped
    item = ds[0]
    T = item["length"]
    assert item["video"].shape == (3, T, 112, 112) and item["video"].dtype == torch.float32
    assert 5 <= item["fps_used"] <= 8
    assert T == len(item["frame_indices"]) and 100 * 5 / 25 - 1 <= T <= 100 * 8 / 25 + 1
    assert item["target"].tolist() == vocab.encode(["I", "HUNGRY"])
    # same epoch -> same sample; new epoch -> new sample
    again = ds[0]
    assert torch.equal(item["frame_indices"], again["frame_indices"]) and torch.equal(item["video"], again["video"])
    ds.set_epoch(1)
    assert not torch.equal(ds[0]["frame_indices"], item["frame_indices"])


def test_eval_item_is_6fps_and_unaugmented(cache):
    root, m, vocab = cache
    ds = SignVideoDataset(m, "test", vocab, root, SignFlowConfig(), mode="eval")
    assert ds.augmenter is None
    item = ds[0]
    assert item["length"] == 12 and item["fps_used"] == 6.0  # 50 frames at 25 fps -> 2 s


def test_collate_fixed_and_longest(cache):
    root, m, vocab = cache
    cfg = SignFlowConfig()
    ds = SignVideoDataset(m, "train", vocab, root, cfg, mode="train")
    batch = [ds[0], ds[1]]
    out = Collator("fixed", 250)(batch)
    assert out["videos"].shape == (2, 3, 250, 112, 112)
    assert out["padding_mask"].shape == (2, 250)
    for i, b in enumerate(batch):
        L = b["length"]
        assert out["input_lengths"][i] == L
        assert not out["padding_mask"][i, :L].any() and out["padding_mask"][i, L:].all()
        assert (out["videos"][i, :, L:] == 0).all()
    assert out["targets"].tolist() == batch[0]["target"].tolist() + batch[1]["target"].tolist()
    assert out["target_lengths"].tolist() == [2, 3]
    short = Collator("longest", 250)(batch)
    assert short["videos"].shape[2] == max(b["length"] for b in batch)
    # torch CTC accepts the batch as produced
    T = out["videos"].shape[2]
    logp = torch.randn(T, 2, len(vocab)).log_softmax(-1)
    loss = torch.nn.functional.ctc_loss(logp, out["targets"], out["input_lengths"], out["target_lengths"],
                                        blank=0, zero_infinity=False)
    assert torch.isfinite(loss)


def test_collate_rejects_too_long_and_ctc_infeasible(cache):
    root, m, vocab = cache
    ds = SignVideoDataset(m, "train", vocab, root, SignFlowConfig(), mode="train")
    with pytest.raises(ValueError):
        Collator("fixed", 5)([ds[0]])
    item = ds[0]
    item["video"] = item["video"][:, :1]
    item["length"] = 1
    with pytest.raises(CTCLengthError):
        Collator("longest", 250)([item])


def test_unknown_gloss_fails_at_startup(cache):
    root, m, vocab = cache
    m = m.copy()
    m.loc[0, "gloss"] = "I UNKNOWN"
    with pytest.raises(KeyError):
        SignVideoDataset(m, "train", vocab, root, SignFlowConfig())
