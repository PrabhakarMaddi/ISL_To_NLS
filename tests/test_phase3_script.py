import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import phase2_cache_frames as p2  # noqa: E402
import phase3_extract_pose as p3  # noqa: E402

from signflow.pose.features import Landmarks  # noqa: E402
from tests.test_phase2_script import _FakeDetector, _manifest  # noqa: E402


class _FakeHolistic:
    def __init__(self, model_path, cfg):
        pass

    def run(self, frames, fps):
        frames = list(frames)
        T = len(frames)
        assert frames[0].shape == (720, 960, 3)  # runs on the aligned canvas
        rng = np.random.default_rng(T)
        left = rng.random((T, 21, 3)).astype(np.float32)
        left[T // 3: T // 2] = np.nan  # a gap to interpolate
        return Landmarks(rng.random((T, 33, 4)).astype(np.float32), left,
                         np.full((T, 21, 3), np.nan, np.float32))


@pytest.fixture()
def frame_cache(fake_corpus, tmp_path, monkeypatch):
    monkeypatch.setattr(p2.al, "EarDetector", _FakeDetector)
    monkeypatch.setattr(p2.al, "ensure_pose_model", lambda cfg, root=None: Path("unused"))
    man = _manifest(fake_corpus, tmp_path)
    assert p2.main(["--dataset-root", str(fake_corpus), "--manifest", str(man),
                    "--output-root", str(tmp_path / "p2")]) == 0
    return next((tmp_path / "p2").iterdir())


def test_extract_end_to_end(fake_corpus, frame_cache, tmp_path, monkeypatch):
    monkeypatch.setattr(p3.px, "HolisticExtractor", _FakeHolistic)
    monkeypatch.setattr(p3.px, "ensure_holistic_model", lambda cfg, root=None: Path("unused"))
    out_root = tmp_path / "p3"
    args = ["--dataset-root", str(fake_corpus), "--frame-cache", str(frame_cache)]
    assert p3.main(args + ["--output-root", str(out_root), "--limit", "2"]) == 3
    out = next(out_root.iterdir())
    first = {p.name: p.stat().st_mtime_ns for p in (out / "landmarks").iterdir()}
    assert p3.main(args + ["--resume", str(out)]) == 0
    idx = pd.read_csv(out / "index.csv")
    assert len(idx) == 8 and (idx["feature_dim"] == 455).all()
    assert (idx["right_detected"] == 0).all() and (idx["left_detected"] < 1).all()
    for name, mt in first.items():
        assert (out / "landmarks" / name).stat().st_mtime_ns == mt
    lm, feats = p3.load_landmarks(out, idx["video"][0])
    assert feats.shape == (lm.num_frames, 455) and np.isfinite(feats).all()
    assert np.isnan(lm.left).any()  # raw landmarks keep the gaps; features are filled
    assert (out / "pose_report.md").exists() and any((out / "previews").iterdir())


def test_refuses_changed_config(fake_corpus, frame_cache, tmp_path, monkeypatch):
    import json

    monkeypatch.setattr(p3.px, "HolisticExtractor", _FakeHolistic)
    monkeypatch.setattr(p3.px, "ensure_holistic_model", lambda cfg, root=None: Path("unused"))
    args = ["--dataset-root", str(fake_corpus), "--frame-cache", str(frame_cache)]
    p3.main(args + ["--output-root", str(tmp_path / "p3"), "--limit", "1"])
    out = next((tmp_path / "p3").iterdir())
    c = tmp_path / "c.json"
    c.write_text(json.dumps({"pose": {"interpolation_order": 1}}))
    with pytest.raises(SystemExit):
        p3.main(args + ["--resume", str(out), "--config-json", str(c)])
