import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import phase2_cache_frames as p2  # noqa: E402

from signflow.data import frame_cache as fc  # noqa: E402
from signflow.preprocess import alignment as al  # noqa: E402


class _FakeDetector:
    def __init__(self, *a, **k):
        pass

    def __call__(self, frame):
        h, w = frame.shape[:2]
        return al.EarObservation(w / 2, h / 3, w / 8)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        pass


def _manifest(corpus: Path, tmp: Path) -> Path:
    vids = sorted((corpus / "Videos_Sentence_Level").rglob("*.mp4"))
    rows = [{"video": str(v.relative_to(corpus)).replace("\\", "/"), "signer": i % 3 + 1,
             "split": "train", "gloss": "I HUNGRY", "usable": i != 0} for i, v in enumerate(vids)]
    path = tmp / "manifest.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def test_cache_end_to_end_resume_and_no_overwrite(fake_corpus, tmp_path, monkeypatch):
    monkeypatch.setattr(p2.al, "EarDetector", _FakeDetector)
    monkeypatch.setattr(p2.al, "ensure_pose_model", lambda cfg, root=None: Path("unused"))
    man = _manifest(fake_corpus, tmp_path)
    out_root = tmp_path / "out"
    rc = p2.main(["--dataset-root", str(fake_corpus), "--manifest", str(man), "--output-root", str(out_root),
                  "--limit", "3"])
    assert rc == 3  # work remains
    cache = next(out_root.iterdir())
    first = {p.name: p.stat().st_mtime_ns for p in (cache / "frames").iterdir()}
    assert len(first) == 3
    rc = p2.main(["--dataset-root", str(fake_corpus), "--manifest", str(man), "--resume", str(cache)])
    assert rc == 0
    idx = pd.read_csv(cache / "index.csv")
    assert len(idx) == 8 and (idx["status"] == "ok").all()  # 9 videos, 1 unusable
    for name, mt in first.items():  # earlier entries untouched
        assert (cache / "frames" / name).stat().st_mtime_ns == mt
    frames, fps = fc.read_frames(cache, idx["video"][0])
    assert frames.shape[1:] == (112, 112, 3) and fps == 25.0 and len(frames) == 30
    assert (cache / "cache_report.md").exists() and any((cache / "previews").iterdir())
    # a fresh run makes a new folder instead of touching the old one
    p2.main(["--dataset-root", str(fake_corpus), "--manifest", str(man), "--output-root", str(out_root),
             "--limit", "1"])
    assert len(list(out_root.iterdir())) == 2


def test_refuses_dataset_folder_and_changed_config(fake_corpus, tmp_path, monkeypatch):
    monkeypatch.setattr(p2.al, "EarDetector", _FakeDetector)
    monkeypatch.setattr(p2.al, "ensure_pose_model", lambda cfg, root=None: Path("unused"))
    man = _manifest(fake_corpus, tmp_path)
    import pytest

    with pytest.raises(SystemExit):
        p2.main(["--dataset-root", str(fake_corpus), "--manifest", str(man),
                 "--output-root", str(fake_corpus / "cache")])
    out_root = tmp_path / "out"
    p2.main(["--dataset-root", str(fake_corpus), "--manifest", str(man), "--output-root", str(out_root),
             "--limit", "1"])
    cache = next(out_root.iterdir())
    cfg = tmp_path / "c.json"
    cfg.write_text(json.dumps({"alignment": {"target_y_frac": 0.4}}))
    with pytest.raises(SystemExit):
        p2.main(["--dataset-root", str(fake_corpus), "--manifest", str(man), "--resume", str(cache),
                 "--config-json", str(cfg)])
