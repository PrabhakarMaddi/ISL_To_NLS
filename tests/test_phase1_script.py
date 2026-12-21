import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import phase1_audit  # noqa: E402


def test_end_to_end(fake_corpus, tmp_path):
    cfgjson = tmp_path / "c.json"
    cfgjson.write_text(json.dumps({"dataset": {"num_signers": 3},
                                   "split": {"train_signers": [1], "dev_signers": [3], "test_signers": [2]}}))
    out_root = tmp_path / "out"
    rc = phase1_audit.main(["--dataset-root", str(fake_corpus), "--output-root", str(out_root),
                            "--cache-dir", str(tmp_path / "cache"), "--workers", "1",
                            "--config-json", str(cfgjson)])
    assert rc == 0
    run = next(out_root.iterdir())
    m = pd.read_csv(run / "manifest.csv")
    assert len(m) == 9 and m["usable"].all()
    assert set(m["split"]) == {"train", "dev", "test"}
    assert m.groupby("signer")["split"].nunique().max() == 1
    assert (m[m.sentence == "do not worry"]["gloss"] == "DO NOT WORRY").all()
    for name in ("vocab.json", "gloss_changes_DRAFT.csv", "audit_report.md", "inventory_summary.json",
                 "splits/default.csv", "splits/loso_fold_0.csv", "folder_identity_check.csv"):
        assert (run / name).exists(), name
    # a second run never overwrites the first
    phase1_audit.main(["--dataset-root", str(fake_corpus), "--output-root", str(out_root),
                       "--cache-dir", str(tmp_path / "cache"), "--workers", "1", "--config-json", str(cfgjson)])
    assert len(list(out_root.iterdir())) == 2


def test_refuses_cache_inside_dataset(fake_corpus):
    import pytest
    with pytest.raises(SystemExit):
        phase1_audit.main(["--dataset-root", str(fake_corpus), "--cache-dir", str(fake_corpus / "cache"),
                           "--signatures-only"])
