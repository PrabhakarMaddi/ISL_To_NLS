"""Phase 7 script: tune writes a decode.json; test refuses a second run."""
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_test_step_refuses_second_run(tmp_path):
    run = tmp_path / "decode_x"
    run.mkdir()
    (run / "decode.json").write_text(json.dumps({"checkpoint": "none", "beam_size": 2, "alpha": 0.0}))
    (run / "test_results.json").write_text("{}")
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "phase7_decode_eval.py"), "test",
                        "--run", str(run), "--manifest", "m", "--pose-cache", "p", "--eval-indices", "i"],
                       capture_output=True, text=True)
    assert r.returncode != 0
    assert "evaluated only once" in r.stderr


def test_grid_matches_paper_ranges():
    sys.path.insert(0, str(ROOT / "scripts"))
    import phase7_decode_eval as p7
    assert p7.BEAMS == list(range(1, 11))
    assert p7.ALPHAS[0] == 0 and p7.ALPHAS[-1] == 2
