"""Phase 7: choose the CTC beam search settings on the dev signer, then
evaluate ONCE on the held-back test signer (paper Sec VI.B.2).

Step 1, tune (dev only; the test set is not touched):
    python scripts/phase7_decode_eval.py tune --checkpoint <phase4 best_epochNNN.pt> \
        --manifest <phase1 manifest.csv> --pose-cache <phase3 folder> \
        --eval-indices <phase2 inference_indices.json>
  Tries beam sizes 1-10 and length-penalty alpha 0-2 (step 0.25), as in the
  paper, and keeps the setting with the lowest dev WER (ties: greedy-like
  settings first, i.e. smaller beam, then smaller alpha). Writes a NEW folder
  outputs/phase7/decode_<time>/ with dev_grid.csv and decode.json.

Step 2, test (once):
    python scripts/phase7_decode_eval.py test --run outputs/phase7/decode_<time> \
        --manifest ... --pose-cache ... --eval-indices ...
  Uses the checkpoint and setting stored in decode.json, reports greedy and
  beam search results on the test signer and writes test_results.json and
  test_predictions.csv into that folder. Refuses to run a second time.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from signflow.eval.metrics import corpus_wer, detection_rate  # noqa: E402
from signflow.infer.pose_predict import PosePredictor  # noqa: E402
from signflow.pose.features import compute_features, fill_missing  # noqa: E402
from signflow.pose.store import load_landmarks  # noqa: E402

BEAMS = list(range(1, 11))
ALPHAS = [round(0.25 * i, 2) for i in range(9)]  # 0 .. 2


def split_log_probs(pred: PosePredictor, manifest: Path, split: str, pose_cache: Path,
                    eval_indices: Path):
    m = pd.read_csv(manifest)
    m = m[(m["split"] == split) & (m["usable"] == True)]  # noqa: E712
    indices = json.loads(eval_indices.read_text())["indices"]
    vids, refs, lps = [], [], []
    for video, gloss in zip(m["video"], m["gloss"]):
        lm, _ = load_landmarks(pose_cache, video)
        feats = compute_features(fill_missing(lm, pred.cfg.pose), pred.cfg.pose, interpolate=False)
        lps.append(pred.log_probs(feats[np.asarray(indices[video])]))
        vids.append(video)
        refs.append(gloss.split())
    return vids, refs, lps


def score(pred: PosePredictor, refs, lps, beam, alpha):
    pred.set_decoder(beam, alpha)
    hyps = [pred.decode_log_probs(lp) for lp in lps]
    w = corpus_wer(refs, hyps)
    return hyps, {"wer": w["wer"], "sub": w.get("sub"), "del": w.get("del"), "ins": w.get("ins"),
                  "detection_rate": detection_rate(refs, hyps),
                  "sentence_correct": float(np.mean([r == h for r, h in zip(refs, hyps)]))}


def tune(a) -> int:
    pred = PosePredictor(a.checkpoint)
    vids, refs, lps = split_log_probs(pred, Path(a.manifest), "dev", Path(a.pose_cache), Path(a.eval_indices))
    _, greedy = score(pred, refs, lps, None, 0.0)
    print(f"dev ({len(vids)} videos) greedy: WER {greedy['wer']:.3f}  DR {greedy['detection_rate']:.3f}")
    rows = []
    for beam in BEAMS:
        for alpha in ALPHAS:
            _, r = score(pred, refs, lps, beam, alpha)
            rows.append({"beam": beam, "alpha": alpha, **r})
        best_b = min((x for x in rows if x["beam"] == beam), key=lambda x: x["wer"])
        print(f"  beam {beam:2d}: best WER {best_b['wer']:.3f} (alpha {best_b['alpha']})", flush=True)
    grid = pd.DataFrame(rows)
    best = grid.sort_values(["wer", "beam", "alpha"]).iloc[0]
    run = ROOT / "outputs" / "phase7" / f"decode_{time.strftime('%Y%m%d_%H%M%S')}"
    run.mkdir(parents=True, exist_ok=False)
    grid.to_csv(run / "dev_grid.csv", index=False)
    choice = {"checkpoint": str(Path(a.checkpoint).resolve()), "beam_size": int(best["beam"]),
              "alpha": float(best["alpha"]), "dev_videos": len(vids), "dev_greedy": greedy,
              "dev_beam": {k: (None if pd.isna(best[k]) else float(best[k]))
                           for k in ["wer", "sub", "del", "ins", "detection_rate", "sentence_correct"]},
              "length_penalty": "((5+|Y|)/6)^alpha, rank by log p / lp"}
    (run / "decode.json").write_text(json.dumps(choice, indent=1))
    print(f"\nChosen on dev: beam {choice['beam_size']}, alpha {choice['alpha']}: "
          f"WER {choice['dev_beam']['wer']:.3f} (greedy {greedy['wer']:.3f})\nSaved {run}")
    return 0


def test(a) -> int:
    run = Path(a.run)
    out = run / "test_results.json"
    if out.exists():
        raise SystemExit(f"{out} already exists: the test set is evaluated only once.")
    choice = json.loads((run / "decode.json").read_text())
    pred = PosePredictor(choice["checkpoint"])
    vids, refs, lps = split_log_probs(pred, Path(a.manifest), "test", Path(a.pose_cache), Path(a.eval_indices))
    g_hyps, greedy = score(pred, refs, lps, None, 0.0)
    b_hyps, beam = score(pred, refs, lps, choice["beam_size"], choice["alpha"])
    res = {"test_videos": len(vids), "beam_size": choice["beam_size"], "alpha": choice["alpha"],
           "greedy": greedy, "beam": beam, "checkpoint": choice["checkpoint"],
           "time": time.strftime("%Y-%m-%d %H:%M:%S")}
    out.write_text(json.dumps(res, indent=1))
    pd.DataFrame({"video": vids, "reference": [" ".join(r) for r in refs],
                  "greedy": [" ".join(h) for h in g_hyps], "beam": [" ".join(h) for h in b_hyps],
                  "beam_correct": [r == h for r, h in zip(refs, b_hyps)]}).to_csv(
        run / "test_predictions.csv", index=False)
    print(f"test ({len(vids)} videos) greedy: WER {greedy['wer']:.3f}  DR {greedy['detection_rate']:.3f}")
    print(f"test beam {choice['beam_size']} alpha {choice['alpha']}: WER {beam['wer']:.3f}  "
          f"DR {beam['detection_rate']:.3f}  whole sentence right {beam['sentence_correct']:.1%}")
    print(f"Saved {out}")
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("tune", "test"):
        s = sub.add_parser(name)
        s.add_argument("--manifest", required=True)
        s.add_argument("--pose-cache", required=True)
        s.add_argument("--eval-indices", required=True)
    sub.choices["tune"].add_argument("--checkpoint", required=True)
    sub.choices["test"].add_argument("--run", required=True, help="outputs/phase7/decode_<time> from 'tune'")
    a = p.parse_args(argv)
    return tune(a) if a.cmd == "tune" else test(a)


if __name__ == "__main__":
    sys.exit(main())
