"""Predict the gloss sequence of sign videos with the pose model (Phase 4).

One or more video files (full pipeline: alignment, 6 fps sampling,
MediaPipe Holistic, Transformer, CTC):
    python scripts/predict.py --video "data/ISL_CSLRT_Corpus/Videos_Sentence_Level/are you free today/free (2).MP4"

Videos from the manifest, with the correct glosses next to the predictions
(--split train / dev / test; --limit how many):
    python scripts/predict.py --manifest outputs/phase1/audit_20261221_083254/manifest.csv \
        --dataset-root data/ISL_CSLRT_Corpus --split train --limit 10

Fast mode: reuse the Phase 3 landmarks instead of running MediaPipe again
(needs the pose cache and inference indices; takes seconds for all videos):
    python scripts/predict.py --manifest .../manifest.csv --split train \
        --pose-cache outputs/phase3/pose_20261221_104358 --eval-indices outputs/phase2/inference_indices.json

The checkpoint defaults to the best epoch of the newest outputs/phase4 run.
Add --beam 2 for the CTC beam search chosen in Phase 7 (default greedy).
Results are also written to a NEW csv under outputs/predictions/.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from signflow.eval.metrics import corpus_wer, detection_rate  # noqa: E402
from signflow.infer.pose_predict import PosePredictor  # noqa: E402
from signflow.pose.store import load_landmarks  # noqa: E402


def default_checkpoint() -> Path:
    runs = sorted(p.parent for p in (ROOT / "outputs" / "phase4").glob("*/summary.json"))
    if not runs:
        raise SystemExit("No Phase 4 run found under outputs/phase4; pass --checkpoint")
    best = json.loads((runs[-1] / "summary.json").read_text())["best_epoch"]
    return runs[-1] / "checkpoints" / f"best_epoch{best:03d}.pt"


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", default=None)
    p.add_argument("--video", nargs="*", default=None, help="Video file(s)")
    p.add_argument("--manifest", default=None)
    p.add_argument("--dataset-root", default=str(ROOT / "data" / "ISL_CSLRT_Corpus"))
    p.add_argument("--split", default="train", choices=["train", "dev", "test", "all"])
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--pose-cache", default=None, help="Fast mode: Phase 3 folder")
    p.add_argument("--eval-indices", default=None, help="Fast mode: Phase 2 inference_indices.json")
    p.add_argument("--device", default="cpu")
    p.add_argument("--beam", type=int, default=None,
                   help="CTC beam size (Phase 7 chose 2 on the dev signer); default greedy")
    p.add_argument("--alpha", type=float, default=0.0, help="Length penalty for --beam (Phase 7 chose 0)")
    a = p.parse_args(argv)

    ckpt = Path(a.checkpoint) if a.checkpoint else default_checkpoint()
    pred = PosePredictor(ckpt, a.device)
    pred.set_decoder(a.beam, a.alpha)
    print(f"Decoder: {'greedy' if a.beam is None else f'beam {a.beam}, alpha {a.alpha}'}")
    print(f"Model: {ckpt} (epoch {pred.epoch}, dev WER {pred.dev_metrics.get('wer', float('nan')):.3f})\n")

    rows = []
    if a.video:
        jobs = [(v, None) for v in a.video]
    elif a.manifest:
        m = pd.read_csv(a.manifest)
        m = m[m["usable"].astype(bool)]
        if a.split != "all":
            m = m[m["split"] == a.split]
        m = m.head(a.limit) if a.limit else m
        jobs = list(zip(m["video"], m["gloss"]))
    else:
        raise SystemExit("Give --video or --manifest")

    fast = a.pose_cache is not None
    if fast:
        if not (a.manifest and a.eval_indices):
            raise SystemExit("Fast mode needs --manifest and --eval-indices")
        indices = json.loads(Path(a.eval_indices).read_text())["indices"]

    for k, (video, ref) in enumerate(jobs, 1):
        t0 = time.time()
        try:
            if fast:
                lm, _ = load_landmarks(Path(a.pose_cache), video)
                hyp = pred.predict_landmarks(lm, indices[video])
            else:
                path = Path(video) if a.video else Path(a.dataset_root) / video
                hyp = pred.predict_video(path).glosses
            err = ""
        except Exception as e:  # keep going; report the failure in the table
            hyp, err = [], f"{type(e).__name__}: {e}"
        row = {"video": video, "reference": ref or "", "prediction": " ".join(hyp),
               "correct": (ref is not None and " ".join(hyp) == ref), "seconds": round(time.time() - t0, 2),
               "error": err}
        rows.append(row)
        print(f"[{k}/{len(jobs)}] {video}")
        if ref is not None:
            print(f"    reference : {ref}")
        print(f"    prediction: {row['prediction'] or '(nothing)'}" + (f"   ERROR {err}" if err else ""))

    df = pd.DataFrame(rows)
    scored = df[df["reference"] != ""]
    if len(scored):
        refs = [r.split() for r in scored["reference"]]
        hyps = [h.split() for h in scored["prediction"]]
        w = corpus_wer(refs, hyps)
        print(f"\n{len(scored)} videos: WER {w['wer']:.3f}, detection rate {detection_rate(refs, hyps):.3f}, "
              f"whole sentence right {scored['correct'].mean():.1%}")
    out_dir = ROOT / "outputs" / "predictions"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"predictions_{time.strftime('%Y%m%d_%H%M%S')}.csv"
    df.to_csv(out, index=False)
    print(f"Saved {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
