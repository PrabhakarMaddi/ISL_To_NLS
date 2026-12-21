"""Phase 4: pretrain the 8-layer Transformer on pose features with CTC.

    python scripts/phase4_pretrain_pose.py \
        --manifest .../phase1/audit_xxx/manifest.csv --vocab .../phase1/audit_xxx/vocab.json \
        --pose-cache .../phase3/pose_xxx --eval-indices .../phase2/inference_indices.json \
        --output-root .../phase4 [--split-csv .../splits/loso_fold_3.csv] [--device cuda]

Writes a NEW run folder: config.json, log.csv (one row per epoch),
checkpoints/best_epochNNN.pt (a new file every time dev WER improves; none
is overwritten), dev_predictions_best.json, summary.json.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from signflow.config import load_config  # noqa: E402
from signflow.data.dataset import load_split_manifest  # noqa: E402
from signflow.data.glosses import Vocabulary  # noqa: E402
from signflow.train.pose_pretrain import train  # noqa: E402
from signflow.utils.common import new_run_dir, set_seed  # noqa: E402


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--manifest", required=True)
    p.add_argument("--vocab", required=True)
    p.add_argument("--pose-cache", required=True)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--frame-cache", help="Phase 2 cache (used to pick the 6 fps dev frames)")
    g.add_argument("--eval-indices", help="Output of scripts/make_inference_indices.py instead of the cache")
    p.add_argument("--output-root", default=None)
    p.add_argument("--split-csv", default=None)
    p.add_argument("--config-json", default=None)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--max-epochs", type=int, default=None, help="Override for quick checks")
    p.add_argument("--max-minutes", type=float, default=None)
    p.add_argument("--name", default="pose_pretrain")
    a = p.parse_args(argv)
    cfg = load_config(json.loads(Path(a.config_json).read_text()) if a.config_json else None)
    if not cfg.gloss.rules_approved:
        raise SystemExit("Gloss rules are not approved; refusing to train on draft labels")
    set_seed(cfg.seed)
    manifest = load_split_manifest(Path(a.manifest), Path(a.split_csv) if a.split_csv else None)
    vocab = Vocabulary.from_json(Path(a.vocab).read_text())
    run = new_run_dir(a.output_root or cfg.pose_pretrain.output_root, a.name)
    cfg.save(run / "config.json")
    (run / "inputs.json").write_text(json.dumps(vars(a), indent=1))
    print(f"Run folder: {run}  device: {a.device}")
    eval_idx = json.loads(Path(a.eval_indices).read_text())["indices"] if a.eval_indices else None
    summary = train(cfg, manifest, vocab, Path(a.pose_cache), Path(a.frame_cache) if a.frame_cache else None, run,
                    a.device, a.max_epochs, a.max_minutes, eval_indices=eval_idx)
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
