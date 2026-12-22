"""Phase 6: train SignFlow (MC3_18 + Transformer + CTC) end to end on RGB.

New run:
    python scripts/phase6_train_signflow.py \
        --manifest .../phase1/audit_xxx/manifest.csv --vocab .../phase1/audit_xxx/vocab.json \
        --frame-cache .../phase2/cache_xxx --pose-checkpoint .../phase4/<run>/checkpoints/best_epochNNN.pt \
        --output-root .../phase6 [--split-csv ...] [--config-json overrides.json] [--device cuda]

Continue a run that was cut off (same folder, same settings; --frame-cache,
--manifest, --vocab may point to new locations of the same files):
    python scripts/phase6_train_signflow.py --resume .../phase6/<run> [--frame-cache ...]

Without --pose-checkpoint the Transformer starts from scratch (the paper's
"no pretraining" variant, Table 4).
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
from signflow.train.end_to_end import train  # noqa: E402
from signflow.utils.common import new_run_dir, set_seed  # noqa: E402


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--resume", default=None, help="Run folder to continue; all other inputs come from it")
    p.add_argument("--manifest")
    p.add_argument("--vocab")
    p.add_argument("--frame-cache")
    p.add_argument("--pose-checkpoint", default=None)
    p.add_argument("--output-root", default=None)
    p.add_argument("--split-csv", default=None)
    p.add_argument("--config-json", default=None)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--max-epochs", type=int, default=None, help="Override for quick checks")
    p.add_argument("--max-minutes", type=float, default=None)
    p.add_argument("--num-workers", type=int, default=None)
    p.add_argument("--limit-videos", type=int, default=None, help="Smoke tests only")
    p.add_argument("--name", default="signflow")
    a = p.parse_args(argv)

    if a.resume:
        run = Path(a.resume)
        if not (run / "state_latest.pt").exists():
            raise SystemExit(f"No state_latest.pt in {run}; nothing to resume")
        saved = json.loads((run / "inputs.json").read_text())
        cfg = load_config(json.loads((run / "config.json").read_text()))
        inputs = {k: saved[k] for k in ("manifest", "vocab", "frame_cache", "split_csv", "limit_videos")}
        # The inputs may live elsewhere on the machine that continues the run
        # (e.g. a run started on Colab and continued on Kaggle).
        for k in ("manifest", "vocab", "split_csv"):
            if getattr(a, k):
                inputs[k] = getattr(a, k)
        frame_cache = Path(a.frame_cache or inputs["frame_cache"])
        print(f"Resuming {run}  device: {a.device}")
    else:
        for need in ("manifest", "vocab", "frame_cache"):
            if not getattr(a, need):
                raise SystemExit(f"--{need.replace('_', '-')} is required for a new run")
        cfg = load_config(json.loads(Path(a.config_json).read_text()) if a.config_json else None)
        if a.pose_checkpoint:
            if not Path(a.pose_checkpoint).is_file():
                raise SystemExit(f"Pose checkpoint not found: {a.pose_checkpoint}")
            cfg.end_to_end.pose_checkpoint = a.pose_checkpoint
        inputs = {"manifest": a.manifest, "vocab": a.vocab, "frame_cache": a.frame_cache,
                  "split_csv": a.split_csv, "limit_videos": a.limit_videos}
        frame_cache = Path(a.frame_cache)
        run = new_run_dir(a.output_root or cfg.end_to_end.output_root, a.name)
        cfg.save(run / "config.json")
        (run / "inputs.json").write_text(json.dumps(vars(a), indent=1))
        print(f"Run folder: {run}  device: {a.device}")
    if not cfg.gloss.rules_approved:
        raise SystemExit("Gloss rules are not approved; refusing to train on draft labels")
    set_seed(cfg.seed)
    manifest = load_split_manifest(Path(inputs["manifest"]),
                                   Path(inputs["split_csv"]) if inputs["split_csv"] else None)
    vocab = Vocabulary.from_json(Path(inputs["vocab"]).read_text())
    summary = train(cfg, manifest, vocab, frame_cache, run, a.device, a.max_epochs, a.max_minutes,
                    resume=bool(a.resume), num_workers=a.num_workers, limit_videos=inputs["limit_videos"])
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
