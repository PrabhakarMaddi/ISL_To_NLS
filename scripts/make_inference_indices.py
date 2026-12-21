"""Precompute the 6 fps "most similar frame" indices (Sec V.C, Fig 5) for
every video in a Phase 2 frame cache, so later phases (e.g. Phase 4 on
Colab) do not need the 1 GB frame cache just to pick dev/test frames.

    python scripts/make_inference_indices.py --frame-cache .../phase2/cache_xxx \
        --out .../phase2/inference_indices.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from signflow.config import load_config  # noqa: E402
from signflow.data.frame_cache import load_index  # noqa: E402
from signflow.data.pose_dataset import inference_indices_for  # noqa: E402


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--frame-cache", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--config-json", default=None)
    a = p.parse_args(argv)
    out = Path(a.out)
    if out.exists():
        raise SystemExit(f"{out} exists; choose a new name")
    cfg = load_config(json.loads(Path(a.config_json).read_text()) if a.config_json else None)
    idx = load_index(Path(a.frame_cache))
    result = {"sampling": {"inference_fps": cfg.sampling.inference_fps,
                           "similarity_thumb_size": cfg.sampling.similarity_thumb_size},
              "frame_cache": str(Path(a.frame_cache).resolve()),
              "indices": {v: inference_indices_for(Path(a.frame_cache), v, cfg).tolist() for v in idx["video"]}}
    out.write_text(json.dumps(result))
    print(f"Wrote {len(result['indices'])} videos to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
