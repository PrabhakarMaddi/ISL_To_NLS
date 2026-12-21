"""Phase 2: alignment-correct every usable video and cache 112 x 112 frames.

For each usable video in the Phase 1 manifest this script

1. decodes all frames (upright, 25 fps),
2. finds the ears with MediaPipe pose on a few frames and builds the
   alignment transform (paper Sec IV, Fig 1),
3. warps every frame onto the 720 x 960 canvas and shrinks it to 112 x 112,
4. saves the frames as one compressed .npz per video.

Frame sampling and augmentation are NOT baked in: they happen fresh every
epoch in ``signflow.data.dataset.SignVideoDataset``.

Output (a NEW folder under --output-root, or an existing cache given with
--resume):

    signflow_frame_cache.json   marker + the exact config used
    frames/<key>.npz            frames (T x 112 x 112 x 3 uint8 RGB), fps
    meta/<key>.json             alignment numbers for that video
    index.csv                   one row per cached video (rebuilt each run)
    previews/                   aligned frames and augmentations, per signer
    cache_report.md             written when every video is done

Typical use:

    python scripts/phase2_cache_frames.py \
        --dataset-root /content/drive/MyDrive/ISL_CSLRT_Corpus \
        --manifest /content/drive/MyDrive/signflow/phase1/audit_xxx/manifest.csv \
        --output-root /content/drive/MyDrive/signflow/phase2

If it stops (time limit, Colab disconnect), rerun with --resume <folder>.
Finished videos are skipped and never rewritten. Exit code 3 means work
remains.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from signflow.config import load_config  # noqa: E402
from signflow.data import frame_cache as fc  # noqa: E402
from signflow.preprocess import alignment as al  # noqa: E402
from signflow.preprocess.augment import VideoAugmenter  # noqa: E402
from signflow.preprocess.sampling import sample_inference_indices, sample_train_indices  # noqa: E402
from signflow.preprocess.video_io import read_video  # noqa: E402
from signflow.utils.common import new_run_dir, set_seed  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset-root", required=True)
    p.add_argument("--manifest", required=True, help="manifest.csv from the Phase 1 audit")
    p.add_argument("--output-root", default=None, help="Parent folder; a new cache_<time> folder is made")
    p.add_argument("--resume", default=None, help="Continue an existing cache folder made by this script")
    p.add_argument("--config-json", default=None)
    p.add_argument("--pose-model", default=None, help="Path to pose_landmarker_*.task (downloaded if missing)")
    p.add_argument("--max-seconds", type=float, default=None, help="Stop cleanly after about this long")
    p.add_argument("--limit", type=int, default=None, help="Process at most this many new videos")
    p.add_argument("--only", nargs="*", default=None, help="Only videos whose path contains one of these")
    return p.parse_args(argv)


def _config_fingerprint(cfg) -> dict:
    return {"alignment": cfg.alignment.__dict__, "compress": cfg.phase2.compress}


def _open_cache(args, cfg, dataset_root: Path) -> Path:
    if args.resume:
        out = Path(args.resume)
        if not fc.is_cache_dir(out):
            raise SystemExit(f"{out} is not a frame cache made by this script")
        saved = json.loads((out / fc.CACHE_MARKER).read_text())
        now = json.loads(json.dumps(_config_fingerprint(cfg), default=list))
        if saved["fingerprint"] != now:
            raise SystemExit("Config differs from the one this cache was built with; start a new cache instead")
        return out
    if not args.output_root:
        raise SystemExit("Give --output-root (new cache) or --resume (existing cache)")
    root = Path(args.output_root).resolve()
    if root == dataset_root or dataset_root in root.parents:
        raise SystemExit("Refusing to write inside the dataset folder")
    out = new_run_dir(root, "cache")
    (out / fc.CACHE_MARKER).write_text(json.dumps({
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "manifest": str(Path(args.manifest).resolve()),
        "fingerprint": _config_fingerprint(cfg),
        "full_config": cfg.to_dict(),
    }, indent=2, default=list))
    return out


def _preview(out: Path, signer: int, video: str, raw_bgr, est, aligned, fps, cfg) -> None:
    """One image per signer: raw frame with ears marked, aligned frames,
    the training / inference sample, and augmented frames."""
    pdir = out / "previews"
    pdir.mkdir(exist_ok=True)
    path = pdir / f"signer{signer}.jpg"
    if path.exists():
        return
    s = 112
    raw = raw_bgr.copy()
    if est.status == "ok":
        c = (int(est.mid_x), int(est.mid_y))
        r = max(2, int(est.ear_distance / 2))
        cv2.circle(raw, c, r, (0, 0, 255), max(1, raw.shape[1] // 300))
        cv2.circle(raw, c, max(2, r // 8), (0, 0, 255), -1)
    raw_small = cv2.resize(raw, (int(raw.shape[1] * s * 2 / raw.shape[0]), s * 2))
    rgb2bgr = lambda a: cv2.cvtColor(a, cv2.COLOR_RGB2BGR)
    inf = sample_inference_indices(aligned, fps, cfg.sampling.inference_fps, cfg.sampling.similarity_thumb_size,
                                   cfg.sampling.min_input_fps)
    row1 = np.hstack([rgb2bgr(aligned[i]) for i in inf[:8]])
    tr, _ = sample_train_indices(len(aligned), fps, np.random.default_rng(0), cfg.sampling.train_fps_range)
    aug = VideoAugmenter(cfg.augment, seed=signer)(aligned[tr[:8]])
    row2 = np.hstack([rgb2bgr(a) for a in aug])
    w = max(row1.shape[1], row2.shape[1], raw_small.shape[1])
    pad = lambda a: np.pad(a, ((0, 0), (0, w - a.shape[1]), (0, 0)))
    sheet = np.vstack([pad(raw_small), pad(row1), pad(row2)])
    cv2.putText(sheet, f"signer {signer}: {Path(video).name}", (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                (0, 255, 255), 1)
    cv2.imwrite(str(path), sheet, [cv2.IMWRITE_JPEG_QUALITY, 90])


def _rebuild_index(out: Path) -> pd.DataFrame:
    metas = [json.loads(p.read_text()) for p in sorted((out / "meta").glob("*.json"))] if (out / "meta").exists() else []
    df = pd.DataFrame(metas)
    if not df.empty:
        df = df.sort_values("video").reset_index(drop=True)
    tmp = out / (fc.INDEX_FILE + ".tmp")
    df.to_csv(tmp, index=False)
    tmp.replace(out / fc.INDEX_FILE)
    return df


def _report(out: Path, index: pd.DataFrame, todo: pd.DataFrame) -> None:
    lines = ["# Phase 2 frame cache report", ""]
    lines.append(f"Videos cached: {len(index)} of {len(todo)} usable videos in the manifest.")
    if not index.empty:
        lines.append(f"Frames cached: {int(index['num_frames'].sum())}; "
                     f"disk: {index['bytes'].sum() / 1e9:.2f} GB.")
        fb = index[index["status"] != "ok"]
        lines.append(f"Alignment fallbacks (ears not found, plain centre crop): {len(fb)}.")
        for v in fb["video"]:
            lines.append(f"* `{v}`")
        lines += ["", "## Alignment by signer", "",
                  "| signer | videos | median ear distance (px, original) | median scale | min scale | max scale |",
                  "| --- | --- | --- | --- | --- | --- |"]
        for s, g in index.groupby("signer"):
            ok = g[g["status"] == "ok"]
            lines.append(f"| {s} | {len(g)} | {ok['ear_distance'].median():.1f} | {g['scale'].median():.3f} | "
                         f"{g['scale'].min():.3f} | {g['scale'].max():.3f} |")
    (out / "cache_report.md").write_text("\n".join(lines) + "\n")


def main(argv=None) -> int:
    args = parse_args(argv)
    overrides = json.loads(Path(args.config_json).read_text()) if args.config_json else None
    cfg = load_config(overrides)
    set_seed(cfg.seed)
    dataset_root = Path(args.dataset_root).resolve()
    manifest = pd.read_csv(args.manifest)
    todo = manifest[manifest["usable"].astype(bool)].reset_index(drop=True)
    if args.only:
        todo = todo[todo["video"].apply(lambda v: any(o in v for o in args.only))].reset_index(drop=True)
    out = _open_cache(args, cfg, dataset_root)
    (out / "meta").mkdir(exist_ok=True)
    print(f"Cache folder: {out}")

    if args.pose_model:
        cfg.alignment.pose_model_path = args.pose_model
    model_path = al.ensure_pose_model(cfg.alignment, root=REPO_ROOT)
    start = time.time()
    done_now = 0
    remaining = 0
    with al.EarDetector(model_path, cfg.alignment.min_ear_visibility) as detector:
        for _, row in todo.iterrows():
            video = row["video"]
            meta_path = out / "meta" / f"{fc.cache_key(video)}.json"
            if meta_path.exists() and fc.frame_file(out, video).exists():
                continue
            if (args.max_seconds and time.time() - start > args.max_seconds) or \
                    (args.limit is not None and done_now >= args.limit):
                remaining += 1
                continue
            t0 = time.time()
            dec = read_video(dataset_root / video)
            aligned, est = al.align_video(dec.frames, detector, cfg.alignment)
            if fc.frame_file(out, video).exists():  # frames written, meta lost: keep the frames
                pass
            else:
                fc.write_frames(out, video, aligned, dec.fps, est.to_dict(), cfg.phase2.compress)
            meta = {"video": video, "signer": int(row["signer"]), "split": row.get("split", ""),
                    "num_frames": int(len(aligned)), "fps": dec.fps, "decode_errors": dec.decode_errors,
                    "cache_file": str(fc.frame_file(out, video).relative_to(out)),
                    "bytes": fc.frame_file(out, video).stat().st_size,
                    "seconds": round(time.time() - t0, 2), **est.to_dict()}
            meta_path.write_text(json.dumps(meta, indent=1))
            _preview(out, int(row["signer"]), video, dec.frames[len(dec.frames) // 2], est, aligned, dec.fps, cfg)
            done_now += 1
            print(f"[{done_now}] {video}: {len(aligned)} frames, {est.status}, scale {est.scale:.3f}, "
                  f"{meta['seconds']} s", flush=True)
    index = _rebuild_index(out)
    print(f"Cached {len(index)} / {len(todo)} videos ({done_now} this run, {remaining} left)")
    if remaining == 0 and len(index) >= len(todo):
        _report(out, index, todo)
        print(f"Report: {out / 'cache_report.md'}")
        return 0
    print(f"Work remains. Rerun with --resume {out}")
    return 3


if __name__ == "__main__":
    sys.exit(main())
