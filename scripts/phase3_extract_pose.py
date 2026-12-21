"""Phase 3: MediaPipe Holistic landmarks and pose/hand features per video.

For each video in a Phase 2 frame cache this script

1. decodes the original frames and warps them onto the 720 x 960
   alignment-corrected canvas with the SAME transform Phase 2 used (read
   from the cache's meta files), so pose and RGB live in one aligned space,
2. runs MediaPipe Holistic on every frame (25 fps, VIDEO mode),
3. fills missing hands with degree-2 polynomial interpolation and computes
   the per-frame feature vector (paper Sec V.B, Fig 3, Fig 4).

Output (a NEW folder under --output-root, or --resume an existing one):

    signflow_pose_cache.json    marker, config, feature names
    landmarks/<key>.npz         raw landmarks (NaN = not detected) + features
    meta/<key>.json             detection rates for that video
    index.csv                   one row per video (rebuilt each run)
    previews/signer<k>.jpg      landmarks drawn on aligned frames
    pose_report.md              written when every video is done

Frame sampling (5-8 fps training, 6 fps inference) happens later on the
per-frame features, exactly as for the RGB frames.

    python scripts/phase3_extract_pose.py \
        --dataset-root /content/drive/MyDrive/ISL_CSLRT_Corpus \
        --frame-cache /content/drive/MyDrive/signflow/phase2/cache_xxx \
        --output-root /content/drive/MyDrive/signflow/phase3 --workers 2

Exit code 3 means work remains; rerun with --resume <folder>.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from signflow.config import load_config  # noqa: E402
from signflow.data import frame_cache as fc  # noqa: E402
from signflow.pose import extract as px  # noqa: E402
from signflow.pose.features import Landmarks, compute_features, feature_names  # noqa: E402
from signflow.pose.skeleton import HAND_CONNECTIONS, pose_edges  # noqa: E402
from signflow.preprocess.video_io import read_video  # noqa: E402
from signflow.utils.common import new_run_dir, set_seed  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
MARKER = "signflow_pose_cache.json"
LANDMARK_DIR = "landmarks"


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset-root", required=True)
    p.add_argument("--frame-cache", required=True, help="Phase 2 cache folder (gives the alignment transforms)")
    p.add_argument("--output-root", default=None)
    p.add_argument("--resume", default=None)
    p.add_argument("--config-json", default=None)
    p.add_argument("--holistic-model", default=None)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--max-seconds", type=float, default=None)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--only", nargs="*", default=None)
    return p.parse_args(argv)


def landmark_file(out: Path, video: str) -> Path:
    return out / LANDMARK_DIR / f"{fc.cache_key(video)}.npz"


def save_landmarks(out: Path, video: str, lm: Landmarks, feats: np.ndarray) -> Path:
    path = landmark_file(out, video)
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez_compressed(tmp, pose=lm.pose, left=lm.left, right=lm.right, features=feats,
                        video=np.array(video))
    tmp.replace(path)
    return path


def load_landmarks(out: Path, video: str):
    """Returns (Landmarks, features T x F)."""
    with np.load(landmark_file(out, video), allow_pickle=False) as z:
        if str(z["video"]) != video:
            raise ValueError(f"{landmark_file(out, video)} belongs to {z['video']}")
        return Landmarks(z["pose"], z["left"], z["right"]), z["features"]


def canvas_frames(frames_bgr, meta: dict, cfg):
    a = cfg.alignment
    m = np.array([[meta["scale"], 0.0, meta["shift_x"]], [0.0, meta["scale"], meta["shift_y"]]])
    for f in frames_bgr:
        c = cv2.warpAffine(f, m, (a.canvas_width, a.canvas_height), flags=cv2.INTER_LINEAR,
                           borderMode=cv2.BORDER_CONSTANT, borderValue=(a.pad_value,) * 3)
        yield cv2.cvtColor(c, cv2.COLOR_BGR2RGB)


def _preview(out: Path, signer: int, video: str, canvas_rgb, lm: Landmarks, idx: int, cfg) -> None:
    pdir = out / "previews"
    pdir.mkdir(exist_ok=True)
    path = pdir / f"signer{signer}.jpg"
    if path.exists():
        return
    img = cv2.cvtColor(canvas_rgb, cv2.COLOR_RGB2BGR)
    H, W = img.shape[:2]
    pts = lambda a: [(int(x * W), int(y * H)) if np.isfinite(x) else None for x, y in a[:, :2]]
    pp = pts(lm.pose[idx])
    for a, b in pose_edges(cfg.pose.pose_joints):
        if pp[a] and pp[b]:
            cv2.line(img, pp[a], pp[b], (255, 200, 0), 2)
    for hand, col in ((lm.left[idx], (0, 255, 0)), (lm.right[idx], (0, 0, 255))):
        hp = pts(hand)
        for a, b in HAND_CONNECTIONS:
            if hp[a] and hp[b]:
                cv2.line(img, hp[a], hp[b], col, 2)
    for a, b in cfg.pose.distance_pairs:
        if pp[a] and pp[b]:
            cv2.line(img, pp[a], pp[b], (0, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(img, f"signer {signer}: {Path(video).name} frame {idx} (green = left hand, red = right)",
                (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
    cv2.imwrite(str(path), cv2.resize(img, (W // 2, H // 2)), [cv2.IMWRITE_JPEG_QUALITY, 88])


def process_video(job: dict) -> dict:
    """One video, start to finish. Runs in a worker process."""
    cfg = load_config(job["overrides"])
    out = Path(job["out"])
    video, meta = job["video"], job["meta"]
    t0 = time.time()
    dec = read_video(Path(job["dataset_root"]) / video)
    if len(dec.frames) != meta["num_frames"]:
        raise ValueError(f"{video}: {len(dec.frames)} frames decoded, Phase 2 cached {meta['num_frames']}")
    frames = list(canvas_frames(dec.frames, meta, cfg))
    lm = px.HolisticExtractor(job["model"], cfg.pose).run(frames, dec.fps)
    feats = compute_features(lm, cfg.pose)
    if not landmark_file(out, video).exists():
        save_landmarks(out, video, lm, feats)
    det = lm.detected()
    row = {"video": video, "signer": meta["signer"], "split": meta.get("split", ""),
           "num_frames": lm.num_frames, "fps": dec.fps, "feature_dim": int(feats.shape[1]),
           "pose_detected": float(det[:, 0].mean()), "left_detected": float(det[:, 1].mean()),
           "right_detected": float(det[:, 2].mean()),
           "any_hand_detected": float((det[:, 1] | det[:, 2]).mean()),
           "seconds": round(time.time() - t0, 2)}
    mid = int(np.argmax(det[:, 1].astype(int) + det[:, 2].astype(int)))
    _preview(out, meta["signer"], video, frames[mid], lm, mid, cfg)
    (out / "meta" / f"{fc.cache_key(video)}.json").write_text(json.dumps(row, indent=1))
    return row


def _report(out: Path, idx: pd.DataFrame, total: int, fdim: int) -> None:
    L = ["# Phase 3 pose feature report", "",
         f"Videos: {len(idx)} of {total}. Frames: {int(idx['num_frames'].sum())}. Feature size: {fdim}.", "",
         "Share of frames where MediaPipe found each part (before interpolation):", "",
         "| signer | videos | pose | left hand | right hand | any hand |", "| --- | --- | --- | --- | --- | --- |"]
    for s, g in idx.groupby("signer"):
        w = g["num_frames"]
        avg = lambda c: (g[c] * w).sum() / w.sum()
        L.append(f"| {s} | {len(g)} | {avg('pose_detected'):.2f} | {avg('left_detected'):.2f} | "
                 f"{avg('right_detected'):.2f} | {avg('any_hand_detected'):.2f} |")
    low = idx[idx["any_hand_detected"] < 0.2]
    L += ["", f"Videos with a hand in under 20 % of frames: {len(low)}."]
    L += [f"* `{v}`" for v in low["video"]]
    (out / "pose_report.md").write_text("\n".join(L) + "\n")


def main(argv=None) -> int:
    args = parse_args(argv)
    overrides = json.loads(Path(args.config_json).read_text()) if args.config_json else None
    cfg = load_config(overrides)
    set_seed(cfg.seed)
    dataset_root = Path(args.dataset_root).resolve()
    frame_cache = Path(args.frame_cache)
    if not fc.is_cache_dir(frame_cache):
        raise SystemExit(f"{frame_cache} is not a Phase 2 frame cache")
    p2 = json.loads((frame_cache / fc.CACHE_MARKER).read_text())
    metas = {}
    for mp in sorted((frame_cache / "meta").glob("*.json")):
        m = json.loads(mp.read_text())
        metas[m["video"]] = m
    if not metas:
        raise SystemExit("The frame cache has no videos yet")
    videos = sorted(metas)
    if args.only:
        videos = [v for v in videos if any(o in v for o in args.only)]
    names = feature_names(cfg.pose)
    fingerprint = json.loads(json.dumps({"pose": cfg.pose.__dict__, "alignment": p2["fingerprint"]["alignment"]},
                                        default=list))
    if args.resume:
        out = Path(args.resume)
        if not (out / MARKER).exists():
            raise SystemExit(f"{out} is not a pose cache made by this script")
        if json.loads((out / MARKER).read_text())["fingerprint"] != fingerprint:
            raise SystemExit("Config or alignment differs from this pose cache; start a new one")
    else:
        if not args.output_root:
            raise SystemExit("Give --output-root (new) or --resume (existing)")
        root = Path(args.output_root).resolve()
        if root == dataset_root or dataset_root in root.parents:
            raise SystemExit("Refusing to write inside the dataset folder")
        out = new_run_dir(root, "pose")
        (out / MARKER).write_text(json.dumps({
            "created": time.strftime("%Y-%m-%d %H:%M:%S"), "frame_cache": str(frame_cache.resolve()),
            "fingerprint": fingerprint, "feature_names": names, "full_config": cfg.to_dict()},
            indent=1, default=list))
    (out / "meta").mkdir(exist_ok=True)
    print(f"Pose cache: {out}")
    if args.holistic_model:
        cfg.pose.holistic_model_path = args.holistic_model
    model = px.ensure_holistic_model(cfg.pose, root=REPO_ROOT)
    todo = [v for v in videos if not ((out / "meta" / f"{fc.cache_key(v)}.json").exists()
                                      and landmark_file(out, v).exists())]
    if args.limit is not None:
        todo = todo[: args.limit]
    ov = json.loads(json.dumps(cfg.to_dict(), default=list))
    ov = {k: v for k, v in ov.items() if isinstance(v, dict)}
    jobs = [{"video": v, "meta": metas[v], "out": str(out), "dataset_root": str(dataset_root),
             "model": str(model), "overrides": ov} for v in todo]
    start, done = time.time(), 0
    if args.workers <= 1:
        for job in jobs:
            if args.max_seconds and time.time() - start > args.max_seconds:
                break
            r = process_video(job)
            done += 1
            print(f"[{done}] {r['video']}: {r['num_frames']} frames, hands L {r['left_detected']:.2f} "
                  f"R {r['right_detected']:.2f}, {r['seconds']} s", flush=True)
    else:
        with ProcessPoolExecutor(args.workers) as ex:
            pending = list(jobs)
            running = []
            while pending or running:
                while pending and len(running) < args.workers and not (
                        args.max_seconds and time.time() - start > args.max_seconds):
                    running.append(ex.submit(process_video, pending.pop(0)))
                if not running:
                    break
                r = running.pop(0).result()
                done += 1
                print(f"[{done}] {r['video']}: {r['num_frames']} frames, hands L {r['left_detected']:.2f} "
                      f"R {r['right_detected']:.2f}, {r['seconds']} s", flush=True)
    rows = [json.loads(p.read_text()) for p in sorted((out / "meta").glob("*.json"))]
    idx = pd.DataFrame(rows).sort_values("video").reset_index(drop=True) if rows else pd.DataFrame()
    tmp = out / "index.csv.tmp"
    idx.to_csv(tmp, index=False)
    tmp.replace(out / "index.csv")
    print(f"Done {len(idx)} / {len(videos)} videos ({done} this run)")
    if len(idx) >= len(videos):
        _report(out, idx, len(videos), len(names))
        print(f"Report: {out / 'pose_report.md'}")
        return 0
    print(f"Work remains. Rerun with --resume {out}")
    return 3


if __name__ == "__main__":
    sys.exit(main())
