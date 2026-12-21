"""Recover the signer id of every sentence video. OURS (not in the paper).

Why this is needed: the paper's signer-independent claim needs us to keep
whole signers out of training. In ISL-CSLRT only the pre-extracted frame
folders ("1".."7") tell us who the signer is; the MP4 files do not.

How it works, in plain words:
  1. Every video is decoded once and each frame shrunk to a tiny thumbnail.
     While decoding we also count the real number of frames and catch
     decode errors (this doubles as the corrupted-file check).
  2. Each frame folder's frames were cut from one of its sentence's videos.
     For every (folder, video) pair we measure how far the folder's frames
     are from the closest video frames. Small distance = same recording.
  3. Inside each sentence we choose the one-to-one pairing of folders and
     videos with the smallest total distance.
  4. Appearance check: every folder's average colour thumbnail (with
     brightness removed) is compared with all other folders. If its nearest
     folders mostly carry a different number, the folder is flagged and its
     video relabelled. Videos with no frame folder get the signer their
     nearest folders vote for, or none if the vote is unclear.
"""

from __future__ import annotations

import hashlib
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from signflow.config import SignerMatchConfig

# --------------------------------------------------------------------------
# Thumbnails
# --------------------------------------------------------------------------

ID_THUMB = 16  # colour thumbnail size used for signer identity


def _gray_thumb(frame_bgr: np.ndarray, size: int) -> np.ndarray:
    small = cv2.resize(frame_bgr, (size, size), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.uint8)


def _color_thumb(frame_bgr: np.ndarray) -> np.ndarray:
    return cv2.resize(frame_bgr, (ID_THUMB, ID_THUMB), interpolation=cv2.INTER_AREA).astype(np.uint8)


@dataclass
class VideoSignature:
    relpath: str
    ok: bool
    error: str
    decoded_frames: int
    width: int
    height: int
    gray: np.ndarray  # (N, s, s) uint8, every `stride`-th frame
    color_mean: np.ndarray  # (16, 16, 3) float32 mean colour thumbnail


def _cache_path(cache_dir: Path, relpath: str) -> Path:
    digest = hashlib.sha1(relpath.encode("utf-8")).hexdigest()[:16]
    return cache_dir / f"{digest}.npz"


def video_signature(path: Path, relpath: str, cfg: SignerMatchConfig,
                    cache_dir: Optional[Path] = None) -> VideoSignature:
    """Decode a whole video once; cached on disk so the job can resume."""
    if cache_dir is not None:
        cp = _cache_path(cache_dir, relpath)
        if cp.exists():
            d = np.load(cp, allow_pickle=False)
            return VideoSignature(relpath, bool(d["ok"]), str(d["error"]), int(d["decoded_frames"]),
                                  int(d["width"]), int(d["height"]), d["gray"], d["color_mean"])
    cap = cv2.VideoCapture(str(path))
    gray: List[np.ndarray] = []
    color_sum = np.zeros((ID_THUMB, ID_THUMB, 3), np.float64)
    n = 0
    w = h = 0
    error = ""
    try:
        if not cap.isOpened():
            error = "cannot open"
        else:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                if frame is None or frame.size == 0:
                    error = f"empty frame at {n}"
                    break
                h, w = frame.shape[:2]
                if n % cfg.video_frame_stride == 0:
                    gray.append(_gray_thumb(frame, cfg.thumb_size))
                    color_sum += _color_thumb(frame)
                n += 1
            if n == 0 and not error:
                error = "no frames decoded"
    finally:
        cap.release()
    g = np.stack(gray) if gray else np.zeros((0, cfg.thumb_size, cfg.thumb_size), np.uint8)
    cm = (color_sum / max(len(gray), 1)).astype(np.float32)
    sig = VideoSignature(relpath, not error, error, n, w, h, g, cm)
    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        tmp = _cache_path(cache_dir, relpath).with_suffix(".tmp.npz")
        np.savez_compressed(tmp, ok=sig.ok, error=sig.error, decoded_frames=n, width=w, height=h,
                            gray=g, color_mean=cm)
        tmp.replace(_cache_path(cache_dir, relpath))
    return sig


def _sig_worker(args):
    path, relpath, cfg, cache_dir = args
    return video_signature(Path(path), relpath, cfg, Path(cache_dir) if cache_dir else None)


def compute_video_signatures(root: Path, relpaths: Sequence[str], cfg: SignerMatchConfig,
                             cache_dir: Optional[Path]) -> Dict[str, VideoSignature]:
    jobs = [(str(root / r), r, cfg, str(cache_dir) if cache_dir else None) for r in relpaths]
    out: Dict[str, VideoSignature] = {}
    if cfg.num_workers <= 1:
        for j in jobs:
            s = _sig_worker(j)
            out[s.relpath] = s
    else:
        with ProcessPoolExecutor(max_workers=cfg.num_workers) as ex:
            for s in ex.map(_sig_worker, jobs, chunksize=1):
                out[s.relpath] = s
    return out


@dataclass
class FolderSignature:
    sentence_key: str
    folder: str
    gray: np.ndarray  # (K, s, s) uint8
    color_mean: np.ndarray  # (16, 16, 3) float32
    width: int
    height: int


def folder_signature(root: Path, sentence_key: str, folder: str, frames: Sequence[str],
                     cfg: SignerMatchConfig, cache_dir: Optional[Path] = None) -> FolderSignature:
    """Thumbnails of up to cfg.max_folder_frames frames spread over the folder.

    Cached on disk (like the video signatures) because reading thousands of
    full-HD JPEGs is the slow part of the audit.
    """
    if not frames:
        raise ValueError(f"Empty frame folder {sentence_key}/{folder}")
    key = f"folder::{frames[0]}::{len(frames)}"
    if cache_dir is not None:
        cp = _cache_path(cache_dir, key)
        if cp.exists():
            d = np.load(cp, allow_pickle=False)
            return FolderSignature(sentence_key, folder, d["gray"], d["color_mean"], int(d["width"]),
                                   int(d["height"]))
    k = min(cfg.max_folder_frames, len(frames))
    idx = np.linspace(0, len(frames) - 1, k).round().astype(int)
    gray, colors = [], []
    w = h = 0
    for n, i in enumerate(idx):
        # the first image is read at full size to record the resolution; the
        # rest are decoded at 1/4 size, which is much faster and gives the
        # same tiny thumbnail
        flag = cv2.IMREAD_COLOR if n == 0 else cv2.IMREAD_REDUCED_COLOR_4
        img = cv2.imread(str(root / frames[i]), flag)
        if img is None:
            raise IOError(f"Unreadable image {frames[i]}")
        if n == 0:
            h, w = img.shape[:2]
        gray.append(_gray_thumb(img, cfg.thumb_size))
        colors.append(_color_thumb(img).astype(np.float32))
    sig = FolderSignature(sentence_key, folder, np.stack(gray), np.mean(colors, axis=0), w, h)
    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        tmp = _cache_path(cache_dir, key).with_suffix(".tmp.npz")
        np.savez_compressed(tmp, gray=sig.gray, color_mean=sig.color_mean, width=w, height=h)
        tmp.replace(_cache_path(cache_dir, key))
    return sig


# --------------------------------------------------------------------------
# Matching
# --------------------------------------------------------------------------

def match_cost(folder_gray: np.ndarray, video_gray: np.ndarray) -> float:
    """Median over folder frames of the distance to the closest video frame.

    Distances are mean absolute pixel differences on a 0..1 scale.
    """
    if len(video_gray) == 0:
        return float("inf")
    f = folder_gray.reshape(len(folder_gray), -1).astype(np.float32) / 255.0
    v = video_gray.reshape(len(video_gray), -1).astype(np.float32) / 255.0
    d = np.abs(f[:, None, :] - v[None, :, :]).mean(axis=2)  # (K, N)
    return float(np.median(d.min(axis=1)))


def min_cost_assignment(cost: np.ndarray) -> List[Tuple[int, int]]:
    """Exact minimum-cost one-to-one assignment for small matrices.

    Dynamic programming over subsets of columns; fine for <= ~12 columns
    (every sentence here has at most 9 videos). Assigns every row when
    rows <= cols, otherwise every column. Avoids a SciPy dependency.
    """
    cost = np.asarray(cost, dtype=np.float64)
    transposed = cost.shape[0] > cost.shape[1]
    c = cost.T if transposed else cost
    r, k = c.shape
    if r == 0:
        return []
    if k > 16:
        raise ValueError("min_cost_assignment is meant for small problems")
    INF = float("inf")
    dp = {0: (0.0, [])}
    for i in range(r):
        nxt: Dict[int, Tuple[float, list]] = {}
        for mask, (total, pairs) in dp.items():
            for j in range(k):
                if mask & (1 << j):
                    continue
                t = total + c[i, j]
                m = mask | (1 << j)
                if t < nxt.get(m, (INF, None))[0]:
                    nxt[m] = (t, pairs + [(i, j)])
        dp = nxt
    best = min(dp.values(), key=lambda x: x[0])[1]
    return [(j, i) for i, j in best] if transposed else best


@dataclass
class VideoSignerMatch:
    relpath: str
    sentence_key: str
    signer: Optional[int]
    method: str  # "frames" | "frames+relabel" | "appearance" | "none"
    cost: float
    folder_identity_ok: Optional[bool] = None
    note: str = ""


def identity_features(color_mean: np.ndarray) -> np.ndarray:
    """Colour thumbnail with brightness and contrast removed per channel.

    Some recordings of the same signer are much darker than others, so raw
    colours would group clips by lighting instead of by person.
    """
    c = color_mean.astype(np.float32)
    c = (c - c.mean(axis=(0, 1))) / (c.std(axis=(0, 1)) + 1e-6)
    return c.ravel()


def knn_signer(feat: np.ndarray, bank: np.ndarray, labels: np.ndarray, k: int,
               exclude: Optional[int] = None) -> Tuple[Optional[int], int]:
    """Majority vote of the k most similar folders. Returns (signer, votes)."""
    d = np.abs(bank - feat[None]).mean(axis=1)
    if exclude is not None:
        d[exclude] = np.inf
    nn = np.argsort(d)[:k]
    votes = np.bincount(labels[nn])
    best = int(votes.argmax())
    return best, int(votes[best])


def match_videos_to_signers(videos_by_sentence: Dict[str, List[str]],
                            folders_by_sentence: Dict[str, List[FolderSignature]],
                            sigs: Dict[str, VideoSignature],
                            cfg: SignerMatchConfig) -> Tuple[List[VideoSignerMatch], List[dict]]:
    """Return one match per video plus a per-folder identity check table."""
    all_folders = [f for fs in folders_by_sentence.values() for f in fs if f.folder.isdigit()]
    bank = np.stack([identity_features(f.color_mean) for f in all_folders]) if all_folders else np.zeros((0, 1))
    labels = np.array([int(f.folder) for f in all_folders], dtype=int)

    # 1) does each folder look like the other folders with the same number?
    folder_checks: List[dict] = []
    folder_vote: Dict[Tuple[str, str], Tuple[Optional[int], int]] = {}
    for i, f in enumerate(all_folders):
        guess, votes = knn_signer(bank[i], bank, labels, cfg.identity_k, exclude=i)
        folder_vote[(f.sentence_key, f.folder)] = (guess, votes)
        folder_checks.append({"sentence_key": f.sentence_key, "folder": f.folder,
                              "knn_signer": guess, "knn_votes": votes, "k": cfg.identity_k,
                              "consistent": guess == int(f.folder), "width": f.width, "height": f.height})

    results: List[VideoSignerMatch] = []
    for skey, vids in videos_by_sentence.items():
        folders = folders_by_sentence.get(skey, [])
        matched: Dict[str, VideoSignerMatch] = {}
        # 2) pair folders with videos of the same sentence
        if folders and vids:
            cost = np.array([[match_cost(f.gray, sigs[v].gray) for v in vids] for f in folders])
            for fi, vi in min_cost_assignment(cost):
                f, v = folders[fi], vids[vi]
                c = float(cost[fi, vi])
                if c > cfg.max_match_cost:
                    continue  # not a convincing pair: fall back to appearance below
                signer = int(f.folder) if f.folder.isdigit() else None
                method, note, ok = "frames", "", True
                guess, votes = folder_vote.get((skey, f.folder), (signer, 0))
                if signer is not None and guess != signer and votes >= cfg.identity_min_votes:
                    ok = False
                    method = "frames+relabel"
                    note = f"folder {f.folder} looks like signer {guess} ({votes}/{cfg.identity_k} votes)"
                    signer = guess
                matched[v] = VideoSignerMatch(v, skey, signer, method, round(c, 4), ok, note)
        # 3) videos without a frame folder: nearest folders by appearance
        for v in vids:
            if v in matched:
                results.append(matched[v])
                continue
            sig = sigs[v]
            if sig.ok and len(bank):
                guess, votes = knn_signer(identity_features(sig.color_mean), bank, labels, cfg.identity_k)
                if votes >= cfg.identity_min_votes:
                    results.append(VideoSignerMatch(v, skey, guess, "appearance", float("nan"), None,
                                                    f"no frame folder; {votes}/{cfg.identity_k} nearest folders"))
                    continue
                results.append(VideoSignerMatch(v, skey, None, "none", float("nan"), None,
                                                "no frame folder and appearance vote inconclusive"))
            else:
                results.append(VideoSignerMatch(v, skey, None, "none", float("nan"), None, "undecodable"))
    return results, folder_checks
