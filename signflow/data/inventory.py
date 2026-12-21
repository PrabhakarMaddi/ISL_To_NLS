"""Phase 1: list every file in the ISL-CSLRT corpus and read video metadata.

Nothing here modifies the dataset. All functions only read.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import cv2

from signflow.config import DatasetConfig
from signflow.utils.common import natural_key, normalize_sentence_key


@dataclass
class VideoRecord:
    sentence_dir: str  # folder name exactly as on disk
    sentence_key: str  # normalized sentence text (matches the gloss CSV)
    relpath: str  # path relative to the dataset root
    file_size: int


@dataclass
class FrameSequence:
    sentence_dir: str
    sentence_key: str
    folder: str  # "1".."7" = signer folder
    frames: List[str] = field(default_factory=list)  # relpaths, natural order

    @property
    def num_frames(self) -> int:
        return len(self.frames)


@dataclass
class VideoProbe:
    relpath: str
    ok: bool
    error: str = ""
    width: int = 0  # after the rotation flag is applied (as displayed)
    height: int = 0
    fps: float = 0.0
    frame_count_header: int = 0  # what the container claims
    duration_s: float = 0.0
    orientation_deg: int = 0  # rotation flag stored in the file

    def as_dict(self) -> dict:
        return asdict(self)


def _is_ignored(path: Path, cfg: DatasetConfig) -> bool:
    return path.name.lower() in cfg.ignored_files


def sentence_key_for_dir(dir_name: str, cfg: DatasetConfig) -> str:
    key = normalize_sentence_key(dir_name)
    return normalize_sentence_key(cfg.sentence_aliases.get(key, key))


def scan_videos(root: Path, cfg: DatasetConfig) -> List[VideoRecord]:
    base = root / cfg.videos_dir
    records: List[VideoRecord] = []
    if not base.is_dir():
        return records
    for sdir in sorted((p for p in base.iterdir() if p.is_dir()), key=lambda p: natural_key(p.name)):
        for f in sorted(sdir.iterdir(), key=lambda p: natural_key(p.name)):
            if f.is_file() and not _is_ignored(f, cfg) and f.suffix.lower() in cfg.video_extensions:
                records.append(
                    VideoRecord(
                        sentence_dir=sdir.name,
                        sentence_key=sentence_key_for_dir(sdir.name, cfg),
                        relpath=f.relative_to(root).as_posix(),
                        file_size=f.stat().st_size,
                    )
                )
    return records


def scan_frame_sequences(root: Path, cfg: DatasetConfig) -> List[FrameSequence]:
    base = root / cfg.sentence_frames_dir
    seqs: List[FrameSequence] = []
    if not base.is_dir():
        return seqs
    for sdir in sorted((p for p in base.iterdir() if p.is_dir()), key=lambda p: natural_key(p.name)):
        for fdir in sorted((p for p in sdir.iterdir() if p.is_dir()), key=lambda p: natural_key(p.name)):
            frames = sorted(
                (
                    f.relative_to(root).as_posix()
                    for f in fdir.iterdir()
                    if f.is_file() and not _is_ignored(f, cfg) and f.suffix.lower() in cfg.image_extensions
                ),
                key=natural_key,
            )
            seqs.append(
                FrameSequence(
                    sentence_dir=sdir.name,
                    sentence_key=sentence_key_for_dir(sdir.name, cfg),
                    folder=fdir.name,
                    frames=frames,
                )
            )
    return seqs


def scan_word_images(root: Path, cfg: DatasetConfig) -> Dict[str, List[str]]:
    base = root / cfg.word_frames_dir
    words: Dict[str, List[str]] = {}
    if not base.is_dir():
        return words
    for wdir in sorted((p for p in base.iterdir() if p.is_dir()), key=lambda p: natural_key(p.name)):
        words[wdir.name] = sorted(
            (
                f.relative_to(root).as_posix()
                for f in wdir.iterdir()
                if f.is_file() and not _is_ignored(f, cfg) and f.suffix.lower() in cfg.image_extensions
            ),
            key=natural_key,
        )
    return words


def count_ignored_files(root: Path, cfg: DatasetConfig) -> int:
    return sum(1 for p in root.rglob("*") if p.is_file() and _is_ignored(p, cfg))


def probe_video(path: Path, relpath: Optional[str] = None, decode_first: bool = True) -> VideoProbe:
    """Read container metadata with OpenCV (no full decode).

    OpenCV applies the file's rotation flag by default, so width/height are
    as the video is displayed (the 320x240 phone clips become 240x320).
    """
    rel = relpath or str(path)
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            return VideoProbe(relpath=rel, ok=False, error="cannot open")
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        orient = int(cap.get(cv2.CAP_PROP_ORIENTATION_META) or 0)
        if not decode_first:  # header only; size as stored (before rotation)
            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
            return VideoProbe(relpath=rel, ok=True, width=w, height=h, fps=fps, frame_count_header=n,
                              duration_s=(n / fps) if fps > 0 else 0.0, orientation_deg=orient)
        ok, frame = cap.read()
        if not ok or frame is None:
            return VideoProbe(relpath=rel, ok=False, error="cannot decode first frame", fps=fps,
                              frame_count_header=n, orientation_deg=orient)
        h, w = frame.shape[:2]
        return VideoProbe(
            relpath=rel,
            ok=True,
            width=w,
            height=h,
            fps=fps,
            frame_count_header=n,
            duration_s=(n / fps) if fps > 0 else 0.0,
            orientation_deg=orient,
        )
    finally:
        cap.release()
