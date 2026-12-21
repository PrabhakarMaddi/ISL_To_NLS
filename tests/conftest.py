"""Builds a tiny fake ISL-CSLRT corpus so every module can be tested
without the real 8.6 GB dataset."""

import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

SIGNER_COLORS = {1: (40, 40, 200), 2: (40, 200, 40), 3: (200, 40, 40)}


def _write_video(path: Path, color, seed: int, n_frames: int = 30, size=(64, 48), signer: int = 1):
    """A moving bright square on a signer-coloured background."""
    rng = np.random.default_rng(seed)
    w, h = size
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 25, (w, h))
    assert vw.isOpened()
    frames = []
    x0, y0 = rng.integers(0, w - 16), rng.integers(0, h - 16)
    dx, dy = rng.integers(-2, 3), rng.integers(-2, 3)
    for t in range(n_frames):
        img = np.full((h, w, 3), color, np.uint8)
        # signer-specific "clothing": a coloured block whose place depends on the signer
        img[h // 2:, (signer - 1) * 18:(signer - 1) * 18 + 22] = (color[2], color[0], 90)
        x = int(np.clip(x0 + dx * t, 0, w - 16)); y = int(np.clip(y0 + dy * t, 0, h - 16))
        img[y:y + 16, x:x + 16] = 255
        img[: 4 + (seed % 20), :] = 0  # recording-specific band
        vw.write(img)
        frames.append(img)
    vw.release()
    return frames


@pytest.fixture()
def fake_corpus(tmp_path: Path) -> Path:
    root = tmp_path / "ISL_CSLRT_Corpus"
    sentences = {"i am hungry": "I HUNGRY", "do not worry": "DONOT WORRY.",
                 "which college school are you from": "WHICH COLLEGE SCHOOL YOU FROM"}
    folder_names = {"i am hungry": "i am hungry", "do not worry": "do not worry",
                    "which college school are you from": "which collegeschool are you from"}
    (root / "corpus_csv_files").mkdir(parents=True)
    with open(root / "corpus_csv_files" / "ISL Corpus sign glosses.csv", "w") as fh:
        fh.write("Sentence,SIGN GLOSSES\n")
        for s, g in sentences.items():
            fh.write(f"{s},{g}\n")
    seed = 0
    for s, folder in folder_names.items():
        vdir = root / "Videos_Sentence_Level" / folder
        vdir.mkdir(parents=True)
        # write videos in an order unrelated to signer number
        for signer in (3, 1, 2):
            seed += 1
            frames = _write_video(vdir / f"clip_{seed}.mp4", SIGNER_COLORS[signer], seed, signer=signer)
            fdir = root / "Frames_Sentence_Level" / folder / str(signer)
            fdir.mkdir(parents=True)
            for k, idx in enumerate(range(0, len(frames), 4), start=1):
                cv2.imwrite(str(fdir / f"{folder} ({k}).jpg"), frames[idx])
            (fdir / "Thumbs.db").write_bytes(b"x")
    wdir = root / "Frames_Word_Level" / "HUNGRY"
    wdir.mkdir(parents=True)
    cv2.imwrite(str(wdir / "HUNGRY (1).jpg"), np.zeros((8, 8, 3), np.uint8))
    return root
