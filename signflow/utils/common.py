"""Small helpers shared by every phase."""

from __future__ import annotations

import os
import random
import re
from datetime import datetime
from pathlib import Path

import numpy as np


def set_seed(seed: int) -> None:
    """Fix every random number generator we use so runs are repeatable."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:  # torch is not needed in Phase 1 but later phases use this helper
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except ImportError:
        pass


def natural_key(text: str):
    """Sort key so that 'frame (2)' comes before 'frame (10)'.

    Plain string sorting puts '(10)' before '(2)', which would scramble the
    temporal order of the extracted frames.
    """
    return [int(tok) if tok.isdigit() else tok.lower() for tok in re.split(r"(\d+)", text)]


def normalize_sentence_key(text: str) -> str:
    """Lower-case, trim and collapse whitespace so folder names and CSV
    sentences can be compared."""
    return re.sub(r"\s+", " ", str(text)).strip().lower()


def new_run_dir(root: str | Path, name: str = "run") -> Path:
    """Create a brand-new, timestamped output folder.

    Never returns an existing folder, so earlier results are never
    overwritten.
    """
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    candidate = root / f"{name}_{stamp}"
    suffix = 1
    while candidate.exists():
        candidate = root / f"{name}_{stamp}_{suffix}"
        suffix += 1
    candidate.mkdir(parents=True)
    return candidate
