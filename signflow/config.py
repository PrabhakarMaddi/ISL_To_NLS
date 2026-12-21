"""Central configuration for the SignFlow reproduction.

Every tunable value lives here so that experiments are reproducible and
nothing is hard-coded inside the modules. Values taken from the paper carry a
comment pointing to the section / table they come from:

    Geetha et al., "Toward Real-Time Recognition of Continuous Indian Sign
    Language: A Multi-Modal Approach Using RGB and Pose", IEEE Access 13, 2025.
    DOI 10.1109/ACCESS.2025.3554618

Values marked "OURS" are choices we had to make because the paper does not
specify them or because our dataset (Mendeley ISL-CSLRT) differs from the
paper's. They are documented in the compatibility report.
"""

from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional


@dataclass
class DatasetConfig:
    """Where the raw ISL-CSLRT corpus lives and how it is laid out."""

    # Root folder that contains Videos_Sentence_Level, Frames_Sentence_Level, ...
    # The raw dataset is only ever READ. Nothing is written inside it.
    root: str = "ISL_CSLRT_Corpus"
    videos_dir: str = "Videos_Sentence_Level"
    sentence_frames_dir: str = "Frames_Sentence_Level"
    word_frames_dir: str = "Frames_Word_Level"
    gloss_csv: str = "corpus_csv_files/ISL Corpus sign glosses.csv"
    video_extensions: tuple = (".mp4",)
    image_extensions: tuple = (".jpg", ".jpeg", ".png")
    # Files Windows leaves behind; never treated as data.
    ignored_files: tuple = ("thumbs.db", "desktop.ini", ".ds_store")

    # Folder names on disk that do not match the sentence text in the gloss
    # CSV (found during the dataset inspection). key = folder name (lower
    # case, spaces collapsed), value = sentence text in the gloss CSV.
    sentence_aliases: Dict[str, str] = field(
        default_factory=lambda: {
            "which collegeschool are you from": "which college school are you from",
        }
    )

    # Number of signers. Folder "1".."7" under each sentence in
    # Frames_Sentence_Level is one signer (verified visually during the
    # inspection; the audit re-checks it automatically).
    num_signers: int = 7

    # Videos longer than this are flagged (one 180 s file exists).
    max_reasonable_duration_s: float = 20.0


@dataclass
class SignerMatchConfig:
    """Matching every MP4 to its frame folder to recover the signer id. OURS.

    The videos carry no signer label, but the pre-extracted frame folders do
    (folder number = signer). Each folder's frames were cut from one of the
    sentence's videos, so we compare tiny grayscale thumbnails and pick the
    assignment of folders to videos with the lowest total distance.
    """

    thumb_size: int = 24  # thumbnails are thumb_size x thumb_size grayscale
    video_frame_stride: int = 1  # use every n-th decoded video frame
    max_folder_frames: int = 12  # frames per folder used for matching
    # A match whose mean distance (0..1 scale) is above this is flagged.
    max_match_cost: float = 0.08
    # Signer identity from appearance: k nearest frame folders vote.
    identity_k: int = 3
    identity_min_votes: int = 2
    num_workers: int = 4


@dataclass
class GlossConfig:
    """Gloss clean-up and vocabulary. OURS (the paper's corpus is different).

    The rules below are a DRAFT proposed in Phase 1. They change labels, so
    they must be approved by the project owner before training. Until then
    `rules_approved` stays False and every output is marked as draft.
    """

    rules_approved: bool = False
    # Whole-token replacements. A value with spaces becomes several tokens.
    token_replacements: Dict[str, str] = field(
        default_factory=lambda: {
            "CONGRATULATIIONS": "CONGRATULATIONS",  # typo in the CSV
            "DONOT": "DO NOT",  # three spellings of the same phrase
            "DONT": "DO NOT",
            "(AGE)": "<AGE>",  # placeholder: signer shows an age
            "XXXXXXXX": "<NAME>",  # placeholder: signer fingerspells a name
        }
    )
    # Characters removed from gloss text before splitting into tokens.
    strip_characters: str = ".,;:!?\"'"
    blank_token: str = "<blank>"  # CTC blank, always index 0
    blank_index: int = 0


@dataclass
class SplitConfig:
    """Signer-independent split. OURS (the paper does not describe its split).

    Whole signers are held out so that no person in dev/test is seen in
    training. Signers 1-2 are the native signers (portrait 240x320 videos),
    3-7 the student volunteers (landscape 1920x1080).
    """

    train_signers: List[int] = field(default_factory=lambda: [1, 3, 4, 5, 6])
    dev_signers: List[int] = field(default_factory=lambda: [7])
    test_signers: List[int] = field(default_factory=lambda: [2])
    # Also write leave-one-signer-out folds (test = one signer, dev = the next).
    write_loso_folds: bool = True


@dataclass
class SamplingConfig:
    """Frame-rate values from the paper, used here only for CTC feasibility
    checks. The samplers themselves are built in Phase 2."""

    train_fps_range: tuple = (5, 8)  # Sec VI.B.1.a, p.8
    inference_fps: int = 6  # Sec V.C p.6, Fig 5 p.7
    max_sequence_length: int = 250  # Sec VI.B.1.d, p.8


@dataclass
class Phase1Config:
    dataset: DatasetConfig = field(default_factory=DatasetConfig)
    signer_match: SignerMatchConfig = field(default_factory=SignerMatchConfig)
    gloss: GlossConfig = field(default_factory=GlossConfig)
    split: SplitConfig = field(default_factory=SplitConfig)
    sampling: SamplingConfig = field(default_factory=SamplingConfig)
    seed: int = 42
    # Every run writes to a NEW sub-folder of this directory.
    output_root: str = "outputs/phase1"

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)

    def save(self, path: Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2, default=list))


def load_config(overrides: Optional[dict] = None) -> Phase1Config:
    """Return the default config, optionally updated from a nested dict
    (e.g. parsed from a JSON file)."""
    cfg = Phase1Config()
    if not overrides:
        return cfg
    for section, values in overrides.items():
        target = getattr(cfg, section)
        if dataclasses.is_dataclass(target):
            for key, value in values.items():
                if not hasattr(target, key):
                    raise KeyError(f"Unknown config key {section}.{key}")
                setattr(target, key, value)
        else:
            setattr(cfg, section, values)
    return cfg
