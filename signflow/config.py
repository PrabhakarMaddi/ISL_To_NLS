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
    # Default location inside the project folder (the owner keeps the corpus
    # in data/, which .gitignore excludes). Override with --dataset-root.
    root: str = "data/ISL_CSLRT_Corpus"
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

    # Approved by the project owner on 21 Dec 2026 (all 12 changes).
    rules_approved: bool = True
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
class AlignmentConfig:
    """Alignment correction (Sec IV and Fig 1, p.3-4).

    The paper: find the ear midpoint and the ear distance with MediaPipe pose,
    shift the signer to the preferred centre, apply a "scale value", and crop
    to a 4:3 frame of 720 x 960 (Fig 1 shows a 720 x 1280 landscape input
    becoming 720 x 960, i.e. height 720, width 960). Frames then go to
    112 x 112 (Sec IV p.4, Sec VI.B.1.a p.8).
    """

    canvas_height: int = 720  # Sec IV p.4, Fig 1
    canvas_width: int = 960  # Sec IV p.4, Fig 1 (4:3)
    output_size: int = 112  # Sec IV p.4, Sec VI.B.1.a p.8
    # Where the ear midpoint is placed on the 720 x 960 canvas, as a fraction
    # of width / height. x = 0.5 is "the exact center" (Sec IV). The paper
    # gives no number for y. Fig 1 (an illustration) puts the ear line about
    # a third of the way down; Fig 7 (the paper's real training frames) puts
    # it about a quarter of the way down. We use Fig 7's 0.25: with 0.33 the
    # canvas cut off the hands of low signing (18 % of hand detections on
    # our sample videos, found in Phase 3). OURS, from Fig 7.
    target_x_frac: float = 0.5
    target_y_frac: float = 0.25
    # "scale value" (Fig 1 caption). The paper does not say what the target
    # is. OURS: scale every video so the ear distance is this fraction of the
    # canvas height. 0.12 keeps the whole signing space we measured (hands
    # from about 1.2 ear-distances above the ears to 6 below, up to about 5
    # to each side) inside the canvas: 0 % of hand detections cut on the
    # sample, against 5 % with 0.135 (the signers' natural size in the
    # 1080p videos). Portrait clips (signers 1-2) are scaled up to the same
    # body size. Set scale_mode = "height" to only resize the frame height
    # to 720 instead.
    scale_mode: str = "ear_distance"  # "ear_distance" | "height"
    target_ear_distance_frac: float = 0.12
    # Ear positions are measured on this many evenly spaced frames and the
    # median is used for the whole video, so the camera framing does not
    # jitter frame to frame. The paper does not say per frame or per video.
    # OURS.
    probe_frames: int = 15
    min_detections: int = 3  # fewer -> fall back to a plain centre crop
    min_ear_visibility: float = 0.5
    # Pixels outside the original frame (e.g. beside a portrait clip). OURS.
    pad_value: int = 0
    # MediaPipe Tasks pose model. mediapipe>=0.10.30 no longer ships the
    # legacy mp.solutions API, so the Tasks API is used. Landmarks 7 and 8 are
    # the left and right ear. "full" is OURS (the paper does not name a model
    # size).
    pose_model_path: str = "models/mediapipe/pose_landmarker_full.task"
    pose_model_url: str = (
        "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
        "pose_landmarker_full/float16/latest/pose_landmarker_full.task"
    )


@dataclass
class SamplingConfig:
    """Frame sampling (Sec VI.B.1.a-b p.8, Sec V.C p.6, Fig 5 p.7)."""

    # Training: each epoch a target frame rate is drawn from this range, the
    # video is cut into equal segments (actual fps / target fps frames each)
    # and one random frame is taken per segment. Sec VI.B.1.a-b.
    train_fps_range: tuple = (5, 8)
    # The paper says "typically within the range of [5, 8]" without saying
    # whether rates are whole numbers. OURS: draw a real number uniformly.
    train_fps_integer: bool = False
    # Inference: 6 fps and the "most similar frame" of each segment
    # (Sec V.C, Fig 5). The similarity metric is not given. OURS: the frame
    # whose small grayscale thumbnail has the highest cosine similarity to
    # the segment's mean thumbnail.
    inference_fps: int = 6
    similarity_thumb_size: int = 32
    # Videos below 6 fps are rejected at inference (Fig 5 caption).
    min_input_fps: float = 6.0
    max_sequence_length: int = 250  # Sec VI.B.1.d, p.8


@dataclass
class AugmentConfig:
    """Training-only pixel augmentations (Sec VI.B.1.c p.8, Fig 7 p.9,
    Sec VII.B.4 for the horizontal flip).

    Only the rotation range (-4..4 degrees) is given in the paper. Every
    other strength and every probability is OURS: Albumentations defaults,
    except where a default is clearly wrong for a 112 x 112 frame (noted).
    Fig 7 shows dropout holes in different places on consecutive frames, so
    the pixel augmentations are drawn independently for every frame. The
    flip is drawn once per video, because flipping only some frames of one
    sentence would make no sense.
    """

    enabled: bool = True
    p_brightness_contrast: float = 0.5
    p_hue_saturation: float = 0.5
    # Albumentations defaults (hue 20, sat 30, value 20) turned frames
    # bright pink in our preview; Fig 7 row 4 shows mostly mild changes.
    # OURS: about half the defaults.
    hue_shift_limit: int = 10
    sat_shift_limit: int = 20
    val_shift_limit: int = 10
    p_rotate: float = 0.5
    rotate_limit_deg: float = 4.0  # Sec VI.B.1.c
    p_coarse_dropout: float = 0.5
    # Fig 7 row 1 shows several small square holes, roughly 5-8 % of the
    # frame wide. OURS estimate from the figure.
    coarse_dropout_holes: tuple = (4, 10)
    coarse_dropout_size: tuple = (0.05, 0.08)
    p_sun_flare: float = 0.1
    # The Albumentations default radius (400 px) covers a 112 px frame many
    # times over. OURS: 20 px and fewer flare circles, kept in the top half
    # ("in the background", Sec VI.B.1.c).
    sun_flare_radius: int = 20
    sun_flare_circles: tuple = (2, 4)
    p_pixel_dropout: float = 0.5
    pixel_dropout_prob: float = 0.01
    # Fig 7 row 5 shows hazy frames; the text does not name the transform.
    # OURS: Albumentations RandomFog.
    p_fog: float = 0.2
    # Fig 7 row 5 is a light haze; the default (0.3, 1.0) whites out the
    # frame. OURS.
    fog_coef_range: tuple = (0.1, 0.3)
    p_horizontal_flip: float = 0.5  # Sec VII.B.4 (probability OURS)


@dataclass
class LoaderConfig:
    """Batches for the network (Sec VI.B.1.d p.8, Table 3 p.9)."""

    batch_size: int = 4  # Table 3
    # "fixed": pad every video to max_sequence_length (250) with dummy
    # frames, as the paper says. "longest": pad only to the longest video in
    # the batch (OURS; same result for masked models, much less GPU memory).
    pad_mode: str = "fixed"
    pad_value: float = 0.0
    # Pixel normalisation for mc3_18 (torchvision Kinetics-400 weights).
    # The paper does not mention normalisation. OURS: the values the
    # pretrained weights were trained with.
    mean: tuple = (0.43216, 0.394666, 0.37645)
    std: tuple = (0.22803, 0.22145, 0.216989)
    num_workers: int = 2


@dataclass
class PoseConfig:
    """MediaPipe pose and hand features (Sec V.B p.4, Fig 3 p.5, Fig 4 p.6).

    Fig 4: MediaPipe Holistic gives body (x, y, z, visibility) and hand
    (x, y, z) keypoints; frames where a hand was not detected are filled by
    polynomial interpolation of degree 2; features are joint coordinates,
    bone lengths, joint relative positions and joint Euclidean distances for
    the pose and each hand, 443 in total, then a linear layer to 512.
    """

    holistic_model_path: str = "models/mediapipe/holistic_landmarker.task"
    holistic_model_url: str = (
        "https://storage.googleapis.com/mediapipe-models/holistic_landmarker/"
        "holistic_landmarker/float16/latest/holistic_landmarker.task"
    )
    # Upper-body pose joints. Fig 3 boxes joints 0-22 (23 joints: face,
    # shoulders, elbows, wrists and the three hand points per side); Fig 4's
    # text says "22 joint coordinates". We follow the figure. UNCLEAR.
    pose_joints: tuple = tuple(range(23))
    # "Left hand to right-hand palm, left hand to right-hand elbow, left palm
    # to left shoulder, and right palm to right shoulder" (Sec V.B), drawn on
    # pose joints in Fig 3: wrists 15/16, elbows 13/14, shoulders 11/12.
    # MediaPipe "left" means the signer's own left.
    distance_pairs: tuple = ((15, 16), (15, 14), (15, 11), (16, 12))
    # Missing values: degree-2 polynomial (Fig 4). Fig 4's plots stay at 0
    # before the first and after the last detection, so only gaps between
    # two detections are filled and the rest is set to fill_value.
    interpolation_order: int = 2
    fill_value: float = 0.0
    # Holistic runs in VIDEO mode (tracking between frames), like the legacy
    # Holistic solution's default. Confidence thresholds: MediaPipe defaults.
    min_pose_detection_confidence: float = 0.5
    min_hand_landmarks_confidence: float = 0.5


@dataclass
class TransformerConfig:
    """Sequence model (Sec V.C p.5, Sec VI.B.2 p.8, Table 3 p.9, Fig 4 p.6)."""

    # DEVIATION (approved by the project owner on 21 Dec 2026: "We can change
    # the architecture"). The paper uses d_model 512, 8 layers, 8 heads
    # (Sec VI.B.2, Fig 4, Table 3). On ISL-CSLRT (5 training signers) that
    # size either never left the blank-only output (lr 1e-3) or memorised the
    # training signers (best unseen-signer WER 0.85-0.89). A 2-layer d=128
    # model reached 0.69 (Phase 4 report). Paper values: 512 / 8 / 8 / 2048.
    d_model: int = 128
    num_layers: int = 2
    num_heads: int = 4
    dropout: float = 0.1  # Sec VI.B.2, Table 3
    # Feed-forward width is not given in the paper. OURS: 4 x d_model, the
    # ratio used by the Transformer paper the authors cite ([24]).
    dim_feedforward: int = 512
    # "each encoder operation is followed by residual addition and
    # normalization" (Sec V p.4): post-norm, PyTorch's norm_first=False.
    norm_first: bool = False
    # Fig 4 (pose pretraining) shows a positional encoding; the paper trains
    # the final model with and without one (Sec V.C, Table 4). "sinusoidal"
    # or "none". The paper does not say which absolute encoding; OURS:
    # the sinusoidal one from [24].
    positional_encoding: str = "sinusoidal"
    xavier_init: bool = True  # Sec VI.B.2


@dataclass
class PosePretrainConfig:
    """Phase 4: Transformer pretraining on pose features with CTC.

    Sec V.B says the Transformer is pretrained on the continuous dataset's
    pose estimates "with CTC loss"; Fig 4 and Sec VI.B.2 instead show
    isolated-word classification. ISL-CSLRT has no isolated-sign videos, so
    only the CTC reading is possible with our data.
    """

    learning_rate: float = 1e-3  # Table 3 (Transformer)
    optimizer: str = "adam"  # Table 3
    batch_size: int = 4  # Table 3
    max_epochs: int = 140  # Table 3
    # Sec VI.B.2: x0.7 after 8 evaluations without improvement; stop below 1e-6.
    lr_factor: float = 0.7
    lr_patience: int = 8
    min_lr: float = 1e-6
    # Metric for the LR schedule. The "optimized metric" is not named.
    # OURS: dev CTC loss. Dev WER stays at 1.0 for the first epochs (blank
    # output), so monitoring it cut the LR before learning began.
    monitor: str = "dev_loss"
    # Metric that picks the saved best checkpoint. OURS: dev WER with greedy
    # decoding (Sec VI.B.2 decodes greedily during validation). Best WER
    # comes much later than best loss, so the two are kept separate.
    checkpoint_metric: str = "dev_wer"
    # Mirror the pose (left <-> right, x -> 1 - x) for half the training
    # clips, matching the RGB horizontal flip (Sec VII.B.4). OURS for pose.
    p_mirror: float = 0.5
    # Not in the paper. None = off.
    grad_clip_norm: Optional[float] = None
    # Linear learning-rate warm-up over this many optimiser steps. Not in the
    # paper (0 = off, the paper setting). The Transformer paper it cites [24]
    # uses warm-up; see the Phase 4 report for why it may be needed.
    warmup_steps: int = 0
    # Standardise every pose feature with the training-set mean / std. Not in
    # the paper (False = raw values, the paper setting).
    standardize_features: bool = False
    use_amp: bool = True  # mixed precision on GPU (project requirement)
    output_root: str = "outputs/phase4"


@dataclass
class RGBConfig:
    """Phase 5: the frame encoder (Sec V.A p.4, Sec V.C p.5, Fig 2, Fig 6).

    The paper starts from MC3_18 "already pre-trained on an action
    recognition dataset" (Sec V.A) and then pretrains it on isolated signs.
    ISL-CSLRT has no isolated signs. Project owner's choice (21 Dec 2026,
    Phase 5 card, recommended option): Kinetics-400 weights only; Phase 6
    fine-tunes the network on our sentences.
    """

    backbone: str = "mc3_18"  # Sec V.A; R3D_18 is named once (Sec V.C) but not used
    # "kinetics400": torchvision's MC3_18_Weights.KINETICS400_V1 (downloaded
    # on first use). "none": random weights (tests only). Any other value is
    # read as a path to a saved encoder state_dict (e.g. a later
    # isolated-sign pretraining run).
    weights: str = "kinetics400"
    # False = fine-tune the CNN in Phase 6 with its own LR (Table 3: 1e-4).
    freeze: bool = False
    learning_rate: float = 1e-4  # Table 3 (CNN)


@dataclass
class EndToEndConfig:
    """Phase 6: SignFlow training, CNN + Transformer + CTC on RGB
    (Sec V.C p.5, Sec VI.B.2 p.8-9, Table 3 p.9)."""

    transformer_learning_rate: float = 1e-3  # Table 3 (CNN LR: RGBConfig.learning_rate)
    batch_size: int = 4  # Table 3
    max_epochs: int = 140  # Table 3
    lr_factor: float = 0.7  # Sec VI.B.2
    lr_patience: int = 8
    min_lr: float = 1e-6  # stop when the Transformer LR falls below this
    # As in Phase 4: the LR schedule follows dev loss, the saved best
    # checkpoint follows dev WER (OURS; the paper does not name the metric).
    monitor: str = "dev_loss"
    checkpoint_metric: str = "dev_wer"
    # Phase 4 checkpoint whose Transformer encoder initialises this model
    # (Sec V.B). None = no pose pretraining (Table 4's "no pretraining" rows).
    pose_checkpoint: Optional[str] = None
    # Also copy the pose model's output layer (same vocabulary). The paper
    # does not say. OURS: True.
    load_pretrained_head: bool = True
    # Keep the CNN frozen (weights and BatchNorm statistics) for this many
    # epochs, training only the Transformer side, then fine-tune everything.
    # Not in the paper (0 = paper). OURS, default 20: the first Colab run with 0 stayed
    # at the all-blank output for 18 epochs: with Adam, LR 1e-4 moves every
    # pretrained CNN weight by up to 1e-4 per step while the new input layer
    # is still random. Frozen Kinetics features did train (Phase 5 probe).
    cnn_frozen_epochs: int = 20
    grad_clip_norm: Optional[float] = None  # not in the paper
    use_amp: bool = True  # mixed precision on GPU (project requirement)
    output_root: str = "outputs/phase6"


@dataclass
class Phase2Config:
    """Where the aligned 112 x 112 frame cache goes."""

    output_root: str = "outputs/phase2"
    # Store every decoded frame (25 fps) so the training sampler can still
    # pick a random frame inside each segment. OURS: compressed uint8 .npz
    # per video.
    compress: bool = True
    preview_videos_per_signer: int = 1


@dataclass
class SignFlowConfig:
    """All settings. (Named Phase1Config in Phase 1; that name still works.)"""

    dataset: DatasetConfig = field(default_factory=DatasetConfig)
    signer_match: SignerMatchConfig = field(default_factory=SignerMatchConfig)
    gloss: GlossConfig = field(default_factory=GlossConfig)
    split: SplitConfig = field(default_factory=SplitConfig)
    sampling: SamplingConfig = field(default_factory=SamplingConfig)
    alignment: AlignmentConfig = field(default_factory=AlignmentConfig)
    augment: AugmentConfig = field(default_factory=AugmentConfig)
    loader: LoaderConfig = field(default_factory=LoaderConfig)
    phase2: Phase2Config = field(default_factory=Phase2Config)
    pose: PoseConfig = field(default_factory=PoseConfig)
    rgb: RGBConfig = field(default_factory=RGBConfig)
    transformer: TransformerConfig = field(default_factory=TransformerConfig)
    pose_pretrain: PosePretrainConfig = field(default_factory=PosePretrainConfig)
    end_to_end: EndToEndConfig = field(default_factory=EndToEndConfig)
    seed: int = 42
    # Every run writes to a NEW sub-folder of this directory.
    output_root: str = "outputs/phase1"

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)

    def save(self, path: Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2, default=list))


Phase1Config = SignFlowConfig  # backwards compatible name


def load_config(overrides: Optional[dict] = None) -> SignFlowConfig:
    """Return the default config, optionally updated from a nested dict
    (e.g. parsed from a JSON file)."""
    cfg = SignFlowConfig()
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
