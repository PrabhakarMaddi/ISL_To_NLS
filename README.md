# ISL to gloss: SignFlow reproduction on ISL-CSLRT

Continuous Indian Sign Language recognition from video to an ordered gloss
list, following Geetha et al., *Toward Real-Time Recognition of Continuous
Indian Sign Language: A Multi-Modal Approach Using RGB and Pose*, IEEE Access
13, 2025 (DOI 10.1109/ACCESS.2025.3554618), trained on the Mendeley
ISL-CSLRT corpus.

Scope stops at gloss generation: no sentence generation, translation,
text-to-speech or app.

## Status

| Phase | What | State |
| --- | --- | --- |
| 1 | Dataset audit, gloss vocabulary, signer recovery, signer-independent splits | implemented, tests pass |
| 2 | Alignment correction, 112×112 frame cache, frame sampling, augmentation, Dataset / collate | implemented, tests pass; full-dataset cache not yet run |
| 3 | MediaPipe Holistic landmarks, gap filling, 455-value pose/hand features per frame | implemented, tests pass; full-dataset run not yet done |
| 4 | Transformer pose pretraining (CTC) | code implemented, tests pass; training not yet run |
| 5 | CNN initialisation | not started |
| 6 | SignFlow end-to-end training | not started |
| 7 | Decoding, evaluation, `predict(video)` | not started |

## Where the data lives

The corpus goes in `data/ISL_CSLRT_Corpus/` inside this project folder
(`data/` is git-ignored, so the 8 GB dataset is never committed). Pass that
path as `--dataset-root`, e.g. `--dataset-root data/ISL_CSLRT_Corpus`. The
Phase 1 manifest stores video paths relative to the corpus folder, so moving
the corpus does not invalidate earlier outputs. On Colab, use the corpus's
Google Drive path instead.

## Layout

```
signflow/config.py          every tunable value, with paper citations
signflow/utils/common.py    seeds, natural sort, never-overwrite run folders
signflow/data/inventory.py  file listing and video metadata (read-only)
signflow/data/glosses.py    gloss clean-up, vocabulary (blank = 0), CTC length check
signflow/data/signer_match.py  match each MP4 to its signer folder
signflow/data/splits.py     signer-independent splits and leakage checks
signflow/data/frame_cache.py   aligned 112x112 frames on disk (one .npz per video)
signflow/data/dataset.py    PyTorch Dataset + collate (padding, masks, CTC checks)
signflow/preprocess/video_io.py    decode videos (upright)
signflow/preprocess/alignment.py   ear-based alignment correction (Sec IV, Fig 1)
signflow/preprocess/sampling.py    5-8 fps training / 6 fps inference sampling
signflow/preprocess/augment.py     training augmentations (Sec VI.B.1.c, Fig 7)
scripts/phase1_audit.py     runs Phase 1 end to end
scripts/phase2_cache_frames.py  aligns every usable video and caches 112x112 frames
signflow/pose/skeleton.py   MediaPipe joint numbering, bones, left/right pairs
signflow/pose/extract.py    MediaPipe Holistic (Tasks API) over a video
signflow/pose/interpolate.py   degree-2 polynomial gap filling (Fig 4)
signflow/pose/features.py   per-frame feature vector (Sec V.B, Fig 3, Fig 4)
scripts/phase3_extract_pose.py  landmarks + features for every cached video
signflow/pose/store.py      pose cache file layout
signflow/data/pose_dataset.py  pose sequences with the same frame sampling as RGB
signflow/models/transformer.py 8-layer Transformer encoder + CTC head (Sec V.C, Table 3)
signflow/eval/metrics.py    WER and detection rate (Sec VI.A)
signflow/eval/decode.py     greedy CTC decoding
signflow/train/pose_pretrain.py  Phase 4 training loop (Adam, x0.7 plateau schedule)
scripts/phase4_pretrain_pose.py  runs Phase 4
tests/                      unit tests on a tiny synthetic corpus
```

## Phase 1: run the audit

```
pip install -r requirements.txt
python -m pytest -q tests

# Decode every video once into a cache (resumable; rerun until it exits 0)
python scripts/phase1_audit.py --dataset-root /path/to/ISL_CSLRT_Corpus \
    --cache-dir outputs/phase1_cache --signatures-only --max-seconds 600

# Build the manifest, vocabulary, splits and report in a new folder
python scripts/phase1_audit.py --dataset-root /path/to/ISL_CSLRT_Corpus \
    --output-root outputs/phase1 --cache-dir outputs/phase1_cache
```

On Colab, point `--output-root` and `--cache-dir` at a Google Drive folder
so results persist. Every run writes a new timestamped folder; nothing is
overwritten, and nothing is ever written inside the dataset folder.

## Phase 2: build the aligned frame cache

```
pip install -r requirements.txt
# Linux without a display may also need: apt-get install libegl1 libgles2
python scripts/phase2_cache_frames.py \
    --dataset-root /content/drive/MyDrive/ISL_CSLRT_Corpus \
    --manifest /content/drive/MyDrive/signflow/phase1/audit_xxx/manifest.csv \
    --output-root /content/drive/MyDrive/signflow/phase2
# interrupted? continue the same folder:
python scripts/phase2_cache_frames.py ... --resume /content/drive/MyDrive/signflow/phase2/cache_xxx
```

The MediaPipe pose model is downloaded to `models/mediapipe/` on first use.
About 1.5 s per 1080p video on a CPU; the full cache (685 videos, about
64,500 frames) is roughly 1.3 GB. `previews/signer<k>.jpg` shows, per
signer, the raw frame with the ears marked, the aligned 6 fps frames, and
augmented training frames.

Training reads the cache through `signflow.data.dataset.SignVideoDataset`
(new random 5-8 fps sample and augmentations every epoch; fixed 6 fps
"most similar frame" sample for dev / test) and `Collator`.

## Phase 3: extract pose and hand features

Needs a finished Phase 2 cache, because it reuses the exact alignment of
every video:

```
python scripts/phase3_extract_pose.py \
    --dataset-root /content/drive/MyDrive/ISL_CSLRT_Corpus \
    --frame-cache /content/drive/MyDrive/signflow/phase2/cache_xxx \
    --output-root /content/drive/MyDrive/signflow/phase3 --workers 2
```

Holistic runs on the aligned 720 x 960 frame at 25 fps (about 35 ms per
frame per CPU core). Raw landmarks are stored with NaN where nothing was
detected; the features are stored after gap filling. The feature vector
has 455 values, not the paper's 443: see the report for why.

## Phase 4: pretrain the Transformer on pose

```
python scripts/phase4_pretrain_pose.py \
    --manifest .../phase1/audit_xxx/manifest.csv --vocab .../phase1/audit_xxx/vocab.json \
    --pose-cache .../phase3/pose_xxx --frame-cache .../phase2/cache_xxx \
    --output-root .../phase4 --device cuda
```

CTC on the continuous sentences (Sec V.B). Adam 1e-3, batch 4, up to 140
epochs; dev WER (greedy) after each epoch; learning rate x0.7 after 8
epochs without improvement; stops below 1e-6. Each run gets a new folder
with `log.csv`, `summary.json` and a new `checkpoints/best_epochNNN.pt`
whenever dev WER improves.

### Decisions still open

* The gloss clean-up rules in `signflow/config.py` (`GlossConfig`) are a
  draft. `gloss_changes_DRAFT.csv` lists every label they change. Set
  `rules_approved = True` only after review.
* The default split (train signers 1, 3, 4, 5, 6; dev 7; test 2) is a
  proposal. Leave-one-signer-out folds are written too.
* Padding: the paper pads every clip to 250 frames (`LoaderConfig.pad_mode
  = "fixed"`, the default). Our clips have at most about 62 frames after
  sampling, so a fixed-250 batch is over 75 % dummy frames. `"longest"`
  gives the same masked result with far less GPU memory; whether we need it
  is measured on the T4 in Phase 6 before changing anything.
