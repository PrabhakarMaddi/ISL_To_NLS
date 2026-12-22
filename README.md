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
| 2 | Alignment correction, 112×112 frame cache, frame sampling, augmentation, Dataset / collate | done; full dataset cached (685 videos) |
| 3 | MediaPipe Holistic landmarks, gap filling, 455-value pose/hand features per frame | done; full dataset extracted (685 videos) |
| 4 | Transformer pose pretraining (CTC) | done; best dev WER 0.69 to 0.80 on the unseen dev signer over 3 seeds (see report) |
| 5 | CNN initialisation | done: MC3_18 with Kinetics-400 weights only (owner's choice, 22 Dec 2026) |
| 6 | SignFlow end-to-end training | code, tests, Colab and Kaggle notebooks ready; on CPU with the CNN frozen (28 epochs observed) it still outputs only blanks. Owner's choice (22 Dec 2026): finish with the pose model, retry RGB on a GPU later |
| 7 | Beam search, test evaluation, `predict(video)` | done for the pose model: beam 2, alpha 0 chosen on dev (WER 0.684); test signer, evaluated once: WER 0.892, detection rate 0.157 |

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
signflow/models/transformer.py Transformer encoder + CTC head (Sec V.C; 2 layers by default)
signflow/models/rgb.py      MC3_18 frame encoder, one 512-value vector per frame (Sec V.A, V.C)
signflow/models/signflow.py the full model: CNN -> Transformer -> CTC (Fig 6)
signflow/eval/metrics.py    WER and detection rate (Sec VI.A)
signflow/eval/decode.py     greedy CTC decoding
signflow/eval/beam.py       CTC prefix beam search with length penalty (Phase 7)
signflow/infer/pose_predict.py  video -> gloss list with the pose model
signflow/train/pose_pretrain.py  Phase 4 training loop (Adam, x0.7 plateau schedule)
scripts/phase4_pretrain_pose.py  runs Phase 4
signflow/train/end_to_end.py  Phase 6 training loop (two LRs, resume)
scripts/phase6_train_signflow.py  runs Phase 6
scripts/phase7_decode_eval.py  Phase 7: tune beam search on dev, evaluate once on test
scripts/predict.py          video(s) -> gloss list (demo and evaluation)
notebooks/                  Colab notebooks for Phase 4 and Phase 6, Kaggle notebook for Phase 6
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
epochs; dev loss and dev WER (greedy) after each epoch; learning rate x0.7
after 8 epochs without dev-loss improvement; stops below 1e-6. Each run
gets a new folder with `log.csv`, `summary.json` and a new
`checkpoints/best_epochNNN.pt` whenever dev WER improves.

**Model size differs from the paper (approved).** The default Transformer
is 2 layers, d_model 128, 4 heads. The paper's 8 layers, d_model 512 either
never left the blank-only output (lr 1e-3) or memorised the five training
signers (best unseen-signer WER 0.85 to 0.89). The comparison runs are in
the Phase 4 section of the report. To run the paper size, override
`{"transformer": {"d_model": 512, "num_layers": 8, "num_heads": 8,
"dim_feedforward": 2048}}`.

## Phase 6: train SignFlow end to end

```
python scripts/phase6_train_signflow.py \
    --manifest .../phase1/audit_xxx/manifest.csv --vocab .../phase1/audit_xxx/vocab.json \
    --frame-cache .../phase2/cache_xxx \
    --pose-checkpoint .../phase4/<run>/checkpoints/best_epochNNN.pt \
    --output-root .../phase6 --device cuda

# after a disconnect, continue the same run:
python scripts/phase6_train_signflow.py --resume .../phase6/<run> --device cuda
```

The model is video frames -> MC3_18 (Kinetics-400 weights) -> Transformer
-> CTC. Pose is not an input: as in the paper (Sec V.B), the pose-pretrained
Transformer encoder is copied in and fine-tuned on the CNN features. CNN LR
1e-4 and Transformer LR 1e-3 (Table 3), batch 4, up to 140 epochs, x0.7
after 8 epochs without dev-loss improvement, stop below 1e-6. Best
checkpoints (by dev WER) are new files; `state_latest.pt` holds the
optimiser state for `--resume`. On a CPU one epoch takes about half an
hour, so use `notebooks/phase6_signflow_colab.ipynb` on a T4.

### What we observed (22 Dec 2026)

* Without a warm-up the CNN features drift away from Kinetics within the
  first epoch and the model gets stuck at all-blank output. With the CNN
  frozen for the first 20 epochs (`cnn_frozen_epochs`, OURS) the loss falls
  from 6.16 to 4.88, but after 20 epochs on CPU the output is still all
  blanks, with augmentation on and off alike.
* The paper's MC3_18 was pretrained on isolated sign videos, which we do not
  have; general Kinetics features seem to carry too little sign information
  without long CNN fine-tuning on a GPU.

## Phase 7: decoding and test evaluation (pose model)

```
python scripts/phase7_decode_eval.py tune --checkpoint .../phase4/<run>/checkpoints/best_epochNNN.pt \
    --manifest .../manifest.csv --pose-cache .../phase3/pose_xxx --eval-indices .../phase2/inference_indices.json
python scripts/phase7_decode_eval.py test --run outputs/phase7/decode_<time> \
    --manifest ... --pose-cache ... --eval-indices ...
```

As in Sec VI.B.2, beam sizes 1 to 10 and length penalty alpha 0 to 2 are
tried on the dev signer only; then the test signer is evaluated once (the
script refuses a second run). Observed: dev WER 0.687 greedy, 0.684 with
beam 2, alpha 0 (no alpha above 0 helped). Test signer 2, 96 videos: WER
0.895 greedy, 0.892 beam (substitutions 0.48, deletions 0.37, insertions
0.04), detection rate 0.157, no sentence fully right. The model learns the
training signers (train WER 0.21) but does not yet generalise to new
signers.

To predict a video: `python scripts/predict.py --video <file> --beam 2`.

### Decisions still open

* The default split (train signers 1, 3, 4, 5, 6; dev 7; test 2) is a
  proposal. Leave-one-signer-out folds are written too.
* Padding: the paper pads every clip to 250 frames (`LoaderConfig.pad_mode
  = "fixed"`, the default). Our clips have at most about 62 frames after
  sampling, so a fixed-250 batch is over 75 % dummy frames. `"longest"`
  gives the same masked result with far less GPU memory; whether we need it
  is measured on the T4 in Phase 6 before changing anything.
