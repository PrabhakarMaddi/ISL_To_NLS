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
| 2 | Video preprocessing and frame sampling | not started |
| 3 | MediaPipe pose and hand features | not started |
| 4 | Transformer pose pretraining (CTC) | not started |
| 5 | CNN initialisation | not started |
| 6 | SignFlow end-to-end training | not started |
| 7 | Decoding, evaluation, `predict(video)` | not started |

## Layout

```
signflow/config.py          every tunable value, with paper citations
signflow/utils/common.py    seeds, natural sort, never-overwrite run folders
signflow/data/inventory.py  file listing and video metadata (read-only)
signflow/data/glosses.py    gloss clean-up, vocabulary (blank = 0), CTC length check
signflow/data/signer_match.py  match each MP4 to its signer folder
signflow/data/splits.py     signer-independent splits and leakage checks
scripts/phase1_audit.py     runs Phase 1 end to end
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

### Decisions still open

* The gloss clean-up rules in `signflow/config.py` (`GlossConfig`) are a
  draft. `gloss_changes_DRAFT.csv` lists every label they change. Set
  `rules_approved = True` only after review.
* The default split (train signers 1, 3, 4, 5, 6; dev 7; test 2) is a
  proposal. Leave-one-signer-out folds are written too.
