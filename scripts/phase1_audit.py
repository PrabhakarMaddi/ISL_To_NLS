"""Phase 1: dataset audit, gloss vocabulary, signer recovery and splits.

Reads the ISL-CSLRT corpus (never writes into it) and creates a NEW folder
under --output-root containing:

    inventory_summary.json      counts of every file type
    videos.csv                  one row per MP4 with metadata + decode check
    frame_sequences.csv         one row per pre-extracted frame folder
    word_images.csv             isolated-word image counts per class
    gloss_changes_DRAFT.csv     every proposed label change, for approval
    vocab.json                  gloss <-> id map (blank = 0)
    folder_identity_check.csv   does folder number = same person everywhere?
    manifest.csv                the table later phases load (one row per video)
    splits/default.csv          signer-independent train/dev/test
    splits/loso_fold_<k>.csv    leave-one-signer-out folds
    audit_report.md             human-readable summary of all checks
    config.json                 exact configuration used

Typical use (Colab or local):

    python scripts/phase1_audit.py --dataset-root /path/to/ISL_CSLRT_Corpus \
        --output-root outputs/phase1 --cache-dir outputs/phase1_cache

Decoding all 687 videos takes a while. The per-video results are cached in
--cache-dir, so if the run is interrupted just start it again. With
--signatures-only --max-seconds N it stops cleanly after about N seconds.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from signflow.config import load_config  # noqa: E402
from signflow.data import glosses as G  # noqa: E402
from signflow.data import inventory as inv  # noqa: E402
from signflow.data import signer_match as sm  # noqa: E402
from signflow.data import splits as sp  # noqa: E402
from signflow.utils.common import new_run_dir, set_seed  # noqa: E402


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset-root", required=True, help="Folder that contains Videos_Sentence_Level etc.")
    p.add_argument("--output-root", default=None, help="Parent folder for the new run folder")
    p.add_argument("--cache-dir", default=None, help="Where per-video decode results are cached")
    p.add_argument("--config-json", default=None, help="Optional JSON file with config overrides")
    p.add_argument("--workers", type=int, default=None)
    p.add_argument("--signatures-only", action="store_true",
                   help="Only decode videos into the cache (resumable), then exit")
    p.add_argument("--max-seconds", type=float, default=None,
                   help="With --signatures-only: stop after roughly this many seconds")
    return p.parse_args(argv)


def load_probes(root, videos, cache_dir, max_seconds=None, start=None):
    """Container metadata per video, cached in cache_dir/probes.json."""
    path = cache_dir / "probes.json"
    cached = json.loads(path.read_text()) if path.exists() else {}
    out = {}
    for v in videos:
        key = f"{v.relpath}|{v.file_size}"
        if key not in cached:
            if max_seconds and time.time() - start > max_seconds:
                break
            cached[key] = inv.probe_video(root / v.relpath, v.relpath, decode_first=False).as_dict()
        out[v.relpath] = inv.VideoProbe(**cached[key])
    cache_dir.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(cached))
    tmp.replace(path)
    return out


def run_signatures_only(root, videos, seqs, cfg, cache_dir, max_seconds):
    """Fill the cache (videos first, then frame folders); resumable."""
    start = time.time()
    todo = [v.relpath for v in videos if not sm._cache_path(cache_dir, v.relpath).exists()]
    print(f"videos: {len(videos) - len(todo)} cached, {len(todo)} to decode")
    batch = max(cfg.signer_match.num_workers, 1) * 2
    done = 0
    for i in range(0, len(todo), batch):
        if max_seconds and time.time() - start > max_seconds:
            break
        sm.compute_video_signatures(root, todo[i:i + batch], cfg.signer_match, cache_dir)
        done += len(todo[i:i + batch])
    remaining = len(todo) - done
    print(f"videos decoded this run: {done}; remaining: {remaining}")
    f_todo = [s for s in seqs if s.frames]
    f_done = 0
    for s in f_todo:
        if max_seconds and time.time() - start > max_seconds:
            break
        sm.folder_signature(root, s.sentence_key, s.folder, s.frames, cfg.signer_match, cache_dir)
        f_done += 1
    print(f"frame folders processed this run: {f_done} of {len(f_todo)}")
    probes = load_probes(root, videos, cache_dir, max_seconds, start)
    print(f"video headers cached: {len(probes)} of {len(videos)}")
    return remaining + (len(f_todo) - f_done) + (len(videos) - len(probes))


def main(argv=None) -> int:
    args = parse_args(argv)
    overrides = json.loads(Path(args.config_json).read_text()) if args.config_json else None
    cfg = load_config(overrides)
    if args.workers:
        cfg.signer_match.num_workers = args.workers
    set_seed(cfg.seed)

    root = Path(args.dataset_root).resolve()
    if not (root / cfg.dataset.videos_dir).is_dir():
        raise SystemExit(f"{root} does not contain {cfg.dataset.videos_dir}")
    cache_dir = Path(args.cache_dir or (Path(args.output_root or cfg.output_root).parent / "phase1_cache"))
    cache_dir = cache_dir.resolve()
    if cache_dir == root or root in cache_dir.parents:
        raise SystemExit("Refusing to write the cache inside the raw dataset folder")

    # ---------------------------------------------------------- inventory
    videos = inv.scan_videos(root, cfg.dataset)
    seqs = inv.scan_frame_sequences(root, cfg.dataset)
    if args.signatures_only:
        remaining = run_signatures_only(root, videos, seqs, cfg, cache_dir, args.max_seconds)
        return 0 if remaining == 0 else 3

    out = new_run_dir(args.output_root or cfg.output_root, "audit")
    cfg.save(out / "config.json")
    print(f"Writing results to {out}")

    words = inv.scan_word_images(root, cfg.dataset)
    n_ignored = inv.count_ignored_files(root, cfg.dataset)

    # ---------------------------------------------------------- glosses
    gloss_rows = G.load_gloss_csv(root / cfg.dataset.gloss_csv)
    changes = G.describe_changes(gloss_rows, cfg.gloss)
    pd.DataFrame([c.__dict__ for c in changes]).to_csv(out / "gloss_changes_DRAFT.csv", index=False)
    gloss_by_sentence = G.gloss_table_by_sentence(gloss_rows, cfg.gloss)
    vocab = G.Vocabulary([t for toks in gloss_by_sentence.values() for t in toks],
                         cfg.gloss.blank_token, cfg.gloss.blank_index)
    (out / "vocab.json").write_text(vocab.to_json())
    # round-trip check of the vocabulary mapping
    for toks in gloss_by_sentence.values():
        assert vocab.decode(vocab.encode(toks)) == toks, "vocabulary round-trip failed"

    # ---------------------------------------------------------- video decode
    sigs = sm.compute_video_signatures(root, [v.relpath for v in videos], cfg.signer_match, cache_dir)
    probes = load_probes(root, videos, cache_dir)

    # ---------------------------------------------------------- signer match
    videos_by_sentence = defaultdict(list)
    for v in videos:
        videos_by_sentence[v.sentence_key].append(v.relpath)
    folders_by_sentence = defaultdict(list)
    for s in seqs:
        if s.frames:
            folders_by_sentence[s.sentence_key].append(
                sm.folder_signature(root, s.sentence_key, s.folder, s.frames, cfg.signer_match, cache_dir))
    matches, folder_checks = sm.match_videos_to_signers(videos_by_sentence, folders_by_sentence, sigs,
                                                        cfg.signer_match)
    pd.DataFrame(folder_checks).to_csv(out / "folder_identity_check.csv", index=False)
    match_by = {m.relpath: m for m in matches}

    # ---------------------------------------------------------- manifest
    rows = []
    for v in videos:
        p, s, m = probes[v.relpath], sigs[v.relpath], match_by[v.relpath]
        toks = gloss_by_sentence.get(v.sentence_key)
        fps = p.fps or 0.0
        dur = s.decoded_frames / fps if fps else 0.0
        # CTC feasibility at the slowest sampling rate used by the paper
        min_fps = min(cfg.sampling.train_fps_range)
        steps_min_fps = int(dur * min_fps)
        need = G.ctc_min_input_length(toks) if toks else None
        flags = []
        if not s.ok:
            flags.append("decode_error:" + s.error)
        if toks is None:
            flags.append("no_gloss")
        if dur > cfg.dataset.max_reasonable_duration_s:
            flags.append(f"too_long_{dur:.0f}s")
        if m.signer is None:
            flags.append("no_signer")
        elif m.method != "frames":
            flags.append("signer_" + m.method)
        if need is not None and steps_min_fps < need:
            flags.append("too_short_for_ctc")
        if int(dur * cfg.sampling.train_fps_range[1]) > cfg.sampling.max_sequence_length:
            flags.append("over_max_len")
        hard = [f for f in flags if f.startswith(("decode_error", "no_gloss", "too_long", "no_signer",
                                                  "too_short_for_ctc"))]
        rows.append({
            "video": v.relpath, "sentence_dir": v.sentence_dir, "sentence": v.sentence_key,
            "gloss": " ".join(toks) if toks else "", "gloss_ids": " ".join(map(str, vocab.encode(toks))) if toks else "",
            "num_glosses": len(toks) if toks else 0, "signer": m.signer, "signer_method": m.method, "signer_note": m.note,
            "match_cost": m.cost, "width": s.width or p.width, "height": s.height or p.height,
            "orientation_deg": p.orientation_deg, "fps": fps, "frames_header": p.frame_count_header,
            "frames_decoded": s.decoded_frames, "duration_s": round(dur, 3),
            "steps_at_min_fps": steps_min_fps, "ctc_min_steps": need, "file_size": v.file_size,
            "usable": not hard, "flags": ";".join(flags),
        })
    manifest = pd.DataFrame(rows)

    # ---------------------------------------------------------- splits
    all_signers = range(1, cfg.dataset.num_signers + 1)
    sc = cfg.split
    sp.validate_signer_lists(sc.train_signers, sc.dev_signers, sc.test_signers, all_signers)
    manifest["split"] = sp.assign_split(manifest, sc.train_signers, sc.dev_signers, sc.test_signers)
    sp.check_split_leakage(manifest)
    manifest.to_csv(out / "manifest.csv", index=False)
    (out / "splits").mkdir()
    manifest[["video", "signer", "split"]].to_csv(out / "splits" / "default.csv", index=False)
    if sc.write_loso_folds:
        for fold in sp.loso_folds(all_signers):
            col = sp.assign_split(manifest, fold["train"], fold["dev"], fold["test"])
            f = manifest[["video", "signer"]].assign(split=col)
            sp.check_split_leakage(f)
            f.to_csv(out / "splits" / f"loso_fold_{fold['fold']}.csv", index=False)

    # ---------------------------------------------------------- tables
    seq_df = pd.DataFrame([{"sentence_dir": s.sentence_dir, "sentence": s.sentence_key, "folder": s.folder,
                            "num_frames": s.num_frames, "first_frame": s.frames[0] if s.frames else ""}
                           for s in seqs])
    seq_df.to_csv(out / "frame_sequences.csv", index=False)
    pd.DataFrame([{"word": w, "num_images": len(f)} for w, f in words.items()]).to_csv(
        out / "word_images.csv", index=False)

    summary = {
        "dataset_root": str(root),
        "videos": len(videos),
        "videos_decoded_ok": int(sum(s.ok for s in sigs.values())),
        "sentence_video_folders": len(videos_by_sentence),
        "frame_sequences": len(seqs),
        "sentence_frames": int(seq_df["num_frames"].sum()) if len(seq_df) else 0,
        "word_classes": len(words),
        "word_images": sum(len(f) for f in words.values()),
        "ignored_system_files": n_ignored,
        "gloss_rows": len(gloss_rows),
        "vocabulary_size_without_blank": vocab.num_glosses,
        "gloss_rules_approved": cfg.gloss.rules_approved,
        "resolutions": dict(Counter(f"{r['width']}x{r['height']}" for r in rows)),
        "fps": dict(Counter(round(r["fps"], 2) for r in rows)),
        "signer_methods": dict(Counter(r["signer_method"] for r in rows)),
        "videos_per_signer": {str(k): int(v) for k, v in manifest["signer"].value_counts().sort_index().items()},
        "usable_videos": int(manifest["usable"].sum()),
        "split_counts": manifest["split"].value_counts().to_dict(),
        "sentences_without_videos": sorted(set(gloss_by_sentence) - set(videos_by_sentence)),
        "video_folders_without_gloss": sorted(set(videos_by_sentence) - set(gloss_by_sentence)),
        "video_sentences_without_frames": sorted(set(videos_by_sentence) - set(folders_by_sentence)),
        "folder_identity_mismatches": [c for c in folder_checks if not c["consistent"]],
    }
    (out / "inventory_summary.json").write_text(json.dumps(summary, indent=2, default=str))
    write_report(out, summary, manifest, changes, cfg)
    print(json.dumps({k: summary[k] for k in ("videos", "videos_decoded_ok", "usable_videos",
                                              "vocabulary_size_without_blank", "split_counts")}, indent=2))
    return 0


def write_report(out, summary, manifest, changes, cfg):
    dur = manifest["duration_s"]
    flagged = manifest[manifest["flags"] != ""]
    lines = [
        "# Phase 1 dataset audit",
        "",
        f"Dataset: `{summary['dataset_root']}`",
        "",
        "## Counts",
        "",
        "| Item | Value |",
        "| --- | --- |",
    ]
    for k in ("videos", "videos_decoded_ok", "sentence_video_folders", "frame_sequences", "sentence_frames",
              "word_classes", "word_images", "ignored_system_files", "gloss_rows",
              "vocabulary_size_without_blank", "usable_videos"):
        lines.append(f"| {k} | {summary[k]} |")
    lines += [
        "",
        f"Resolutions: {summary['resolutions']}  ",
        f"Frame rates: {summary['fps']}  ",
        f"Duration (s): min {dur.min():.2f}, median {dur.median():.2f}, max {dur.max():.2f}  ",
        f"Signer recovery: {summary['signer_methods']}  ",
        f"Videos per signer: {summary['videos_per_signer']}  ",
        f"Split counts (default): {summary['split_counts']}",
        "",
        "## Gloss clean-up (DRAFT, needs approval)" if not cfg.gloss.rules_approved else "## Gloss clean-up",
        "",
        "| Sentence | Raw gloss | Normalized | Why |",
        "| --- | --- | --- | --- |",
    ]
    for c in changes:
        if c.changed or c.reasons:
            lines.append(f"| {c.sentence} | {c.raw_gloss} | {c.normalized} | {c.reasons} |")
    lines += ["", "## Flagged videos", "", "| Video | Signer | Flags |", "| --- | --- | --- |"]
    for _, r in flagged.iterrows():
        lines.append(f"| {r['video']} | {r['signer']} | {r['flags']} |")
    lines += ["", "## Folder identity mismatches", ""]
    mism = summary["folder_identity_mismatches"]
    lines += [f"- {m['sentence_key']} / folder {m['folder']}: looks like signer {m['knn_signer']} "
              f"({m['knn_votes']}/{m['k']} nearest folders)"
              for m in mism] or ["None"]
    lines += ["", "## Mismatched names", "",
              f"- Sentences in the gloss CSV with no video folder: {summary['sentences_without_videos']}",
              f"- Video folders with no gloss row: {summary['video_folders_without_gloss']}",
              f"- Video sentences with no frame folders: {summary['video_sentences_without_frames']}"]
    (out / "audit_report.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    raise SystemExit(main())
