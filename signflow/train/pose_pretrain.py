"""Phase 4 training loop: Transformer on pose features with CTC.

Schedule from the paper (Sec VI.B.2, Table 3): Adam, learning rate 1e-3,
batch 4, up to 140 epochs, greedy decoding on dev after every epoch, the
learning rate times 0.7 after 8 evaluations without improvement, stop when
it falls below 1e-6.
"""

from __future__ import annotations

import csv
import json
import time
from pathlib import Path
from typing import Dict, List, Optional

import torch
from torch.utils.data import DataLoader

from ..config import SignFlowConfig
from ..data.glosses import Vocabulary
from ..data.pose_dataset import PoseCollator, PoseSequenceDataset
from ..eval.decode import ctc_greedy_decode
from ..eval.metrics import corpus_wer, detection_rate
from ..models.transformer import SignTransformer


def ctc_loss(logits: torch.Tensor, batch: Dict, blank: int = 0) -> torch.Tensor:
    log_probs = logits.float().log_softmax(-1).transpose(0, 1)  # T x B x C
    return torch.nn.functional.ctc_loss(log_probs, batch["targets"], batch["input_lengths"],
                                        batch["target_lengths"], blank=blank, reduction="mean",
                                        zero_infinity=False)


@torch.no_grad()
def evaluate(model, loader, vocab: Vocabulary, device) -> Dict:
    model.eval()
    refs, hyps, losses, ids = [], [], [], []
    for batch in loader:
        b = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()}
        logits = model(b["x"], b["padding_mask"])
        losses.append(float(ctc_loss(logits, b)))
        dec = ctc_greedy_decode(logits.float().log_softmax(-1), b["input_lengths"])
        start = 0
        for L in batch["target_lengths"].tolist():
            refs.append(vocab.decode(batch["targets"][start:start + L].tolist()))
            start += L
        hyps += [vocab.decode(d) for d in dec]
        ids += batch["video_ids"]
    w = corpus_wer(refs, hyps)
    return {"loss": sum(losses) / len(losses), "wer": w["wer"], "sub": w["sub"], "del": w["del"],
            "ins": w["ins"], "detection_rate": detection_rate(refs, hyps),
            "examples": [{"video": v, "ref": " ".join(r), "hyp": " ".join(h)} for v, r, h in zip(ids, refs, hyps)]}


def train(cfg: SignFlowConfig, manifest, vocab: Vocabulary, pose_dir: Path, frame_cache: Optional[Path], run_dir: Path,
          device: str = "cpu", max_epochs: Optional[int] = None, max_minutes: Optional[float] = None,
          log=print, eval_indices: Optional[dict] = None) -> Dict:
    pc = cfg.pose_pretrain
    train_ds = PoseSequenceDataset(manifest, "train", vocab, pose_dir, cfg, "train", seed=cfg.seed)
    dev_ds = PoseSequenceDataset(manifest, "dev", vocab, pose_dir, cfg, "eval", frame_cache=frame_cache,
                                 eval_indices=eval_indices)
    if pc.standardize_features:
        train_ds.norm = dev_ds.norm = train_ds.feature_stats()
    collate = PoseCollator(cfg.loader.pad_mode, cfg.sampling.max_sequence_length)
    g = torch.Generator().manual_seed(cfg.seed)
    train_dl = DataLoader(train_ds, batch_size=pc.batch_size, shuffle=True, collate_fn=collate, generator=g)
    dev_dl = DataLoader(dev_ds, batch_size=pc.batch_size, shuffle=False, collate_fn=collate)
    model = SignTransformer(train_ds.feature_dim, len(vocab), cfg.transformer,
                            max_len=cfg.sampling.max_sequence_length).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=pc.learning_rate)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=pc.lr_factor, patience=pc.lr_patience)
    use_amp = pc.use_amp and device.startswith("cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    log_path = run_dir / "log.csv"
    fields = ["epoch", "lr", "train_loss", "dev_loss", "dev_wer", "dev_sub", "dev_del", "dev_ins",
              "dev_detection_rate", "seconds"]
    with open(log_path, "w", newline="") as fh:
        csv.writer(fh).writerow(fields)
    best, best_epoch, start = (float("inf"), float("inf")), -1, time.time()
    step = 0
    epochs = max_epochs or pc.max_epochs
    stop_reason = "max_epochs"
    for epoch in range(epochs):
        t0 = time.time()
        train_ds.set_epoch(epoch)
        model.train()
        tot, n = 0.0, 0
        for batch in train_dl:
            b = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()}
            step += 1
            if pc.warmup_steps and step <= pc.warmup_steps:
                for gp in opt.param_groups:
                    gp["lr"] = pc.learning_rate * step / pc.warmup_steps
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", enabled=use_amp):
                logits = model(b["x"], b["padding_mask"])
            loss = ctc_loss(logits, b)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite CTC loss at epoch {epoch}: {batch['video_ids']}")
            scaler.scale(loss).backward()
            if pc.grad_clip_norm:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), pc.grad_clip_norm)
            scaler.step(opt)
            scaler.update()
            tot, n = tot + float(loss.detach()), n + 1
        ev = evaluate(model, dev_dl, vocab, device)
        lr = opt.param_groups[0]["lr"]
        row = [epoch, lr, tot / n, ev["loss"], ev["wer"], ev["sub"], ev["del"], ev["ins"], ev["detection_rate"],
               round(time.time() - t0, 1)]
        with open(log_path, "a", newline="") as fh:
            csv.writer(fh).writerow(row)
        log(f"epoch {epoch}: lr {lr:.2e} train {tot / n:.3f} dev loss {ev['loss']:.3f} "
            f"WER {ev['wer']:.3f} DR {ev['detection_rate']:.3f} ({row[-1]} s)")
        metric = ev["wer"] if pc.monitor == "dev_wer" else ev["loss"]
        # The checkpoint is chosen separately from the LR schedule: CTC dev
        # loss can rise (over-confidence) while dev WER is still falling.
        # Ties on the main metric go to the lower other metric.
        key = (ev["wer"], ev["loss"]) if pc.checkpoint_metric == "dev_wer" else (ev["loss"], ev["wer"])
        if key < best:
            best, best_epoch = key, epoch
            ckpt = run_dir / "checkpoints" / f"best_epoch{epoch:03d}.pt"
            ckpt.parent.mkdir(exist_ok=True)
            torch.save({"model": model.state_dict(), "epoch": epoch, "dev": {k: v for k, v in ev.items()
                        if k != "examples"}, "feature_dim": train_ds.feature_dim, "vocab": vocab.itos,
                        "feature_norm": None if train_ds.norm is None else [a.tolist() for a in train_ds.norm],
                        "config": cfg.to_dict()}, ckpt)
            (run_dir / "dev_predictions_best.json").write_text(json.dumps(ev["examples"], indent=1))
        if not (pc.warmup_steps and step < pc.warmup_steps):
            sched.step(metric)
        if opt.param_groups[0]["lr"] < pc.min_lr:
            stop_reason = "lr_below_min"
            break
        if max_minutes and (time.time() - start) / 60 > max_minutes:
            stop_reason = "time_limit"
            break
    summary = {"checkpoint_metric": pc.checkpoint_metric, "best_dev_" + pc.checkpoint_metric.replace("dev_", ""): best[0],
               "best_epoch": best_epoch,
               "epochs_run": epoch + 1, "stop_reason": stop_reason, "minutes": round((time.time() - start) / 60, 1),
               "train_videos": len(train_ds), "dev_videos": len(dev_ds), "feature_dim": train_ds.feature_dim,
               "parameters": sum(p.numel() for p in model.parameters())}
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=1))
    return summary
