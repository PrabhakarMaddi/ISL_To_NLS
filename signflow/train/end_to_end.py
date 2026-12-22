"""Phase 6: train SignFlow end to end (Sec V.C, Sec VI.B.2, Table 3).

Plain-language summary
----------------------
Each epoch the model sees every training video once, sampled at a random
5-8 fps with augmentation (Sec VI.B.1). The CNN learns with LR 1e-4 and the
Transformer with LR 1e-3 (Table 3), both with Adam. After every epoch the
dev videos (6 fps, no augmentation) are decoded greedily and scored. Both
LRs are multiplied by 0.7 after 8 epochs without dev-loss improvement, and
training stops when the Transformer LR falls below 1e-6 (Sec VI.B.2).

Files in the run folder
-----------------------
* ``log.csv``: one row per epoch.
* ``checkpoints/best_epochNNN.pt``: a NEW file every time dev WER improves
  (weights only); older ones are never overwritten.
* ``state_latest.pt``: model + optimiser + scheduler state after the last
  finished epoch, so a run cut off by Colab can continue with ``--resume``.
  It is training state, not a result, and is replaced every epoch.
* ``dev_predictions_best.json``, ``summary.json``.
"""

from __future__ import annotations

import csv
import json
import time
from pathlib import Path
from typing import Dict, Optional

import torch
from torch.utils.data import DataLoader

from ..config import SignFlowConfig
from ..data.dataset import Collator, SignVideoDataset, worker_init_fn
from ..data.glosses import Vocabulary
from ..eval.decode import ctc_greedy_decode
from ..eval.metrics import corpus_wer, detection_rate
from ..models.signflow import SignFlow
from .pose_pretrain import ctc_loss

LOG_FIELDS = ["epoch", "lr_cnn", "lr_transformer", "train_loss", "dev_loss", "dev_wer", "dev_sub", "dev_del",
              "dev_ins", "dev_detection_rate", "seconds"]


def _to(batch: Dict, device) -> Dict:
    return {k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v) for k, v in batch.items()}


@torch.no_grad()
def evaluate(model: SignFlow, loader, vocab: Vocabulary, device, use_amp: bool = False) -> Dict:
    model.eval()
    refs, hyps, losses, ids = [], [], [], []
    for batch in loader:
        b = _to(batch, device)
        with torch.autocast("cuda", enabled=use_amp):
            logits = model(b["videos"], b["padding_mask"], b["input_lengths"])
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


def build_optimizer(model: SignFlow, cfg: SignFlowConfig):
    # All CNN parameters are in the optimiser even while frozen: Adam skips
    # parameters without gradients, and a resumed run keeps the same groups.
    groups = [{"params": list(model.sequence_parameters()),
               "lr": cfg.end_to_end.transformer_learning_rate, "name": "transformer"}]
    if not cfg.rgb.freeze:
        groups.append({"params": list(model.cnn_parameters()), "lr": cfg.rgb.learning_rate, "name": "cnn"})
    return torch.optim.Adam(groups)


def _lr(opt, name: str) -> float:
    for g in opt.param_groups:
        if g.get("name") == name:
            return g["lr"]
    return 0.0


def train(cfg: SignFlowConfig, manifest, vocab: Vocabulary, frame_cache: Path, run_dir: Path,
          device: str = "cpu", max_epochs: Optional[int] = None, max_minutes: Optional[float] = None,
          resume: bool = False, num_workers: Optional[int] = None, log=print,
          limit_videos: Optional[int] = None) -> Dict:
    ec = cfg.end_to_end
    run_dir = Path(run_dir)
    torch.manual_seed(cfg.seed)
    train_ds = SignVideoDataset(manifest, "train", vocab, frame_cache, cfg, "train", seed=cfg.seed)
    dev_ds = SignVideoDataset(manifest, "dev", vocab, frame_cache, cfg, "eval", seed=cfg.seed)
    if limit_videos:  # smoke tests only
        train_ds.rows = train_ds.rows.iloc[:limit_videos].reset_index(drop=True)
        train_ds.targets = train_ds.targets[:limit_videos]
        dev_ds.rows = dev_ds.rows.iloc[:limit_videos].reset_index(drop=True)
        dev_ds.targets = dev_ds.targets[:limit_videos]
    collate = Collator(cfg.loader.pad_mode, cfg.sampling.max_sequence_length)
    nw = cfg.loader.num_workers if num_workers is None else num_workers
    dev_dl = DataLoader(dev_ds, batch_size=ec.batch_size, shuffle=False, collate_fn=collate, num_workers=nw,
                        worker_init_fn=worker_init_fn, pin_memory=device.startswith("cuda"))

    model = SignFlow(len(vocab), cfg).to(device)
    opt = build_optimizer(model, cfg)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=ec.lr_factor,
                                                       patience=ec.lr_patience)
    use_amp = ec.use_amp and device.startswith("cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    state_path = run_dir / "state_latest.pt"
    log_path = run_dir / "log.csv"
    best, best_epoch, start_epoch, minutes_before = (float("inf"), float("inf")), -1, 0, 0.0

    if resume:
        st = torch.load(state_path, map_location=device, weights_only=False)
        model.load_state_dict(st["model"])
        opt.load_state_dict(st["optimizer"])
        sched.load_state_dict(st["scheduler"])
        scaler.load_state_dict(st["scaler"])
        best, best_epoch, start_epoch = tuple(st["best"]), st["best_epoch"], st["epoch"] + 1
        minutes_before = st.get("minutes", 0.0)
        log(f"Resuming after epoch {st['epoch']} (best dev WER {best[0]:.3f} at epoch {best_epoch})")
    else:
        if ec.pose_checkpoint:
            copied = model.load_pose_pretrained(Path(ec.pose_checkpoint), vocab.itos, ec.load_pretrained_head)
            log(f"Loaded pose-pretrained Transformer from {ec.pose_checkpoint}: {copied}")
        else:
            log("No pose checkpoint: Transformer starts from Xavier initialisation")
        with open(log_path, "w", newline="") as fh:
            csv.writer(fh).writerow(LOG_FIELDS)

    if not cfg.rgb.freeze:
        log(f"CNN warm-up: frozen for epochs 0-{ec.cnn_frozen_epochs - 1}, fine-tuned from epoch "
            f"{ec.cnn_frozen_epochs}" if ec.cnn_frozen_epochs else "CNN warm-up: off (fine-tuned from epoch 0)")
    epochs = max_epochs or ec.max_epochs
    stop_reason, t_start = "max_epochs", time.time()
    epoch = start_epoch - 1
    for epoch in range(start_epoch, epochs):
        t0 = time.time()
        train_ds.set_epoch(epoch)
        if not cfg.rgb.freeze:
            warm = epoch < ec.cnn_frozen_epochs
            if warm != model.rgb.frozen:
                model.rgb.set_frozen(warm)
                log(f"epoch {epoch}: CNN {'frozen (warm-up)' if warm else 'unfrozen: fine-tuning the CNN'}")
        g = torch.Generator().manual_seed(cfg.seed * 1000 + epoch)  # same order after a resume
        train_dl = DataLoader(train_ds, batch_size=ec.batch_size, shuffle=True, collate_fn=collate,
                              generator=g, num_workers=nw, worker_init_fn=worker_init_fn,
                              pin_memory=device.startswith("cuda"))
        model.train()
        tot, n = 0.0, 0
        for batch in train_dl:
            b = _to(batch, device)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", enabled=use_amp):
                logits = model(b["videos"], b["padding_mask"], b["input_lengths"])
            loss = ctc_loss(logits, b)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite CTC loss at epoch {epoch}: {batch['video_ids']}")
            scaler.scale(loss).backward()
            if ec.grad_clip_norm:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), ec.grad_clip_norm)
            scaler.step(opt)
            scaler.update()
            tot, n = tot + float(loss.detach()), n + 1
        ev = evaluate(model, dev_dl, vocab, device, use_amp)
        lr_c, lr_t = (0.0 if model.rgb.frozen else _lr(opt, "cnn")), _lr(opt, "transformer")
        row = [epoch, lr_c, lr_t, tot / n, ev["loss"], ev["wer"], ev["sub"], ev["del"], ev["ins"],
               ev["detection_rate"], round(time.time() - t0, 1)]
        with open(log_path, "a", newline="") as fh:
            csv.writer(fh).writerow(row)
        log(f"epoch {epoch}: lr {lr_t:.2e}/{lr_c:.2e} train {tot / n:.3f} dev loss {ev['loss']:.3f} "
            f"WER {ev['wer']:.3f} DR {ev['detection_rate']:.3f} ({row[-1]} s)")
        key = (ev["wer"], ev["loss"]) if ec.checkpoint_metric == "dev_wer" else (ev["loss"], ev["wer"])
        if key < best:
            best, best_epoch = key, epoch
            ckpt = run_dir / "checkpoints" / f"best_epoch{epoch:03d}.pt"
            ckpt.parent.mkdir(exist_ok=True)
            torch.save({"model": model.state_dict(), "epoch": epoch,
                        "dev": {k: v for k, v in ev.items() if k != "examples"},
                        "vocab": vocab.itos, "config": cfg.to_dict()}, ckpt)
            (run_dir / "dev_predictions_best.json").write_text(json.dumps(ev["examples"], indent=1))
        sched.step(ev["wer"] if ec.monitor == "dev_wer" else ev["loss"])
        minutes = minutes_before + (time.time() - t_start) / 60
        tmp = state_path.with_suffix(".tmp")
        torch.save({"model": model.state_dict(), "optimizer": opt.state_dict(), "scheduler": sched.state_dict(),
                    "scaler": scaler.state_dict(), "epoch": epoch, "best": list(best), "best_epoch": best_epoch,
                    "minutes": minutes}, tmp)
        tmp.replace(state_path)
        if _lr(opt, "transformer") < ec.min_lr:
            stop_reason = "lr_below_min"
            break
        if max_minutes and (time.time() - t_start) / 60 > max_minutes:
            stop_reason = "time_limit"
            break
    summary = {"checkpoint_metric": ec.checkpoint_metric, "best_dev_" + ec.checkpoint_metric.replace("dev_", ""):
               best[0], "best_epoch": best_epoch, "epochs_run": epoch + 1, "stop_reason": stop_reason,
               "minutes": round(minutes_before + (time.time() - t_start) / 60, 1),
               "train_videos": len(train_ds), "dev_videos": len(dev_ds),
               "pose_checkpoint": ec.pose_checkpoint, "parameters": sum(p.numel() for p in model.parameters())}
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=1))
    return summary
