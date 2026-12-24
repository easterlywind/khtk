"""PHASE 2: generic model training. The model is architecture-pluggable."""
from __future__ import annotations

import time
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import torch
import torch.nn.functional as F

from .common import (
    RunLogger,
    create_optimizer,
    create_scheduler,
    load_model_checkpoint,
    move_batch_to_device,
    save_checkpoint,
    scalar_to_float,
    unwrap_model,
)
from .config import Config, NEUTRAL_ID
from .phase1_input import SegmentSEEDVIIDataset
from .phase3_evaluate import evaluate_model
from .tracking import MLflowTracker


def build_segment_class_weights(dataset: SegmentSEEDVIIDataset, cfg: Config) -> Optional[torch.Tensor]:
    if not cfg.USE_CLASS_WEIGHTS:
        return None
    labels = [dataset.store.clips[key].label for key, _ in dataset.items]
    counts = Counter(labels)
    total = sum(counts.values())
    weights = np.zeros(cfg.NUM_CLASSES, dtype=np.float32)
    present_classes = [c for c in range(cfg.NUM_CLASSES) if counts.get(c, 0) > 0]
    if not present_classes:
        return None

    # Do not include classes absent from this split in the normalization.  The
    # previous fallback count of one made their weights dominate the mean, which
    # shrank every observed class weight and almost eliminated the CE gradient.
    for c in present_classes:
        weights[c] = total / (len(present_classes) * counts[c])
    weights[present_classes] /= weights[present_classes].mean()
    return torch.tensor(weights, dtype=torch.float32)


def intensity_weights(labels: torch.Tensor, intensity: torch.Tensor, cfg: Config) -> torch.Tensor:
    w = cfg.SEGMENT_INTENSITY_MIN_WEIGHT + (1.0 - cfg.SEGMENT_INTENSITY_MIN_WEIGHT) * intensity.clamp(0.0, 1.0)
    return torch.where(labels == NEUTRAL_ID, torch.ones_like(w), w)


def _normalize_custom_loss(result):
    """Normalize the supported model-defined loss return formats."""
    if torch.is_tensor(result):
        loss = result
        metrics = {}
    elif isinstance(result, tuple) and len(result) == 2:
        loss, metrics = result
    elif isinstance(result, dict) and "loss" in result:
        loss = result["loss"]
        metrics = {key: value for key, value in result.items() if key != "loss"}
    else:
        raise TypeError(
            "Custom loss must return a scalar Tensor, (loss, metrics), "
            "or a dict containing the 'loss' key"
        )

    if not torch.is_tensor(loss) or loss.ndim != 0:
        raise TypeError("Custom loss 'loss' must be a scalar Tensor")
    if metrics is None:
        metrics = {}
    if not isinstance(metrics, dict):
        raise TypeError("Custom loss metrics must be a dictionary")

    clean_metrics = {key: scalar_to_float(value) for key, value in metrics.items()}
    clean_metrics["loss"] = scalar_to_float(loss)
    return loss, clean_metrics


def compute_loss(
    outputs: Dict[str, torch.Tensor],
    batch: Dict[str, torch.Tensor],
    class_weights,
    cfg: Config,
    model=None,
):
    if model is not None:
        architecture_loss = getattr(unwrap_model(model), "_architecture_loss", None)
        if architecture_loss is not None:
            return _normalize_custom_loss(architecture_loss(outputs, batch, class_weights))

    y = batch["label"]
    weight = class_weights.to(outputs["logits"].device) if class_weights is not None else None
    loss_vec = F.cross_entropy(
        outputs["logits"],
        y,
        weight=weight,
        reduction="none",
        label_smoothing=cfg.LABEL_SMOOTHING,
    )
    focal_gamma = float(getattr(cfg, "FOCAL_GAMMA", 0.0))
    if focal_gamma > 0:
        pt = outputs["logits"].softmax(dim=-1).gather(1, y.unsqueeze(1)).squeeze(1)
        loss_vec = loss_vec * (1.0 - pt).pow(focal_gamma)
    sample_weight = torch.ones_like(loss_vec)
    if cfg.INTENSITY_WEIGHTED_CE:
        sample_weight = sample_weight * intensity_weights(y, batch["intensity"], cfg).to(sample_weight.device, sample_weight.dtype)
    loss = (loss_vec * sample_weight).mean()
    metrics = {"loss": scalar_to_float(loss), "ce": scalar_to_float(loss)}

    aux_weight = float(getattr(cfg, "MAET_AUX_MODALITY_LOSS_WEIGHT", 0.0))
    if aux_weight > 0:
        aux_losses = []
        for key in ("eeg_logits", "eye_logits"):
            if key not in outputs:
                continue
            aux_vec = F.cross_entropy(
                outputs[key], y, weight=weight, reduction="none", label_smoothing=cfg.LABEL_SMOOTHING
            )
            aux_losses.append((aux_vec * sample_weight).mean())
        if aux_losses:
            aux_loss = torch.stack(aux_losses).mean()
            loss = loss + aux_weight * aux_loss
            metrics["aux_ce"] = scalar_to_float(aux_loss)
            metrics["loss"] = scalar_to_float(loss)
    return loss, metrics


def train_epoch(model, loader, optimizer, scheduler, scaler, cfg: Config, device, class_weights):
    model.train()
    totals = defaultdict(float)
    n_steps = 0
    optimizer.zero_grad(set_to_none=True)

    for step, batch in enumerate(loader):
        batch = move_batch_to_device(batch, device)
        with torch.cuda.amp.autocast(enabled=cfg.MIXED_PRECISION and device.type == "cuda"):
            outputs = model(batch)
            loss, loss_metrics = compute_loss(outputs, batch, class_weights, cfg, model=model)

        scaled_loss = loss / max(1, cfg.GRADIENT_ACCUMULATION_STEPS)
        scaler.scale(scaled_loss).backward()
        if (step + 1) % cfg.GRADIENT_ACCUMULATION_STEPS == 0 or (step + 1) == len(loader):
            if cfg.MAX_GRAD_NORM and cfg.MAX_GRAD_NORM > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.MAX_GRAD_NORM)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            if scheduler is not None:
                scheduler.step()

        for k, v in loss_metrics.items():
            totals[k] += float(v)
        n_steps += 1

    return {f"train_{k}": v / max(1, n_steps) for k, v in totals.items()}


def fit_model(
    model,
    train_loader,
    val_loader,
    cfg: Config,
    device: torch.device,
    class_weights: Optional[torch.Tensor],
    run_dir: Path,
    logger: RunLogger,
    tracker: MLflowTracker,
    progress_reporter=None,
) -> Dict[str, Any]:
    optimizer = create_optimizer(model, cfg.LR, cfg.WEIGHT_DECAY, cfg.BETAS)
    scheduler = create_scheduler(optimizer, cfg.SCHEDULER, cfg.EPOCHS, cfg.WARMUP_EPOCHS, len(train_loader))
    scaler = torch.cuda.amp.GradScaler(enabled=cfg.MIXED_PRECISION and device.type == "cuda")

    best_metric = -1e9
    best_epoch = 0
    no_improve = 0
    best_path = run_dir / "best_model.pt"
    start = time.time()

    for epoch in range(1, cfg.EPOCHS + 1):
        train_metrics = train_epoch(model, train_loader, optimizer, scheduler, scaler, cfg, device, class_weights)
        val_metrics = evaluate_model(model, val_loader, cfg, device, out_dir=None, split_name="val")
        current = float(val_metrics.get(cfg.BEST_METRIC, val_metrics.get("segment_macro_f1", -1.0)))
        improved = current > best_metric

        if improved:
            best_metric = current
            best_epoch = epoch
            no_improve = 0
            if cfg.SAVE_CHECKPOINTS:
                save_checkpoint(best_path, model, {"epoch": epoch, "best_metric": best_metric, "cfg": asdict(cfg)})
        else:
            no_improve += 1

        row = {
            "epoch": epoch,
            "lr": optimizer.param_groups[0]["lr"],
            "best_metric": best_metric,
            **train_metrics,
            **{f"val_{k}": v for k, v in val_metrics.items()},
        }
        logger.epoch(row, "train")
        tracker.log_metrics({k: v for k, v in row.items() if k != "epoch"}, step=epoch)
        if progress_reporter is not None:
            progress_reporter.update_epoch(epoch, cfg.EPOCHS, row)

        should_print = epoch == 1 or epoch % cfg.PRINT_EVERY_EPOCHS == 0 or improved or epoch == cfg.EPOCHS
        if should_print:
            print(
                f"Epoch {epoch:03d}/{cfg.EPOCHS} | "
                f"loss={train_metrics.get('train_loss', float('nan')):.4f} | "
                f"val_acc={val_metrics.get('segment_accuracy', float('nan')):.4f} | "
                f"val_f1={val_metrics.get('segment_macro_f1', float('nan')):.4f} | "
                f"best={best_metric:.4f}@{best_epoch}"
            )

        if cfg.EARLY_STOPPING and no_improve >= cfg.EARLY_STOP_PATIENCE:
            print(f"Early stopping at epoch {epoch}; best epoch={best_epoch}")
            break

    if best_path.exists():
        load_model_checkpoint(best_path, model, strict=True)

    return {
        "best_metric": best_metric,
        "best_epoch": best_epoch,
        "train_time_sec": time.time() - start,
        "checkpoint": str(best_path),
    }
