"""PHASE 3: evaluation, metrics, predictions, and confusion matrix."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch.utils.data import DataLoader

from .common import ensure_dir, move_batch_to_device
from .config import Config, LABEL_NAMES

try:
    import matplotlib.pyplot as plt
except Exception:
    plt = None


def safe_roc_auc(y_true: Sequence[int], probs: np.ndarray, num_classes: int) -> float:
    y_true = np.asarray(y_true, dtype=np.int64)
    probs = np.asarray(probs, dtype=np.float32)
    try:
        if len(np.unique(y_true)) < 2:
            return float("nan")
        y_onehot = np.zeros((len(y_true), num_classes), dtype=np.float32)
        y_onehot[np.arange(len(y_true)), y_true] = 1.0
        return float(roc_auc_score(y_onehot, probs, multi_class="ovr", average="macro"))
    except Exception:
        return float("nan")


def compute_metrics(y_true: Sequence[int], probs: np.ndarray, prefix: str, num_classes: int = 7) -> Dict[str, float]:
    y_true = np.asarray(y_true, dtype=np.int64)
    probs = np.asarray(probs, dtype=np.float32)
    pred = probs.argmax(axis=1)
    return {
        f"{prefix}_accuracy": float(accuracy_score(y_true, pred)),
        f"{prefix}_balanced_accuracy": float(balanced_accuracy_score(y_true, pred)),
        f"{prefix}_macro_f1": float(f1_score(y_true, pred, average="macro", zero_division=0)),
        f"{prefix}_weighted_f1": float(f1_score(y_true, pred, average="weighted", zero_division=0)),
        f"{prefix}_precision_macro": float(precision_score(y_true, pred, average="macro", zero_division=0)),
        f"{prefix}_recall_macro": float(recall_score(y_true, pred, average="macro", zero_division=0)),
        f"{prefix}_roc_auc_ovr": safe_roc_auc(y_true, probs, num_classes),
    }


def save_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, path: Union[str, Path], title: str) -> None:
    if plt is None:
        return
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(LABEL_NAMES))))
    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    im = ax.imshow(cm, interpolation="nearest")
    ax.figure.colorbar(im, ax=ax)
    ax.set(
        xticks=np.arange(len(LABEL_NAMES)),
        yticks=np.arange(len(LABEL_NAMES)),
        xticklabels=LABEL_NAMES,
        yticklabels=LABEL_NAMES,
        ylabel="True label",
        xlabel="Predicted label",
        title=title,
    )
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
    thresh = cm.max() / 2.0 if cm.max() > 0 else 0.5
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(int(cm[i, j])), ha="center", va="center", color="white" if cm[i, j] > thresh else "black")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


@torch.no_grad()
def evaluate_model(
    model: torch.nn.Module,
    loader: DataLoader,
    cfg: Config,
    device: torch.device,
    out_dir: Optional[Union[str, Path]] = None,
    split_name: str = "test",
) -> Dict[str, Any]:
    model.eval()
    y_true: List[int] = []
    probs: List[np.ndarray] = []
    rows: List[Dict[str, Any]] = []

    for batch in loader:
        batch = move_batch_to_device(batch, device)
        outputs = model(batch)
        p = F.softmax(outputs["logits"], dim=-1).detach().cpu().numpy()
        labels = batch["label"].detach().cpu().numpy()
        subjects = batch["subject_id"].detach().cpu().numpy()
        videos = batch["video_id"].detach().cpu().numpy()
        seg_ids = batch["segment_id"].detach().cpu().numpy()
        intens = batch["intensity"].detach().cpu().numpy()

        for i in range(len(labels)):
            y_true.append(int(labels[i]))
            probs.append(p[i])
            row = {
                "subject_id": int(subjects[i]),
                "video_id": int(videos[i]),
                "segment_id": int(seg_ids[i]),
                "label": int(labels[i]),
                "pred": int(np.argmax(p[i])),
                "intensity": float(intens[i]),
            }
            for c in range(cfg.NUM_CLASSES):
                row[f"prob_{c}"] = float(p[i, c])
            rows.append(row)

    y_arr = np.asarray(y_true, dtype=np.int64)
    p_arr = np.asarray(probs, dtype=np.float32)
    metrics = compute_metrics(y_arr, p_arr, "segment", cfg.NUM_CLASSES)

    if out_dir is not None:
        out_dir = ensure_dir(out_dir)
        if cfg.SAVE_PREDICTIONS:
            pd.DataFrame(rows).to_csv(out_dir / f"{split_name}_segment_predictions.csv", index=False)
        if cfg.SAVE_CONFUSION_MATRIX:
            save_confusion_matrix(
                y_arr,
                p_arr.argmax(axis=1),
                out_dir / f"{split_name}_confusion.png",
                f"{split_name} segment confusion",
            )
        report = classification_report(
            y_arr,
            p_arr.argmax(axis=1),
            labels=list(range(cfg.NUM_CLASSES)),
            target_names=LABEL_NAMES,
            zero_division=0,
            output_dict=True,
        )
        with open(out_dir / f"{split_name}_classification_report.json", "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)

    return metrics
