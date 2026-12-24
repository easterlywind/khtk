"""Experiment-level CSV, JSON, and PDF reporting."""
from __future__ import annotations

import json
import math
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence

import numpy as np
import pandas as pd

from .config import Config
from .phase3_evaluate import compute_metrics, save_confusion_matrix

try:
    import matplotlib.image as mpimg
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
except Exception:
    mpimg = None
    plt = None
    PdfPages = None


CORE_METRICS = (
    "test_segment_accuracy",
    "test_segment_balanced_accuracy",
    "test_segment_macro_f1",
)


def initialize_experiment_metadata(experiment_dir: Path, cfg: Config) -> Path:
    """Create a manifest immediately, so interrupted runs remain identifiable."""
    payload = {
        "schema_version": 1,
        "status": "running",
        "architecture": cfg.MODEL_NAME,
        "experiment_name": cfg.EXPERIMENT_NAME,
        "run_type": cfg.SPLIT_MODE,
        "run_tag": cfg.RUN_TAG,
        "study_type": cfg.STUDY_TYPE,
        "screening_subset_name": cfg.SCREENING_SUBSET_NAME or None,
        "within_subject_ids": cfg.WITHIN_SUBJECT_IDS,
        "within_test_folds": cfg.WITHIN_TEST_FOLDS,
        "ablation_group": cfg.ABLATION_GROUP or None,
        "ablation_variant": cfg.ABLATION_VARIANT or None,
        "ablation_parent_architecture": cfg.ABLATION_PARENT_ARCHITECTURE or None,
        "started_at": datetime.now().astimezone().isoformat(),
        "fold_count": 0,
        "average_metrics": {
            "accuracy": None,
            "balanced_accuracy": None,
            "macro_f1": None,
        },
    }
    path = experiment_dir / "experiment.json"
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)
    return path


def _finite(value: Any) -> Any:
    try:
        number = float(value)
        return number if math.isfinite(number) else None
    except (TypeError, ValueError):
        return value


def build_summary(fold_df: pd.DataFrame) -> Dict[str, float]:
    metric_cols = [
        col
        for col in fold_df.columns
        if col.startswith("test_segment_")
        or col in {"train_time_sec", "params_total", "params_trainable"}
    ]
    summary: Dict[str, float] = {}
    for col in metric_cols:
        values = pd.to_numeric(fold_df[col], errors="coerce")
        summary[f"{col}_mean"] = float(values.mean())
        summary[f"{col}_std"] = float(values.std(ddof=0))
    return summary


def _prediction_frames(experiment_dir: Path, usecols: Sequence[str] | None = None) -> List[pd.DataFrame]:
    frames: List[pd.DataFrame] = []
    for path in sorted(experiment_dir.glob("*/test_segment_predictions.csv")):
        frame = pd.read_csv(path, usecols=usecols)
        if not frame.empty:
            frame["fold_name"] = path.parent.name
            frames.append(frame)
    return frames


def build_subject_results(experiment_dir: Path, cfg: Config) -> pd.DataFrame:
    """Recompute metrics from all test predictions belonging to each subject."""
    frames = _prediction_frames(experiment_dir)
    columns = ["subject_id", "fold_count", "segment_count", *CORE_METRICS]
    if not frames:
        return pd.DataFrame(columns=columns)

    predictions = pd.concat(frames, ignore_index=True)
    prob_cols = [f"prob_{index}" for index in range(cfg.NUM_CLASSES)]
    rows: List[Dict[str, Any]] = []
    for subject_id, group in predictions.groupby("subject_id", sort=True):
        metrics = compute_metrics(
            group["label"].to_numpy(dtype=np.int64),
            group[prob_cols].to_numpy(dtype=np.float32),
            "test_segment",
            cfg.NUM_CLASSES,
        )
        rows.append(
            {
                "subject_id": int(subject_id),
                "fold_count": int(group["fold_name"].nunique()),
                "segment_count": int(len(group)),
                **metrics,
            }
        )
    return pd.DataFrame(rows)


def save_overall_confusion(experiment_dir: Path, cfg: Config) -> Path | None:
    frames = _prediction_frames(experiment_dir, usecols=["label", "pred"])
    if not frames:
        return None
    combined = pd.concat(frames, ignore_index=True)
    path = experiment_dir / "overall_test_confusion.png"
    save_confusion_matrix(
        combined["label"].to_numpy(dtype=np.int64),
        combined["pred"].to_numpy(dtype=np.int64),
        path,
        f"{cfg.MODEL_NAME} - {cfg.SPLIT_MODE} - overall test confusion",
    )
    return path if path.exists() else None


def save_subject_confusions(experiment_dir: Path, cfg: Config) -> List[tuple[str, Path]]:
    frames = _prediction_frames(experiment_dir, usecols=["subject_id", "label", "pred"])
    if not frames:
        return []
    combined = pd.concat(frames, ignore_index=True)
    output_dir = experiment_dir / "subject_confusions"
    output_dir.mkdir(parents=True, exist_ok=True)
    entries: List[tuple[str, Path]] = []
    for subject_id, group in combined.groupby("subject_id", sort=True):
        path = output_dir / f"subject_{int(subject_id):02d}.png"
        save_confusion_matrix(
            group["label"].to_numpy(dtype=np.int64),
            group["pred"].to_numpy(dtype=np.int64),
            path,
            f"Subject {int(subject_id):02d} test confusion",
        )
        if path.exists():
            entries.append((f"Subject {int(subject_id):02d}", path))
    return entries


def write_experiment_metadata(
    experiment_dir: Path,
    cfg: Config,
    fold_df: pd.DataFrame,
    summary: Dict[str, float],
) -> Path:
    payload = {
        "schema_version": 1,
        "status": "completed",
        "architecture": cfg.MODEL_NAME,
        "experiment_name": cfg.EXPERIMENT_NAME,
        "run_type": cfg.SPLIT_MODE,
        "run_tag": cfg.RUN_TAG,
        "study_type": cfg.STUDY_TYPE,
        "screening_subset_name": cfg.SCREENING_SUBSET_NAME or None,
        "within_subject_ids": cfg.WITHIN_SUBJECT_IDS,
        "within_test_folds": cfg.WITHIN_TEST_FOLDS,
        "ablation_group": cfg.ABLATION_GROUP or None,
        "ablation_variant": cfg.ABLATION_VARIANT or None,
        "ablation_parent_architecture": cfg.ABLATION_PARENT_ARCHITECTURE or None,
        "fold_count": int(len(fold_df)),
        "completed_at": datetime.now().astimezone().isoformat(),
        "average_metrics": {
            "accuracy": _finite(summary.get("test_segment_accuracy_mean")),
            "balanced_accuracy": _finite(summary.get("test_segment_balanced_accuracy_mean")),
            "macro_f1": _finite(summary.get("test_segment_macro_f1_mean")),
        },
        "metric_std": {
            "accuracy": _finite(summary.get("test_segment_accuracy_std")),
            "balanced_accuracy": _finite(summary.get("test_segment_balanced_accuracy_std")),
            "macro_f1": _finite(summary.get("test_segment_macro_f1_std")),
        },
    }
    path = experiment_dir / "experiment.json"
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)
    return path


def _add_table_pages(
    pdf: Any,
    title: str,
    frame: pd.DataFrame,
    columns: Sequence[str],
    labels: Sequence[str],
    rows_per_page: int = 25,
) -> None:
    if frame.empty:
        return
    available = [col for col in columns if col in frame.columns]
    label_map = dict(zip(columns, labels))
    table_frame = frame[available].copy()
    for col in available:
        if pd.api.types.is_float_dtype(table_frame[col]):
            table_frame[col] = table_frame[col].map(lambda value: f"{value:.4f}")
    for start in range(0, len(table_frame), rows_per_page):
        page = table_frame.iloc[start : start + rows_per_page]
        fig, ax = plt.subplots(figsize=(11.69, 8.27))
        ax.axis("off")
        ax.set_title(
            f"{title} ({start + 1}-{start + len(page)} / {len(table_frame)})",
            fontsize=15,
            pad=18,
        )
        table = ax.table(
            cellText=page.values,
            colLabels=[label_map[col] for col in available],
            loc="center",
            cellLoc="center",
        )
        table.auto_set_font_size(False)
        table.set_fontsize(8)
        table.scale(1, 1.35)
        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)


def generate_pdf_report(
    experiment_dir: Path,
    cfg: Config,
    fold_df: pd.DataFrame,
    subject_df: pd.DataFrame,
    summary: Dict[str, float],
    overall_confusion: Path | None,
    subject_confusions: Sequence[tuple[str, Path]],
) -> Path | None:
    if not cfg.SAVE_PDF_REPORT:
        return None
    if plt is None or PdfPages is None or mpimg is None:
        raise RuntimeError("matplotlib with PdfPages is required to create the PDF report")

    report_path = experiment_dir / "experiment_report.pdf"
    with PdfPages(report_path) as pdf:
        fig, ax = plt.subplots(figsize=(11.69, 8.27))
        ax.axis("off")
        lines = [
            "EEG Experiment Report",
            "",
            f"Architecture: {cfg.MODEL_NAME}",
            f"Experiment: {cfg.EXPERIMENT_NAME}",
            f"Run type: {cfg.SPLIT_MODE}",
            f"Completed folds: {len(fold_df)}",
            "",
            "Mean fold metrics",
            f"Accuracy:          {summary.get('test_segment_accuracy_mean', float('nan')):.4f}",
            f"Balanced accuracy: {summary.get('test_segment_balanced_accuracy_mean', float('nan')):.4f}",
            f"Macro F1:          {summary.get('test_segment_macro_f1_mean', float('nan')):.4f}",
        ]
        ax.text(0.08, 0.90, "\n".join(lines), va="top", fontsize=14, family="monospace")
        pdf.savefig(fig)
        plt.close(fig)

        _add_table_pages(
            pdf,
            "Metrics by subject",
            subject_df,
            ["subject_id", "fold_count", "segment_count", *CORE_METRICS],
            ["Subject", "Folds", "Segments", "Accuracy", "Balanced acc.", "Macro F1"],
        )

        subject_col = "subject_id" if "subject_id" in fold_df.columns else "test_subject_id"
        _add_table_pages(
            pdf,
            "Metrics by fold",
            fold_df,
            ["fold_name", subject_col, "test_fold", *CORE_METRICS],
            ["Fold", "Subject", "Test fold", "Accuracy", "Balanced acc.", "Macro F1"],
            rows_per_page=22,
        )

        image_entries: List[tuple[str, Path]] = []
        if overall_confusion is not None:
            image_entries.append(("Overall", overall_confusion))
        image_entries.extend(subject_confusions)
        for start in range(0, len(image_entries), 4):
            fig, axes = plt.subplots(2, 2, figsize=(11.69, 8.27))
            for ax in axes.flat:
                ax.axis("off")
            for ax, (name, path) in zip(axes.flat, image_entries[start : start + 4]):
                ax.imshow(mpimg.imread(path))
                ax.set_title(name, fontsize=10)
                ax.axis("off")
            fig.suptitle("Overall and subject confusion matrices", fontsize=15)
            fig.tight_layout()
            pdf.savefig(fig)
            plt.close(fig)

        image_entries = []
        image_entries.extend(
            (path.parent.name, path)
            for path in sorted(experiment_dir.glob("*/test_confusion.png"))
        )
        for start in range(0, len(image_entries), 4):
            fig, axes = plt.subplots(2, 2, figsize=(11.69, 8.27))
            for ax in axes.flat:
                ax.axis("off")
            for ax, (name, path) in zip(axes.flat, image_entries[start : start + 4]):
                ax.imshow(mpimg.imread(path))
                ax.set_title(name, fontsize=10)
                ax.axis("off")
            fig.suptitle("Test confusion matrices", fontsize=15)
            fig.tight_layout()
            pdf.savefig(fig)
            plt.close(fig)
    return report_path


def create_experiment_report(
    experiment_dir: Path,
    cfg: Config,
    records: Iterable[Dict[str, Any]],
) -> Dict[str, Path | None]:
    fold_df = pd.DataFrame(records)
    fold_path = experiment_dir / f"{cfg.SPLIT_MODE}_results.csv"
    fold_df.to_csv(fold_path, index=False)

    summary = build_summary(fold_df)
    summary_path = experiment_dir / f"{cfg.SPLIT_MODE}_results_summary.csv"
    pd.DataFrame([summary]).to_csv(summary_path, index=False)

    subject_df = build_subject_results(experiment_dir, cfg)
    subject_path = experiment_dir / "subject_results.csv"
    subject_df.to_csv(subject_path, index=False)

    overall_confusion = save_overall_confusion(experiment_dir, cfg)
    subject_confusions = save_subject_confusions(experiment_dir, cfg)
    metadata_path = write_experiment_metadata(experiment_dir, cfg, fold_df, summary)
    pdf_path = generate_pdf_report(
        experiment_dir,
        cfg,
        fold_df,
        subject_df,
        summary,
        overall_confusion,
        subject_confusions,
    )
    return {
        "fold_results": fold_path,
        "summary": summary_path,
        "subject_results": subject_path,
        "metadata": metadata_path,
        "overall_confusion": overall_confusion,
        "pdf": pdf_path,
    }
