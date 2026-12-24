from __future__ import annotations

import json
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
import torch
import torch.nn as nn

from .common import RunLogger, count_parameters, ensure_dir, prepare_experiment_output, resolve_existing_path, set_seed, unwrap_model
from .config import Config
from .models import architecture_source_path, build_model
from .phase1_input import SEEDVIIStore, iter_fold_specs, prepare_fold
from .phase2_train import build_segment_class_weights, fit_model
from .phase3_evaluate import evaluate_model
from .progress import TrainingProgressReporter
from .reporting import create_experiment_report, initialize_experiment_metadata
from .tracking import MLflowTracker


def load_store(cfg: Config) -> SEEDVIIStore:
    eeg_dir = resolve_existing_path(cfg.EEG_FEATURE_DIR_CANDIDATES, "EEG feature directory")
    eye_dir = resolve_existing_path(cfg.EYE_FEATURE_DIR_CANDIDATES, "Eye feature directory")
    cont_dir = resolve_existing_path(cfg.CONTINUOUS_LABEL_DIR_CANDIDATES, "continuous label directory")
    label_path = resolve_existing_path(cfg.LABEL_PATH_CANDIDATES, "emotion label spreadsheet")
    return SEEDVIIStore(
        eeg_feature_dir=eeg_dir,
        eye_feature_dir=eye_dir,
        continuous_label_dir=cont_dir,
        label_path=label_path,
        eeg_prefix_priority=cfg.EEG_FEATURE_PREFIX_PRIORITY,
        strict_segment_alignment=cfg.STRICT_SEGMENT_ALIGNMENT,
        cache_enabled=cfg.DATA_CACHE_ENABLED,
        cache_rebuild=cfg.DATA_CACHE_REBUILD,
        cache_dir=cfg.DATA_CACHE_DIR,
        cache_namespace=cfg.SPLIT_MODE,
        cache_load_to_ram=cfg.DATA_CACHE_LOAD_TO_RAM,
    )


def run_one_fold(
    store: SEEDVIIStore,
    spec,
    cfg: Config,
    tracker: MLflowTracker,
    experiment_dir: Path,
    progress_reporter: TrainingProgressReporter,
    architecture_path: Path,
    nested_mlflow: bool,
) -> Dict[str, Any]:
    # Reset a stable, fold-specific RNG state.  Without this, a model's random
    # parameter count/initialization changes the RNG state inherited by later
    # folds, making cross-backbone comparisons depend on execution order.
    sid = int(spec.metadata.get("subject_id", spec.metadata.get("test_subject_id", 0)))
    fold_id = int(spec.metadata.get("test_fold", 0))
    fold_seed = int(cfg.SEED + sid * 10_000 + fold_id)
    set_seed(fold_seed, cfg.DETERMINISTIC)
    run_dir = ensure_dir(experiment_dir / spec.fold_name)
    with open(run_dir / "config.json", "w", encoding="utf-8") as f:
        json.dump(asdict(cfg), f, indent=2, ensure_ascii=False)

    prepared = prepare_fold(store, spec, cfg)
    with open(run_dir / "split_info.json", "w", encoding="utf-8") as f:
        json.dump(prepared.split_info, f, indent=2, ensure_ascii=False)

    device = torch.device(cfg.DEVICE)
    model = build_model(cfg)
    if cfg.MULTI_GPU and torch.cuda.device_count() > 1 and device.type == "cuda":
        model = nn.DataParallel(model)
    model.to(device)

    params = count_parameters(model)
    class_weights = build_segment_class_weights(prepared.train_ds, cfg)
    if class_weights is not None:
        class_weights = class_weights.to(device)

    logger = RunLogger(run_dir, cfg)
    logger.event({"event": "fold_start", "fold_name": spec.fold_name, "model": cfg.MODEL_NAME, "fold_seed": fold_seed})

    fold_tags = {**spec.metadata, "fold_seed": fold_seed, "split_mode": cfg.SPLIT_MODE}
    with tracker.fold_run(spec.fold_name, nested=nested_mlflow, tags=fold_tags):
        tracker.log_config(cfg)
        tracker.log_dict(asdict(cfg), "config.json")
        tracker.log_architecture_file(architecture_path)
        tracker.log_dict(prepared.split_info, f"folds/{spec.fold_name}/split_info.json")
        tracker.log_metrics({**params, "fold_seed": fold_seed})

        train_info = fit_model(
            model,
            prepared.train_loader,
            prepared.val_loader,
            cfg,
            device,
            class_weights,
            run_dir,
            logger,
            tracker,
            progress_reporter,
        )

        # PHASE 3 happens only after the best checkpoint is restored.
        test_metrics = evaluate_model(model, prepared.test_loader, cfg, device, out_dir=run_dir, split_name="test")
        tracker.log_metrics({f"test_{k}": v for k, v in test_metrics.items()})
        tracker.log_pytorch_model(unwrap_model(model), name="model")

        checkpoint = Path(train_info["checkpoint"])
        if cfg.MLFLOW_LOG_CHECKPOINT and checkpoint.exists():
            tracker.log_artifact(checkpoint, artifact_path=f"folds/{spec.fold_name}/checkpoints")
        if cfg.MLFLOW_LOG_ARTIFACTS:
            for artifact_name in [
                "config.json",
                "split_info.json",
                "epoch_metrics.csv",
                "test_segment_predictions.csv",
                "test_confusion.png",
                "test_classification_report.json",
            ]:
                tracker.log_artifact(run_dir / artifact_name, artifact_path=f"folds/{spec.fold_name}/artifacts")

    result = {
        "fold_name": spec.fold_name,
        "fold_seed": fold_seed,
        **spec.metadata,
        **params,
        **train_info,
        **{f"test_{k}": v for k, v in test_metrics.items()},
    }
    pd.DataFrame([result]).to_csv(run_dir / "fold_result.csv", index=False)
    logger.event({"event": "fold_end", **result})
    logger.close()
    return result


def summarize_results(
    records: List[Dict[str, Any]],
    cfg: Config,
    experiment_dir: Path,
) -> tuple[pd.DataFrame, Dict[str, Path | None]]:
    artifacts = create_experiment_report(experiment_dir, cfg, records)
    return pd.DataFrame(records), artifacts


def run_experiment(cfg: Config) -> pd.DataFrame:
    set_seed(cfg.SEED, cfg.DETERMINISTIC)
    experiment_dir = prepare_experiment_output(cfg)
    initialize_experiment_metadata(experiment_dir, cfg)
    print(f"Local experiment output: {experiment_dir}")
    progress = TrainingProgressReporter(cfg, experiment_dir)
    start = time.time()
    try:
        store = load_store(cfg)
        tracker = MLflowTracker(cfg)
        model_architecture_path = architecture_source_path(cfg)
        if tracker.enabled:
            print(f"MLflow experiment: {tracker.experiment_name}")
        records = []

        # Materialize once so the parent MLflow run can describe the full CV job.
        fold_specs = list(iter_fold_specs(store, cfg))
        progress.set_fold_count(len(fold_specs))
        if cfg.SPLIT_MODE == "within":
            subject_specs: Dict[int, List[Any]] = {}
            for spec in fold_specs:
                subject_specs.setdefault(int(spec.metadata["subject_id"]), []).append(spec)

            completed_folds = 0
            for subject_id, specs in subject_specs.items():
                subject_tags = {
                    "model": cfg.MODEL_NAME,
                    "split_mode": "within",
                    "run_scope": "subject_cv",
                    "fold_count": len(specs),
                    "study_type": cfg.STUDY_TYPE,
                    "screening_subset_name": cfg.SCREENING_SUBSET_NAME,
                    "ablation_group": cfg.ABLATION_GROUP,
                    "ablation_variant": cfg.ABLATION_VARIANT,
                }
                subject_records = []
                with tracker.subject_run(subject_id, tags=subject_tags):
                    tracker.log_config(cfg)
                    tracker.log_dict(asdict(cfg), "config.json")
                    tracker.log_architecture_file(model_architecture_path)
                    for spec in specs:
                        completed_folds += 1
                        progress.start_fold(completed_folds, spec.fold_name)
                        print("\n" + "=" * 96)
                        print(f"{cfg.MODEL_NAME} | {spec.fold_name} | split=within")
                        print("=" * 96)
                        record = run_one_fold(
                            store,
                            spec,
                            cfg,
                            tracker,
                            experiment_dir,
                            progress,
                            model_architecture_path,
                            True,
                        )
                        records.append(record)
                        subject_records.append(record)
                        progress.finish_fold()
                    tracker.log_metrics_summary(subject_records)
        else:
            for fold_index, spec in enumerate(fold_specs, start=1):
                progress.start_fold(fold_index, spec.fold_name)
                print("\n" + "=" * 96)
                print(f"{cfg.MODEL_NAME} | {spec.fold_name} | split=cross")
                print("=" * 96)
                records.append(
                    run_one_fold(
                        store,
                        spec,
                        cfg,
                        tracker,
                        experiment_dir,
                        progress,
                        model_architecture_path,
                        False,
                    )
                )
                progress.finish_fold()

        df, report_artifacts = summarize_results(records, cfg, experiment_dir)
        if cfg.MLFLOW_LOG_ARTIFACTS:
            tracker.log_final_artifacts(
                [artifact for artifact in report_artifacts.values() if artifact is not None],
                artifact_path="report",
            )

        progress.complete()
        print(f"Finished in {(time.time() - start) / 60:.2f} minutes")
        return df
    except KeyboardInterrupt:
        progress.stopped()
        raise
    except BaseException as exc:
        progress.failed(exc)
        raise
