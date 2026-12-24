from __future__ import annotations

import argparse

from eeg_pipeline import Config
from eeg_pipeline.runner import run_experiment
from eeg_pipeline.ablation import run_phase1
from eeg_pipeline.cross_batch import run_ranked_cross


def _int_list(value: str) -> list[int]:
    try:
        values = [int(item.strip()) for item in value.split(",") if item.strip()]
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected comma-separated integers") from exc
    if not values:
        raise argparse.ArgumentTypeError("list cannot be empty")
    return values


def parse_args():
    p = argparse.ArgumentParser(description="SEED-VII modular EEG architecture runner")
    p.add_argument("--split-mode", choices=["within", "cross"], default="within")
    p.add_argument("--model", default="rit")
    p.add_argument("--experiment-name", default=None)
    p.add_argument("--max-folds", type=int, default=None)
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--tracking-uri", default=None)
    p.add_argument("--disable-mlflow", action="store_true")
    p.add_argument("--within-subject-ids", type=_int_list, default=None)
    p.add_argument("--within-test-folds", type=_int_list, default=None)
    p.add_argument("--study-type", choices=["benchmark", "screening", "ablation"], default="benchmark")
    p.add_argument("--screening-subset-name", default="")
    p.add_argument("--ablation-group", default="")
    p.add_argument("--ablation-variant", default="")
    p.add_argument("--ablation-parent-architecture", default="")
    p.add_argument("--aux-modality-loss-weight", type=float, default=None)
    p.add_argument("--intensity-loss-weight", type=float, default=None)
    p.add_argument("--rit-objective-kind", choices=["classification", "intensity", "modality_aux", "joint"], default=None)
    p.add_argument("--within-ablation-phase", type=int, choices=[1], default=None)
    p.add_argument("--cross-all-within-ranked", action="store_true")
    args = p.parse_args()
    if args.within_ablation_phase is not None or args.cross_all_within_ranked:
        return args
    if args.split_mode != "within" and (args.within_subject_ids or args.within_test_folds):
        p.error("--within-subject-ids/--within-test-folds require --split-mode within")
    if args.within_subject_ids and (len(set(args.within_subject_ids)) != len(args.within_subject_ids) or not all(1 <= value <= 20 for value in args.within_subject_ids)):
        p.error("--within-subject-ids must contain unique values in 1..20")
    if args.within_test_folds and (len(set(args.within_test_folds)) != len(args.within_test_folds) or not all(1 <= value <= 4 for value in args.within_test_folds)):
        p.error("--within-test-folds must contain unique values in 1..4")
    uses_subset = bool(args.within_subject_ids or args.within_test_folds or args.max_folds is not None)
    if uses_subset and args.study_type == "benchmark":
        p.error("limited folds/subjects must be explicitly labeled --study-type screening or ablation")
    if args.study_type in {"screening", "ablation"} and not args.screening_subset_name:
        p.error("screening/ablation runs require --screening-subset-name")
    if args.study_type == "screening" and not uses_subset:
        p.error("screening runs require an explicit subject/fold limit")
    if args.study_type == "ablation" and (not args.ablation_group or not args.ablation_variant):
        p.error("ablation runs require --ablation-group and --ablation-variant")
    return args


def main():
    args = parse_args()
    if args.within_ablation_phase == 1:
        run_phase1(tracking_uri=args.tracking_uri, disable_mlflow=args.disable_mlflow)
        return
    if args.cross_all_within_ranked:
        run_ranked_cross(tracking_uri=args.tracking_uri, disable_mlflow=args.disable_mlflow)
        return
    cfg = Config()
    cfg.SPLIT_MODE = args.split_mode
    cfg.MODEL_NAME = args.model
    cfg.MAX_FOLDS = args.max_folds
    cfg.WITHIN_SUBJECT_IDS = args.within_subject_ids
    cfg.WITHIN_TEST_FOLDS = args.within_test_folds
    cfg.STUDY_TYPE = args.study_type
    cfg.SCREENING_SUBSET_NAME = args.screening_subset_name
    cfg.ABLATION_GROUP = args.ablation_group
    cfg.ABLATION_VARIANT = args.ablation_variant
    cfg.ABLATION_PARENT_ARCHITECTURE = args.ablation_parent_architecture
    if args.aux_modality_loss_weight is not None:
        cfg.MAET_AUX_MODALITY_LOSS_WEIGHT = args.aux_modality_loss_weight
    if args.intensity_loss_weight is not None:
        cfg.RIT_INTENSITY_LOSS_WEIGHT = args.intensity_loss_weight
    if args.rit_objective_kind is not None:
        cfg.RIT_OBJECTIVE_KIND = args.rit_objective_kind
    if args.experiment_name:
        cfg.EXPERIMENT_NAME = args.experiment_name
    if args.epochs is not None:
        cfg.EPOCHS = args.epochs
    if args.batch_size is not None:
        cfg.BATCH_SIZE = args.batch_size
    if args.tracking_uri:
        cfg.MLFLOW_TRACKING_URI = args.tracking_uri
    if args.disable_mlflow:
        cfg.MLFLOW_ENABLED = False

    df = run_experiment(cfg)
    print(df.head())


if __name__ == "__main__":
    main()
