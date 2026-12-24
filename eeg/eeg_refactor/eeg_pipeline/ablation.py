"""Knowledge-driven within-subject ablation study through the canonical runner."""
from __future__ import annotations

import json
import subprocess
import sys
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Dict

from .config import Config, PROJECT_ROOT
from .runner import run_experiment


SUBSET_NAME = "within_s6_v1"
SUBJECTS = [2, 5, 6, 8, 12, 20]
FOLDS = [1, 2, 3, 4]


@dataclass(frozen=True)
class AblationCase:
    model: str
    group: str
    variant: str
    overrides: Dict[str, object] = field(default_factory=dict)


PHASE1_CASES = (
    AblationCase("rit", "rit_region_objective", "no_region"),
    AblationCase("rit", "rit_region_objective", "classification_only"),
)


def _completed(case: AblationCase) -> Path | None:
    architecture_dir = Path(Config().OUTPUT_ROOT) / case.model
    for manifest_path in architecture_dir.glob("*/experiment.json"):
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if (
            manifest.get("status") == "completed"
            and manifest.get("study_type") == "ablation"
            and manifest.get("screening_subset_name") == SUBSET_NAME
            and manifest.get("ablation_group") == case.group
            and manifest.get("ablation_variant") == case.variant
            and int(manifest.get("fold_count", 0)) == len(SUBJECTS) * len(FOLDS)
        ):
            return manifest_path.parent
    return None


def _notify(message: str) -> None:
    script = PROJECT_ROOT / "send_telegram.py"
    try:
        subprocess.run([sys.executable, str(script), message], check=False)
    except OSError as exc:
        print(f"Telegram notification failed: {exc}")


def run_phase1(*, tracking_uri: str | None = None, disable_mlflow: bool = False) -> None:
    batch_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    failures = []
    for index, case in enumerate(PHASE1_CASES, start=1):
        existing = _completed(case)
        if existing is not None:
            print(f"[{index}/{len(PHASE1_CASES)}] skip completed {case.group}/{case.variant}: {existing}")
            continue

        cfg = Config()
        cfg.MODEL_NAME = case.model
        cfg.SPLIT_MODE = "within"
        cfg.STUDY_TYPE = "ablation"
        cfg.SCREENING_SUBSET_NAME = SUBSET_NAME
        cfg.WITHIN_SUBJECT_IDS = list(SUBJECTS)
        cfg.WITHIN_TEST_FOLDS = list(FOLDS)
        cfg.ABLATION_GROUP = case.group
        cfg.ABLATION_VARIANT = case.variant
        cfg.ABLATION_PARENT_ARCHITECTURE = case.model
        cfg.RUN_TAG = "within_knowledge_ablation"
        cfg.EXPERIMENT_NAME = f"{case.model}_ablation_{case.variant}_{SUBSET_NAME}_{batch_id}"
        if tracking_uri:
            cfg.MLFLOW_TRACKING_URI = tracking_uri
        if disable_mlflow:
            cfg.MLFLOW_ENABLED = False
        for key, value in case.overrides.items():
            setattr(cfg, key, value)

        output = Path(cfg.OUTPUT_ROOT) / case.model / cfg.EXPERIMENT_NAME
        print(f"\n[{index}/{len(PHASE1_CASES)}] {case.group}/{case.variant}\nOutput: {output}")
        try:
            run_experiment(cfg)
        except BaseException as exc:
            failures.append(f"{case.group}/{case.variant}")
            _notify(
                f"Ablation thất bại: {case.group}/{case.variant}; lỗi: {type(exc).__name__}: {exc}; output: {output}"
            )
            if isinstance(exc, KeyboardInterrupt):
                raise
            continue
        _notify(
            f"Ablation hoàn tất: {case.group}/{case.variant}; trạng thái: success; "
            f"subset: {SUBSET_NAME}; output: {output}"
        )

    if failures:
        _notify(f"Ablation phase 1 hoàn tất có lỗi: {','.join(failures)}")
        raise RuntimeError(f"Failed ablations: {', '.join(failures)}")
    _notify(f"Ablation phase 1 hoàn tất: success; subset: {SUBSET_NAME}; variants: {len(PHASE1_CASES)}")
