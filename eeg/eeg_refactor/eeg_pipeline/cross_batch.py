"""Run full cross-subject benchmarks ranked by completed full-within Macro F1."""
from __future__ import annotations

import json
import subprocess
import sys
from dataclasses import fields
from datetime import datetime
from pathlib import Path
from typing import Any

from .config import Config, PROJECT_ROOT
from .runner import run_experiment


def _read_json(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        return payload if isinstance(payload, dict) else {}
    except (OSError, ValueError):
        return {}


def _fold_config(experiment_dir: Path) -> dict[str, Any]:
    for path in sorted(experiment_dir.glob("*/config.json")):
        payload = _read_json(path)
        if payload:
            return payload
    return {}


def ranked_full_within() -> list[dict[str, Any]]:
    """Return the best completed 80-fold within experiment per architecture."""
    output_root = Path(Config().OUTPUT_ROOT)
    best: dict[str, dict[str, Any]] = {}
    for manifest_path in output_root.glob("*/*/experiment.json"):
        manifest = _read_json(manifest_path)
        metrics = manifest.get("average_metrics") or {}
        macro_f1 = metrics.get("macro_f1")
        if (
            manifest.get("status") != "completed"
            or manifest.get("run_type") != "within"
            or int(manifest.get("fold_count") or 0) != 80
            or macro_f1 is None
            or manifest.get("study_type", "benchmark") != "benchmark"
        ):
            continue
        architecture = str(manifest.get("architecture") or manifest_path.parents[1].name)
        candidate = {
            "architecture": architecture,
            "within_macro_f1": float(macro_f1),
            "source_experiment": manifest.get("experiment_name") or manifest_path.parent.name,
            "source_dir": manifest_path.parent,
            "source_config": _fold_config(manifest_path.parent),
        }
        if architecture not in best or candidate["within_macro_f1"] > best[architecture]["within_macro_f1"]:
            best[architecture] = candidate
    return sorted(best.values(), key=lambda row: (-row["within_macro_f1"], row["architecture"]))


def _completed_cross(architecture: str) -> Path | None:
    architecture_dir = Path(Config().OUTPUT_ROOT) / architecture
    for manifest_path in architecture_dir.glob("*/experiment.json"):
        manifest = _read_json(manifest_path)
        if (
            manifest.get("status") == "completed"
            and manifest.get("run_type") == "cross"
            and int(manifest.get("fold_count") or 0) == 20
            and manifest.get("study_type", "benchmark") == "benchmark"
        ):
            return manifest_path.parent
    return None


def _notify(message: str) -> None:
    script = PROJECT_ROOT / "send_telegram.py"
    try:
        subprocess.run([sys.executable, str(script), message], check=False)
    except OSError as exc:
        print(f"Telegram notification failed: {exc}")


def _config_from_within(row: dict[str, Any], batch_id: str) -> Config:
    cfg = Config()
    saved = row["source_config"]
    for item in fields(Config):
        if item.name in saved:
            setattr(cfg, item.name, saved[item.name])

    architecture = row["architecture"]
    cfg.MODEL_NAME = architecture
    cfg.SPLIT_MODE = "cross"
    cfg.EXPERIMENT_NAME = f"{architecture}_full_cross_{batch_id}"
    cfg.RUN_TAG = "cross_ranked_from_full_within"
    cfg.STUDY_TYPE = "benchmark"
    cfg.SCREENING_SUBSET_NAME = ""
    cfg.ABLATION_GROUP = ""
    cfg.ABLATION_VARIANT = ""
    cfg.ABLATION_PARENT_ARCHITECTURE = ""
    cfg.WITHIN_SUBJECT_IDS = None
    cfg.WITHIN_TEST_FOLDS = None
    cfg.CROSS_TEST_SUBJECT_IDS = None
    cfg.MAX_FOLDS = None
    return cfg


def run_ranked_cross(*, tracking_uri: str | None = None, disable_mlflow: bool = False) -> None:
    rows = ranked_full_within()
    if not rows:
        raise RuntimeError("No completed full-within architectures were found")

    batch_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    report_dir = PROJECT_ROOT / "reports" / "exploration"
    report_dir.mkdir(parents=True, exist_ok=True)
    plan_path = report_dir / f"cross_ranked_plan_{batch_id}.json"
    plan_path.write_text(
        json.dumps(
            {
                "batch_id": batch_id,
                "created_at": datetime.now().astimezone().isoformat(),
                "protocol": "cross",
                "required_folds": 20,
                "order_metric": "full_within_macro_f1_desc",
                "architectures": [
                    {
                        "rank": index,
                        "architecture": row["architecture"],
                        "within_macro_f1": row["within_macro_f1"],
                        "source_experiment": row["source_experiment"],
                    }
                    for index, row in enumerate(rows, start=1)
                ],
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    failures = []
    print(f"Cross batch {batch_id}: {len(rows)} architectures")
    print(f"Order: descending full-within Macro F1; plan: {plan_path}")
    for index, row in enumerate(rows, start=1):
        architecture = row["architecture"]
        existing = _completed_cross(architecture)
        if existing is not None:
            print(f"[{index}/{len(rows)}] skip completed {architecture}: {existing}")
            continue

        cfg = _config_from_within(row, batch_id)
        if tracking_uri:
            cfg.MLFLOW_TRACKING_URI = tracking_uri
        if disable_mlflow:
            cfg.MLFLOW_ENABLED = False
        output = Path(cfg.OUTPUT_ROOT) / architecture / cfg.EXPERIMENT_NAME
        print(
            f"\n[{index}/{len(rows)}] {architecture} | "
            f"within Macro F1={row['within_macro_f1']:.6f} | source={row['source_experiment']}\n"
            f"Output: {output}"
        )
        try:
            run_experiment(cfg)
        except BaseException as exc:
            failures.append(architecture)
            _notify(
                f"Cross thất bại: {architecture}; rank within: {index}/{len(rows)}; "
                f"lỗi: {type(exc).__name__}: {exc}; output: {output}"
            )
            if isinstance(exc, KeyboardInterrupt):
                raise
            continue
        _notify(
            f"Cross hoàn tất: {architecture}; trạng thái: success; rank within: {index}/{len(rows)}; "
            f"full 20 folds; output: {output}"
        )

    if failures:
        _notify(f"Cross ranked batch hoàn tất có lỗi: {','.join(failures)}; plan: {plan_path}")
        raise RuntimeError(f"Failed cross architectures: {', '.join(failures)}")
    _notify(f"Cross ranked batch hoàn tất: success; architectures: {len(rows)}; plan: {plan_path}")
