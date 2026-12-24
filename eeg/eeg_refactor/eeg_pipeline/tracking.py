from __future__ import annotations

import math
import warnings
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, Iterator, Optional, Sequence

from .config import Config

try:
    import mlflow
except Exception:
    mlflow = None


def _safe_value(v: Any) -> Any:
    if isinstance(v, (str, int, float, bool)) or v is None:
        return v
    if isinstance(v, (tuple, list, dict)):
        return str(v)
    return str(v)


def _finite_metrics(metrics: Dict[str, Any]) -> Dict[str, float]:
    out = {}
    for k, v in metrics.items():
        try:
            fv = float(v)
            if math.isfinite(fv):
                out[k] = fv
        except Exception:
            pass
    return out


def make_experiment_name(cfg: Config) -> str:
    """Use one stable MLflow experiment per architecture and protocol."""
    return f"SEED_VII_{cfg.MODEL_NAME}_{cfg.SPLIT_MODE}"


class MLflowTracker:
    """Small MLflow adapter so the training code is not coupled to MLflow APIs."""

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.enabled = bool(cfg.MLFLOW_ENABLED and mlflow is not None)
        self.active = False
        self.current_fold: Optional[str] = None
        self.primary_run_ids = []
        self.experiment_name = make_experiment_name(cfg)
        if cfg.MLFLOW_ENABLED and mlflow is None:
            self._handle_error(RuntimeError("MLflow is enabled but package 'mlflow' is not installed."))

        if self.enabled:
            try:
                mlflow.set_tracking_uri(cfg.MLFLOW_TRACKING_URI)
                mlflow.set_experiment(self.experiment_name)
            except Exception as exc:
                self.enabled = False
                self._handle_error(exc)

    def _handle_error(self, exc: Exception) -> None:
        if self.cfg.MLFLOW_FAIL_FAST:
            raise exc
        warnings.warn(f"MLflow disabled for this process: {exc}")

    @contextmanager
    def subject_run(self, subject_id: int, tags: Optional[Dict[str, Any]] = None) -> Iterator["MLflowTracker"]:
        """Open the within-subject parent run that owns four nested fold runs."""
        if not self.enabled:
            yield self
            return
        run_name = f"subject_{int(subject_id):02d}"
        merged_tags = {"run_level": "subject", "subject_id": int(subject_id), **(tags or {})}
        try:
            run = mlflow.start_run(run_name=run_name, tags={k: str(v) for k, v in merged_tags.items()})
        except Exception as exc:
            self.enabled = False
            self._handle_error(exc)
            yield self
            return

        self.active = True
        self.primary_run_ids.append(run.info.run_id)
        try:
            yield self
        finally:
            self.active = False
            self.current_fold = None
            try:
                mlflow.end_run()
            except Exception as exc:
                self._handle_error(exc)

    @contextmanager
    def fold_run(
        self,
        fold_name: str,
        nested: Optional[bool] = None,
        tags: Optional[Dict[str, Any]] = None,
    ) -> Iterator["MLflowTracker"]:
        """Open a real fold run, or retain legacy metric namespacing when omitted."""
        previous_fold = self.current_fold
        if nested is None or not self.enabled:
            self.current_fold = fold_name
            try:
                yield self
            finally:
                self.current_fold = previous_fold
            return

        previous_active = self.active
        merged_tags = {"run_level": "fold", "fold_name": fold_name, **(tags or {})}
        try:
            run = mlflow.start_run(
                run_name=fold_name,
                nested=bool(nested),
                tags={k: str(v) for k, v in merged_tags.items()},
            )
        except Exception as exc:
            self._handle_error(exc)
            yield self
            return

        self.active = True
        self.current_fold = None
        if not nested:
            self.primary_run_ids.append(run.info.run_id)
        try:
            yield self
        finally:
            self.current_fold = previous_fold
            self.active = previous_active
            try:
                mlflow.end_run()
            except Exception as exc:
                self._handle_error(exc)

    def _metric_name(self, name: str) -> str:
        return f"{self.current_fold}/{name}" if self.current_fold else name

    def log_config(self, cfg: Config) -> None:
        if not (self.enabled and self.active):
            return
        try:
            mlflow.log_params({k: _safe_value(v) for k, v in asdict(cfg).items()})
        except Exception as exc:
            self._handle_error(exc)

    def log_metrics(self, metrics: Dict[str, Any], step: Optional[int] = None) -> None:
        if not (self.enabled and self.active):
            return
        clean = _finite_metrics(metrics)
        if not clean:
            return
        try:
            mlflow.log_metrics({self._metric_name(k): v for k, v in clean.items()}, step=step)
        except Exception as exc:
            self._handle_error(exc)

    def log_dict(self, payload: Dict[str, Any], artifact_file: str) -> None:
        if not (self.enabled and self.active):
            return
        try:
            mlflow.log_dict(payload, artifact_file)
        except Exception as exc:
            self._handle_error(exc)

    def log_artifact(self, path: Path, artifact_path: Optional[str] = None) -> None:
        if not (self.enabled and self.active and path.exists()):
            return
        try:
            mlflow.log_artifact(str(path), artifact_path=artifact_path)
        except Exception as exc:
            self._handle_error(exc)

    def log_artifacts(self, directory: Path, artifact_path: Optional[str] = None) -> None:
        if not (self.enabled and self.active and directory.exists()):
            return
        try:
            mlflow.log_artifacts(str(directory), artifact_path=artifact_path)
        except Exception as exc:
            self._handle_error(exc)

    def log_pytorch_model(self, model: Any, name: str = "model") -> None:
        if not (self.enabled and self.active and self.cfg.MLFLOW_LOG_MODEL):
            return
        try:
            mlflow.pytorch.log_model(model, name=name, serialization_format="pickle")
        except Exception as exc:
            self._handle_error(exc)

    def log_architecture_file(self, path: Path) -> None:
        if not self.cfg.MLFLOW_LOG_ARCHITECTURE:
            return
        self.log_artifact(path, artifact_path="architecture")

    def log_metrics_summary(self, records: Sequence[Dict[str, Any]]) -> None:
        if not records:
            return
        metric_names = sorted(
            {
                key
                for record in records
                for key in record
                if key.startswith("test_segment_") or key == "train_time_sec"
            }
        )
        aggregate: Dict[str, float] = {}
        for name in metric_names:
            values = _finite_metrics({str(index): row.get(name) for index, row in enumerate(records)}).values()
            values = list(values)
            if values:
                mean = sum(values) / len(values)
                variance = sum((value - mean) ** 2 for value in values) / len(values)
                aggregate[f"mean_{name}"] = mean
                aggregate[f"std_{name}"] = math.sqrt(variance)
        self.log_metrics(aggregate)

    def log_final_artifacts(self, paths: Sequence[Path], artifact_path: str = "report") -> None:
        """Attach final aggregate reports to every within parent or cross run."""
        if not self.enabled:
            return
        existing = [Path(path) for path in paths if path is not None and Path(path).exists()]
        client = mlflow.MlflowClient(tracking_uri=self.cfg.MLFLOW_TRACKING_URI)
        for run_id in dict.fromkeys(self.primary_run_ids):
            try:
                for path in existing:
                    client.log_artifact(run_id, str(path), artifact_path=artifact_path)
            except Exception as exc:
                self._handle_error(exc)
