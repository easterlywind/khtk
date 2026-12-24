"""Atomic training progress snapshots consumed by the local dashboard."""
from __future__ import annotations

import json
import math
import os
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional

import psutil
import torch

from .config import Config, PROJECT_ROOT


class TrainingProgressReporter:
    def __init__(self, cfg: Config, experiment_dir: Path):
        self.cfg = cfg
        self.experiment_dir = Path(experiment_dir)
        self.started_at_epoch = time.time()
        self.total_folds = 0
        self.fold_index = 0
        self.state: Dict[str, Any] = {
            "run_id": f"{cfg.MODEL_NAME}__{cfg.EXPERIMENT_NAME}",
            "pid": os.getpid(),
            "architecture": cfg.MODEL_NAME,
            "experiment": cfg.EXPERIMENT_NAME,
            "split_mode": cfg.SPLIT_MODE,
            "output_dir": str(self.experiment_dir),
            "status": "preparing",
            "started_at": datetime.now().astimezone().isoformat(),
            "fold_index": 0,
            "fold_count": 0,
            "fold_name": None,
            "epoch": 0,
            "epochs": int(cfg.EPOCHS),
            "progress_percent": 0.0,
            "eta_seconds": None,
            "metrics": {},
        }
        status_dir = PROJECT_ROOT / "app" / "runtime" / "training"
        status_dir.mkdir(parents=True, exist_ok=True)
        safe_name = f"{cfg.MODEL_NAME}__{cfg.EXPERIMENT_NAME}".replace("/", "_")
        self.path = status_dir / f"{safe_name}.json"
        self._write()

    def _resources(self) -> Dict[str, Optional[float]]:
        memory = psutil.virtual_memory()
        process_rss = psutil.Process(os.getpid()).memory_info().rss
        resources: Dict[str, Optional[float]] = {
            "ram_used_gb": round(memory.used / 1024**3, 3),
            "ram_total_gb": round(memory.total / 1024**3, 3),
            "ram_percent": round(float(memory.percent), 1),
            "process_ram_gb": round(process_rss / 1024**3, 3),
            "vram_used_gb": None,
            "vram_total_gb": None,
            "process_vram_allocated_gb": None,
            "process_vram_reserved_gb": None,
        }
        if torch.cuda.is_available():
            try:
                free_bytes, total_bytes = torch.cuda.mem_get_info()
                resources.update(
                    {
                        "vram_used_gb": round((total_bytes - free_bytes) / 1024**3, 3),
                        "vram_total_gb": round(total_bytes / 1024**3, 3),
                        "process_vram_allocated_gb": round(torch.cuda.memory_allocated() / 1024**3, 3),
                        "process_vram_reserved_gb": round(torch.cuda.memory_reserved() / 1024**3, 3),
                    }
                )
            except Exception:
                pass
        return resources

    def _write(self) -> None:
        now = time.time()
        self.state["updated_at"] = datetime.now().astimezone().isoformat()
        self.state["elapsed_seconds"] = round(now - self.started_at_epoch, 1)
        self.state["resources"] = self._resources()
        temporary = self.path.with_suffix(f".tmp.{os.getpid()}")
        with temporary.open("w", encoding="utf-8") as handle:
            json.dump(self.state, handle, indent=2, ensure_ascii=False, allow_nan=False)
        os.replace(temporary, self.path)

    def set_fold_count(self, fold_count: int) -> None:
        self.total_folds = int(fold_count)
        self.state.update({"status": "running", "fold_count": self.total_folds})
        self._write()

    def start_fold(self, fold_index: int, fold_name: str) -> None:
        self.fold_index = int(fold_index)
        self.state.update(
            {
                "status": "running",
                "fold_index": self.fold_index,
                "fold_name": fold_name,
                "epoch": 0,
                "metrics": {},
            }
        )
        self._update_fraction((self.fold_index - 1) / max(1, self.total_folds))
        self._write()

    def update_epoch(self, epoch: int, epochs: int, metrics: Dict[str, Any]) -> None:
        fraction = (
            (self.fold_index - 1) + min(1.0, float(epoch) / max(1, int(epochs)))
        ) / max(1, self.total_folds)
        clean_metrics = {}
        for key, value in metrics.items():
            try:
                number = float(value)
                if math.isfinite(number):
                    clean_metrics[key] = round(number, 6)
            except (TypeError, ValueError):
                continue
        self.state.update({"epoch": int(epoch), "epochs": int(epochs), "metrics": clean_metrics})
        self._update_fraction(fraction)
        self._write()

    def finish_fold(self) -> None:
        self._update_fraction(self.fold_index / max(1, self.total_folds))
        self._write()

    def _update_fraction(self, fraction: float) -> None:
        fraction = min(max(float(fraction), 0.0), 1.0)
        elapsed = max(0.0, time.time() - self.started_at_epoch)
        self.state["progress_percent"] = round(fraction * 100.0, 2)
        self.state["eta_seconds"] = (
            round(elapsed * (1.0 - fraction) / fraction, 1) if 0.0 < fraction < 1.0 else None
        )

    def complete(self) -> None:
        self.state.update({"status": "completed", "progress_percent": 100.0, "eta_seconds": 0.0})
        self._write()

    def stopped(self) -> None:
        self.state.update({"status": "stopped", "eta_seconds": None})
        self._write()

    def failed(self, error: BaseException) -> None:
        self.state.update({"status": "failed", "eta_seconds": None, "error": str(error)[:1000]})
        self._write()
