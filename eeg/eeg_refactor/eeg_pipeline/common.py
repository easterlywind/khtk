from __future__ import annotations

import json
import math
import os
import random
import re
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Sequence, Tuple, Union

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

try:
    from torch.utils.tensorboard import SummaryWriter
except Exception:
    SummaryWriter = None

from .config import Config


def set_seed(seed: int, deterministic: bool = False) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    else:
        torch.backends.cudnn.benchmark = True


def ensure_dir(path: Union[str, Path]) -> Path:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def safe_path_component(value: str, fallback: str) -> str:
    """Return a readable path component without allowing nested paths."""
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", str(value).strip())
    cleaned = cleaned.strip("._-")
    return cleaned or fallback


def prepare_experiment_output(cfg: Config) -> Path:
    """Resolve one stable output directory for the current invocation."""
    resolved = getattr(cfg, "_EXPERIMENT_OUTPUT_DIR", None)
    if resolved is not None:
        return Path(resolved)

    architecture = safe_path_component(cfg.MODEL_NAME, "unnamed_architecture")
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    if not str(cfg.EXPERIMENT_NAME).strip():
        cfg.EXPERIMENT_NAME = f"{cfg.SPLIT_MODE}_{stamp}"
    cfg.EXPERIMENT_NAME = safe_path_component(cfg.EXPERIMENT_NAME, "experiment")
    path = Path(cfg.OUTPUT_ROOT) / architecture / cfg.EXPERIMENT_NAME
    if path.exists():
        cfg.EXPERIMENT_NAME = f"{cfg.EXPERIMENT_NAME}_{stamp}"
        path = Path(cfg.OUTPUT_ROOT) / architecture / cfg.EXPERIMENT_NAME
    path = ensure_dir(path)
    cfg._EXPERIMENT_OUTPUT_DIR = str(path)
    return path


def resolve_existing_path(candidates: Sequence[str], kind: str) -> str:
    for p in candidates:
        if p and os.path.exists(p):
            return p
    raise FileNotFoundError(f"Cannot find {kind}. Tried:\n" + "\n".join(map(str, candidates)))


def safe_std(std: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    std = np.asarray(std, dtype=np.float32)
    std[~np.isfinite(std)] = 1.0
    std[std < eps] = 1.0
    return std


def count_parameters(model: nn.Module) -> Dict[str, int]:
    return {
        "params_total": int(sum(p.numel() for p in model.parameters())),
        "params_trainable": int(sum(p.numel() for p in model.parameters() if p.requires_grad)),
    }


def unwrap_model(model: nn.Module) -> nn.Module:
    return model.module if isinstance(model, nn.DataParallel) else model


def move_batch_to_device(batch: Dict[str, Any], device: torch.device) -> Dict[str, Any]:
    return {
        k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v)
        for k, v in batch.items()
    }


def scalar_to_float(x: Any) -> float:
    if isinstance(x, torch.Tensor):
        x = x.detach().float().cpu()
        return float(x.mean().item()) if x.numel() else float("nan")
    try:
        return float(x)
    except Exception:
        return float("nan")


class RunLogger:
    """Local JSONL/CSV/TensorBoard logger. MLflow is handled separately."""

    def __init__(self, out_dir: Union[str, Path], cfg: Config):
        self.out_dir = ensure_dir(out_dir)
        self.cfg = cfg
        self.jsonl_path = self.out_dir / "events.jsonl"
        self.epoch_csv_path = self.out_dir / "epoch_metrics.csv"
        self.rows = []
        self.tb = (
            SummaryWriter(log_dir=str(self.out_dir / "tensorboard"))
            if cfg.USE_TENSORBOARD and SummaryWriter is not None
            else None
        )

    def event(self, payload: Dict[str, Any]) -> None:
        payload = dict(payload)
        payload["time"] = time.strftime("%Y-%m-%d %H:%M:%S")
        with open(self.jsonl_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(payload, ensure_ascii=False) + "\n")

    def epoch(self, row: Dict[str, Any], stage: str = "train") -> None:
        row = dict(row)
        row["stage"] = stage
        self.rows.append(row)
        pd.DataFrame(self.rows).to_csv(self.epoch_csv_path, index=False)
        if self.tb is not None:
            step = int(row.get("epoch", len(self.rows)))
            for k, v in row.items():
                if isinstance(v, (int, float, np.floating)) and k != "epoch":
                    self.tb.add_scalar(f"{stage}/{k}", float(v), step)

    def close(self) -> None:
        if self.tb is not None:
            self.tb.close()


def create_optimizer(
    model: nn.Module,
    lr: float,
    weight_decay: float,
    betas: Tuple[float, float],
) -> torch.optim.Optimizer:
    decay, no_decay = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if param.ndim <= 1 or name.endswith("bias") or "norm" in name.lower():
            no_decay.append(param)
        else:
            decay.append(param)
    return torch.optim.AdamW(
        [
            {"params": decay, "weight_decay": weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ],
        lr=lr,
        betas=betas,
    )


def create_scheduler(optimizer, scheduler_name: str, epochs: int, warmup_epochs: int, steps_per_epoch: int):
    total_steps = max(1, epochs * max(1, steps_per_epoch))
    warmup_steps = max(0, warmup_epochs * max(1, steps_per_epoch))
    if scheduler_name == "none":
        return None
    if scheduler_name != "cosine":
        raise ValueError(f"Unknown scheduler={scheduler_name}")

    def lr_lambda(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, max(0.0, progress))))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def save_checkpoint(path: Union[str, Path], model: nn.Module, extra=None) -> None:
    payload = {"model": unwrap_model(model).state_dict()}
    if extra:
        payload.update(extra)
    torch.save(payload, path)


def load_model_checkpoint(path: Union[str, Path], model: nn.Module, strict: bool = True):
    ckpt = torch.load(path, map_location="cpu")
    unwrap_model(model).load_state_dict(ckpt["model"], strict=strict)
    return ckpt
