from __future__ import annotations

import importlib
from pathlib import Path

import torch.nn as nn

from ..config import Config


def load_model_module(cfg: Config):
    model_name = cfg.MODEL_NAME.strip()
    if not model_name:
        raise ValueError("MODEL_NAME cannot be empty.")
    try:
        return importlib.import_module(f".{model_name}", package=__package__)
    except ModuleNotFoundError as exc:
        raise ValueError(f"Cannot find model: models/{model_name}.py") from exc


def architecture_source_path(cfg: Config) -> Path:
    module = load_model_module(cfg)
    if not getattr(module, "__file__", None):
        raise ValueError(f"Cannot resolve source file for model: {cfg.MODEL_NAME}")
    return Path(module.__file__).resolve()


def build_model(cfg: Config) -> nn.Module:
    """
    Automatically load model from:

        models/<MODEL_NAME>.py

    Every model file must expose:

        build_model(cfg) -> nn.Module
    """

    model_name = cfg.MODEL_NAME.strip()
    module = load_model_module(cfg)

    factory = getattr(module, "build_model", None)

    if factory is None:
        raise ValueError(
            f"models/{model_name}.py must define:\n\n"
            f"def build_model(cfg):\n"
            f"    return YourModel(cfg)"
        )

    model = factory(cfg)

    if not isinstance(model, nn.Module):
        raise TypeError(
            f"{model_name}.build_model(cfg) must return nn.Module, "
            f"got {type(model).__name__}"
        )

    loss_factory = getattr(module, "build_loss", None)
    if loss_factory is not None:
        if not callable(loss_factory):
            raise TypeError(f"models/{model_name}.py build_loss must be callable")
        architecture_loss = loss_factory(cfg)
        if not callable(architecture_loss):
            raise TypeError(
                f"{model_name}.build_loss(cfg) must return a callable loss, "
                f"got {type(architecture_loss).__name__}"
            )
        # When the custom loss is an nn.Module, assigning it here registers
        # learnable loss parameters and moves them with model.to(device).
        model._architecture_loss = architecture_loss

    return model


__all__ = ["architecture_source_path", "build_model", "load_model_module"]
