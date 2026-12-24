"""RIT: MAET with a parallel regional-spectral EEG view and intensity regression."""
from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..config import Config, NEUTRAL_ID
from .maet import MAET, MultiViewEmbedding


# The project stores the canonical SEED 62-channel order but no channel-name
# metadata. These fixed groups follow that order's standard scalp layout; all 62
# channels are covered exactly once and the mapping is part of the model.
SEED_REGION_INDICES = (
    (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12),       # frontal / prefrontal
    (13, 14, 15, 16, 17, 18, 19, 20),                  # fronto-central
    (21, 22, 23, 24, 25, 26, 27, 28, 29, 30),          # central / temporal
    (31, 32, 33, 34, 35, 36, 37, 38, 39),              # temporo-parietal
    (40, 41, 42, 43, 44, 45, 46, 47),                  # parietal
    (48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61),  # occipital
)


class RegionalSpectralEmbedding(nn.Module):
    """Create one gated token per frequency band from regional electrode pools."""

    def __init__(self, dim: int, bands: int, dropout: float):
        super().__init__()
        self.bands = bands
        self.base = nn.ModuleList([nn.Linear(len(SEED_REGION_INDICES), dim) for _ in range(bands)])
        self.gate = nn.ModuleList([
            nn.Sequential(nn.Linear(len(SEED_REGION_INDICES), dim), nn.Sigmoid()) for _ in range(bands)
        ])
        self.norm = nn.LayerNorm(dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, eeg: torch.Tensor) -> torch.Tensor:
        if eeg.ndim != 3 or eeg.shape[1] != 62 or eeg.shape[2] != self.bands:
            raise ValueError(f"RegionalSpectralEmbedding expects [B,62,{self.bands}], got {tuple(eeg.shape)}")
        region_values = torch.stack([
            eeg.index_select(1, torch.tensor(indices, device=eeg.device)).mean(dim=1)
            for indices in SEED_REGION_INDICES
        ], dim=1)  # [B, 6 regions, 5 bands]
        tokens = []
        for band in range(self.bands):
            regional_band = region_values[:, :, band]
            tokens.append(self.base[band](regional_band) * self.gate[band](regional_band))
        return self.dropout(self.norm(torch.stack(tokens, dim=1)))


class RITEEGEmbedding(nn.Module):
    """Fuse MAET's global spectral view with the regional-spectral view per token."""

    def __init__(self, input_dim: int, dim: int, seq_len: int, bands: int, dropout: float, ablation: str = "full"):
        super().__init__()
        self.full = MultiViewEmbedding(input_dim, dim, seq_len)
        self.regional = RegionalSpectralEmbedding(dim, bands, dropout)
        self.fusion = nn.Sequential(nn.LayerNorm(dim * 2), nn.Linear(dim * 2, dim), nn.GELU())
        self.ablation = ablation

    def forward(self, eeg: torch.Tensor) -> torch.Tensor:
        if eeg.ndim == 2:
            eeg = eeg.view(eeg.size(0), 62, -1)
        full = self.full(eeg.flatten(start_dim=1))
        regional = self.regional(eeg)
        if self.ablation == "no_region":
            regional = torch.zeros_like(regional)
        elif self.ablation == "region_only":
            full = torch.zeros_like(full)
        return self.fusion(torch.cat([full, regional], dim=-1))


class RIT(MAET):
    """MAET backbone with the dual-view EEG encoder and a segment-intensity head."""

    VALID_ABLATIONS = {"full", "no_region", "region_only", "classification_only"}

    def __init__(self, cfg: Config):
        # Submodule names and creation order are load-bearing: they fix the
        # checkpoint keys and the seeded initialization.
        super().__init__(cfg)
        dim = int(cfg.MAET_EMBED_DIM)
        ablation = str(cfg.ABLATION_VARIANT).lower() if cfg.STUDY_TYPE == "ablation" else "full"
        if ablation not in self.VALID_ABLATIONS:
            raise ValueError(f"Unsupported RIT ablation: {ablation}")
        encoder_ablation = ablation if ablation in {"no_region", "region_only"} else "full"
        self.eeg_transform = RITEEGEmbedding(
            self.eeg_dim, dim, self.eeg_seq_len, int(cfg.EEG_BANDS), float(cfg.MAET_DROP_RATE), encoder_ablation
        )
        self.intensity_head = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim),
            nn.GELU(),
            nn.Linear(dim, 1),
            nn.Sigmoid(),
        )

    def _prepare_inputs(
        self, batch: Dict[str, torch.Tensor]
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        eeg = batch.get("eeg") if self.use_eeg else None
        eye = batch.get("eye") if self.use_eye else None
        if eeg is not None and (eeg.ndim != 3 or tuple(eeg.shape[1:]) != (self.eeg_channels, self.eeg_bands)):
            raise ValueError(f"RIT expects EEG [B,{self.eeg_channels},{self.eeg_bands}], got {tuple(eeg.shape)}")
        if eye is not None and (eye.ndim != 2 or eye.shape[1] != self.eye_dim):
            raise ValueError(f"RIT expects Eye [B,{self.eye_dim}], got {tuple(eye.shape)}")
        return eeg, eye

    def forward(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        outputs = super().forward(batch)
        outputs["intensity_pred"] = self.intensity_head(outputs["embedding"]).squeeze(-1)
        return outputs


class RITLoss(nn.Module):
    """Classification plus optional modality and continuous-intensity supervision."""

    VALID_KINDS = {"classification", "intensity", "modality_aux", "joint"}

    def __init__(self, cfg: Config):
        super().__init__()
        self.kind = str(cfg.RIT_OBJECTIVE_KIND).lower()
        if cfg.STUDY_TYPE == "ablation" and str(cfg.ABLATION_VARIANT).lower() == "classification_only":
            self.kind = "classification"
        if self.kind not in self.VALID_KINDS:
            raise ValueError(
                f"Unknown RIT_OBJECTIVE_KIND={self.kind!r}; use one of {sorted(self.VALID_KINDS)}"
            )
        self.label_smoothing = float(cfg.LABEL_SMOOTHING)
        self.focal_gamma = float(cfg.FOCAL_GAMMA)
        self.use_intensity_weights = bool(cfg.INTENSITY_WEIGHTED_CE)
        self.intensity_min_weight = float(cfg.SEGMENT_INTENSITY_MIN_WEIGHT)
        self.aux_weight = float(cfg.MAET_AUX_MODALITY_LOSS_WEIGHT)
        self.intensity_weight = float(cfg.RIT_INTENSITY_LOSS_WEIGHT)

    def _classification_loss(
        self,
        logits: torch.Tensor,
        labels: torch.Tensor,
        intensity: torch.Tensor,
        class_weights: Optional[torch.Tensor],
    ) -> torch.Tensor:
        weight = class_weights.to(logits.device) if class_weights is not None else None
        loss = F.cross_entropy(
            logits,
            labels,
            weight=weight,
            reduction="none",
            label_smoothing=self.label_smoothing,
        )
        if self.focal_gamma > 0:
            probability = logits.softmax(dim=-1).gather(1, labels.unsqueeze(1)).squeeze(1)
            loss = loss * (1.0 - probability).pow(self.focal_gamma)
        if self.use_intensity_weights:
            sample_weight = self.intensity_min_weight + (
                1.0 - self.intensity_min_weight
            ) * intensity.clamp(0.0, 1.0)
            sample_weight = torch.where(
                labels == NEUTRAL_ID,
                torch.ones_like(sample_weight),
                sample_weight,
            )
            loss = loss * sample_weight.to(loss.device, loss.dtype)
        return loss.mean()

    def forward(self, outputs, batch, class_weights):
        labels = batch["label"]
        intensity = batch["intensity"]
        classification = self._classification_loss(
            outputs["logits"], labels, intensity, class_weights
        )
        total = classification
        metrics = {"classification_ce": classification}

        if self.kind in {"modality_aux", "joint"}:
            aux_losses = [
                self._classification_loss(outputs[key], labels, intensity, class_weights)
                for key in ("eeg_logits", "eye_logits")
                if key in outputs
            ]
            if aux_losses:
                modality_aux = torch.stack(aux_losses).mean()
                total = total + self.aux_weight * modality_aux
                metrics["modality_aux_ce"] = modality_aux

        if self.kind in {"intensity", "joint"}:
            intensity_loss = F.smooth_l1_loss(outputs["intensity_pred"], intensity)
            total = total + self.intensity_weight * intensity_loss
            metrics["intensity_smooth_l1"] = intensity_loss

        metrics["loss"] = total
        return metrics


def build_model(cfg: Config) -> nn.Module:
    return RIT(cfg)


def build_loss(cfg: Config) -> nn.Module:
    return RITLoss(cfg)
