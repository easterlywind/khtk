from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Tuple

import torch


def _discover_project_root() -> Path:
    env_root = os.getenv("EEG_PROJECT_ROOT")
    if env_root:
        return Path(env_root).expanduser().resolve()

    here = Path(__file__).resolve()
    for parent in (here.parent, *here.parents):
        if (parent / "data").is_dir():
            return parent
    return here.parents[1]


PROJECT_ROOT = _discover_project_root()
DATA_ROOT = PROJECT_ROOT / "data"

LABEL_NAMES = ["Happy", "Sad", "Neutral", "Disgust", "Fear", "Surprise", "Anger"]
LABEL2ID = {name: i for i, name in enumerate(LABEL_NAMES)}
ID2LABEL = {i: name for i, name in enumerate(LABEL_NAMES)}
NEUTRAL_ID = LABEL2ID["Neutral"]


@dataclass
class Config:
    # Experiment / architecture identity
    # Empty means: create a unique ``<split>_<timestamp>`` experiment folder.
    EXPERIMENT_NAME: str = ""
    RUN_TAG: str = "seed_vii_architecture_study"
    MODEL_NAME: str = "rit"  # rit | maet
    # Study metadata. Screening/ablation runs still use the canonical runner,
    # but are kept separate from official full-protocol leaderboard results.
    STUDY_TYPE: str = "benchmark"  # benchmark | screening | ablation
    SCREENING_SUBSET_NAME: str = ""
    ABLATION_GROUP: str = ""
    ABLATION_VARIANT: str = ""
    ABLATION_PARENT_ARCHITECTURE: str = ""
    # Local artifacts are grouped as output/<architecture>/<experiment>/.
    OUTPUT_ROOT: str = str(PROJECT_ROOT / "output")

    # Reproducibility / device
    SEED: int = 42
    DETERMINISTIC: bool = False
    DEVICE: str = "cuda" if torch.cuda.is_available() else "cpu"

    # Dataset paths
    EEG_FEATURE_DIR_CANDIDATES: List[str] = field(default_factory=lambda: [
        str(DATA_ROOT / "seed-vii" / "SEED-VII" / "eeg_features")
    ])
    EYE_FEATURE_DIR_CANDIDATES: List[str] = field(default_factory=lambda: [
        str(DATA_ROOT / "seed-vii" / "EYE_features" / "EYE_features")
    ])
    CONTINUOUS_LABEL_DIR_CANDIDATES: List[str] = field(default_factory=lambda: [
        str(DATA_ROOT / "seed-vii" / "SEED-VII" / "continuous_labels")
    ])
    LABEL_PATH_CANDIDATES: List[str] = field(default_factory=lambda: [
        str(DATA_ROOT / "seed-vii" / "SEED-VII" / "emotion_label_and_stimuli_order.xlsx")
    ])
    EEG_FEATURE_PREFIX_PRIORITY: List[str] = field(default_factory=lambda: ["de_LDS", "de"])
    STRICT_SEGMENT_ALIGNMENT: bool = True
    DATA_CACHE_ENABLED: bool = True
    DATA_CACHE_REBUILD: bool = False
    DATA_CACHE_DIR: str = str(DATA_ROOT / "seed-vii" / ".eeg_refactor_npy_cache")
    DATA_CACHE_LOAD_TO_RAM: bool = True

    # Protocol
    SPLIT_MODE: str = "within"  # within | cross
    WITHIN_SUBJECT_IDS: Optional[List[int]] = None
    WITHIN_TEST_FOLDS: Optional[List[int]] = None
    MAX_FOLDS: Optional[int] = None
    VAL_FRACTION: float = 0.20
    CROSS_TEST_SUBJECT_IDS: Optional[List[int]] = None
    CROSS_VAL_SUBJECTS: int = 2

    # Feature / preprocessing
    # Phase-1 -> model contract: EEG [B, 62, 5], Eye [B, 33].
    EEG_CHANNELS: int = 62
    EEG_BANDS: int = 5
    EYE_DIM: int = 33
    NUM_CLASSES: int = 7
    EPS: float = 1e-6
    ZSCORE_MODE: str = "subject_all"  # train | subject_train | subject_all
    CACHE_NORMALIZED_CLIPS: bool = True

    # Input modalities
    USE_EEG: bool = True
    USE_EYE: bool = True

    # MAET architecture
    MAET_EMBED_DIM: int = 32
    MAET_DEPTH: int = 3
    MAET_EEG_SEQ_LEN: int = 5
    MAET_EYE_SEQ_LEN: int = 5
    MAET_NUM_HEADS: int = 4
    MAET_MLP_RATIO: float = 4.0
    MAET_QKV_BIAS: bool = True
    MAET_DROP_RATE: float = 0.0
    MAET_ATTN_DROP_RATE: float = 0.0
    MAET_DROP_PATH_RATE: float = 0.0
    MAET_LAYER_SCALE_INIT_VALUES: Optional[float] = 0.1
    MAET_MIXFFN_START_LAYER_INDEX: int = 2
    MAET_USE_POS_EMBED: bool = True
    MAET_PROMPT: bool = False
    MAET_PROMPT_LEN: int = 2
    MAET_DOMAIN_GENERALIZATION: bool = False
    MAET_NUM_DOMAINS: int = 19
    MAET_DOMAIN_ALPHA: float = 0.0
    MAET_AUX_MODALITY_LOSS_WEIGHT: float = 0.0

    # RIT architecture (shares the MAET_* backbone settings above)
    # Best objective from the five-fold within-subject screening study.
    RIT_OBJECTIVE_KIND: str = "intensity"  # classification | intensity | modality_aux | joint
    RIT_INTENSITY_LOSS_WEIGHT: float = 0.10

    # Optimization
    EPOCHS: int = 40
    BATCH_SIZE: int = 64
    LR: float = 1e-3
    WEIGHT_DECAY: float = 1e-2
    BETAS: Tuple[float, float] = (0.9, 0.999)
    WARMUP_EPOCHS: int = 3
    SCHEDULER: str = "cosine"
    BEST_METRIC: str = "segment_macro_f1"

    # Loss
    USE_CLASS_WEIGHTS: bool = True
    USE_CLASS_BALANCED_SAMPLER: bool = False
    LABEL_SMOOTHING: float = 0.03
    INTENSITY_WEIGHTED_CE: bool = True
    SEGMENT_INTENSITY_MIN_WEIGHT: float = 0.35
    FOCAL_GAMMA: float = 0.0

    # Execution
    NUM_WORKERS: int = 0
    PIN_MEMORY: bool = True
    MIXED_PRECISION: bool = True
    MULTI_GPU: bool = True
    GRADIENT_ACCUMULATION_STEPS: int = 1
    MAX_GRAD_NORM: float = 1.0
    EARLY_STOPPING: bool = True
    EARLY_STOP_PATIENCE: int = 15
    DROP_LAST_TRAIN_WITH_DATAPARALLEL: bool = True
    DROP_LAST_TRAIN: bool = True  # avoids singleton train batches; architecture-agnostic

    # Local artifacts
    PRINT_EVERY_EPOCHS: int = 5
    SAVE_CHECKPOINTS: bool = True
    SAVE_PREDICTIONS: bool = True
    SAVE_CONFUSION_MATRIX: bool = True
    SAVE_PDF_REPORT: bool = True
    USE_TENSORBOARD: bool = True

    # MLflow
    MLFLOW_ENABLED: bool = True
    MLFLOW_TRACKING_URI: str = "http://112.137.129.161:8836/"
    MLFLOW_FAIL_FAST: bool = False
    MLFLOW_LOG_ARTIFACTS: bool = True
    MLFLOW_LOG_CHECKPOINT: bool = True
    MLFLOW_LOG_MODEL: bool = True
    MLFLOW_LOG_ARCHITECTURE: bool = True
