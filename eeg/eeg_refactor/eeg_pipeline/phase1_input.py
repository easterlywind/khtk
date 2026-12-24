"""PHASE 1: load SEED-VII, preprocess, split, and build model-ready DataLoaders."""
from __future__ import annotations

import json
import hashlib
import os
import random
import warnings
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from scipy.io import loadmat
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from .common import safe_std
from .config import Config, LABEL2ID, LABEL_NAMES


def sort_key(filename: str) -> Any:
    stem = Path(filename).stem
    try:
        return int(stem)
    except Exception:
        return stem


def list_subject_files(feature_dir: str) -> List[str]:
    return sorted([f for f in os.listdir(feature_dir) if f.endswith(".mat")], key=sort_key)


def get_mat_key(mat_dict: Dict[str, Any], candidates: Sequence[str]) -> str:
    for key in candidates:
        if key in mat_dict:
            return key
    visible = [k for k in mat_dict.keys() if not str(k).startswith("__")]
    raise KeyError(f"Cannot find any key in {candidates}. Available sample: {visible[:30]}")


def video_id_to_session_id(video_id: int) -> int:
    return (int(video_id) - 1) // 20 + 1


def video_id_to_trial_in_session(video_id: int) -> int:
    return (int(video_id) - 1) % 20 + 1


def video_id_to_paper_fold_id(video_id: int) -> int:
    return (video_id_to_trial_in_session(video_id) - 1) // 5 + 1


def create_video_labels(label_path: str) -> List[int]:
    """Map each video id (1..80) to its class id; index 0 is unused.

    The sheet stores one pair of rows per session: video ids, then emotions.
    """
    df = pd.read_excel(label_path, sheet_name="Sheet1", header=None).iloc[:, 1:]
    video_labels = [-1] * 81
    for row in range(0, len(df) - 1, 2):
        for video_id, label_name in zip(df.iloc[row], df.iloc[row + 1]):
            if pd.isna(video_id) or pd.isna(label_name):
                continue
            video_labels[int(video_id)] = LABEL2ID[str(label_name).strip()]
    missing = [video_id for video_id in range(1, 81) if video_labels[video_id] < 0]
    if missing:
        raise ValueError(f"No emotion label found for videos {missing} in {label_path}")
    return video_labels


@dataclass(frozen=True)
class ClipKey:
    subject_id: int
    video_id: int


@dataclass
class ClipRecord:
    subject_id: int
    domain_label: int
    video_id: int
    label: int
    session_id: int
    trial_in_session: int
    fold_id: int
    eeg: np.ndarray
    eye: np.ndarray
    intensity: np.ndarray


class SEEDVIIStore:
    CACHE_SCHEMA_VERSION = 2  # 2: fixed video labels for sessions 2-4

    def __init__(
        self,
        eeg_feature_dir: str,
        eye_feature_dir: str,
        continuous_label_dir: str,
        label_path: str,
        eeg_prefix_priority: Optional[Sequence[str]] = None,
        strict_segment_alignment: bool = True,
        cache_enabled: bool = True,
        cache_rebuild: bool = False,
        cache_dir: Optional[str] = None,
        cache_namespace: str = "default",
        cache_load_to_ram: bool = True,
    ):
        self.eeg_feature_dir = eeg_feature_dir
        self.eye_feature_dir = eye_feature_dir
        self.continuous_label_dir = continuous_label_dir
        self.label_path = label_path
        self.eeg_prefix_priority = list(eeg_prefix_priority or ["de_LDS", "de"])
        self.strict_segment_alignment = bool(strict_segment_alignment)
        self.cache_enabled = bool(cache_enabled)
        self.cache_rebuild = bool(cache_rebuild)
        cache_root = Path(cache_dir).expanduser().resolve() if cache_dir else None
        namespace = str(cache_namespace).strip().lower()
        if not namespace or any(char not in "abcdefghijklmnopqrstuvwxyz0123456789_-" for char in namespace):
            raise ValueError(f"Invalid cache namespace: {cache_namespace!r}")
        self.cache_namespace = namespace
        self.cache_dir = cache_root / namespace if cache_root else None
        self.cache_load_to_ram = bool(cache_load_to_ram)
        self.video_labels = create_video_labels(label_path)
        self.clips: Dict[ClipKey, ClipRecord] = {}
        self.subject_ids: List[int] = []
        self.num_domains = 0
        self.load_all()

    def _source_fingerprint(self, pairs: Sequence[Tuple[str, str, str, str]]) -> str:
        sources = []
        for eeg_file, eye_file, cont_file, _ in pairs:
            for root, filename in (
                (self.eeg_feature_dir, eeg_file),
                (self.eye_feature_dir, eye_file),
                (self.continuous_label_dir, cont_file),
            ):
                path = Path(root) / filename
                stat = path.stat()
                sources.append((str(path.resolve()), int(stat.st_size), int(stat.st_mtime_ns)))
        label_path = Path(self.label_path)
        stat = label_path.stat()
        sources.append((str(label_path.resolve()), int(stat.st_size), int(stat.st_mtime_ns)))
        payload = {
            "schema": self.CACHE_SCHEMA_VERSION,
            "sources": sources,
            "eeg_prefix_priority": self.eeg_prefix_priority,
            "strict_segment_alignment": self.strict_segment_alignment,
            "cache_namespace": self.cache_namespace,
        }
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()

    def _cache_paths(self) -> Dict[str, Path]:
        if self.cache_dir is None:
            return {}
        return {
            "manifest": self.cache_dir / "manifest.json",
            "eeg": self.cache_dir / "eeg.npy",
            "eye": self.cache_dir / "eye.npy",
            "intensity": self.cache_dir / "intensity.npy",
            "offsets": self.cache_dir / "clip_offsets.npy",
            "metadata": self.cache_dir / "clip_metadata.npy",
        }

    def _load_npy_cache(self, fingerprint: str) -> bool:
        paths = self._cache_paths()
        if not paths or not all(path.exists() for path in paths.values()):
            return False
        try:
            manifest = json.loads(paths["manifest"].read_text(encoding="utf-8"))
            if (
                manifest.get("schema_version") != self.CACHE_SCHEMA_VERSION
                or manifest.get("source_fingerprint") != fingerprint
            ):
                return False
            mmap_mode = None if self.cache_load_to_ram else "r"
            eeg = np.load(paths["eeg"], mmap_mode=mmap_mode, allow_pickle=False)
            eye = np.load(paths["eye"], mmap_mode=mmap_mode, allow_pickle=False)
            intensity = np.load(paths["intensity"], mmap_mode=mmap_mode, allow_pickle=False)
            offsets = np.load(paths["offsets"], allow_pickle=False)
            metadata = np.load(paths["metadata"], allow_pickle=False)
            if metadata.ndim != 2 or metadata.shape[1] != 7 or len(offsets) != len(metadata) + 1:
                raise ValueError("invalid clip metadata/offset shapes")
            if not (len(eeg) == len(eye) == len(intensity) == int(offsets[-1])):
                raise ValueError("cached feature lengths do not match")

            self.clips.clear()
            self.subject_ids = []
            for index, row in enumerate(metadata):
                subject_id, domain_label, video_id, label, session_id, trial_id, fold_id = map(int, row)
                start, stop = map(int, offsets[index : index + 2])
                self.clips[ClipKey(subject_id, video_id)] = ClipRecord(
                    subject_id=subject_id,
                    domain_label=domain_label,
                    video_id=video_id,
                    label=label,
                    session_id=session_id,
                    trial_in_session=trial_id,
                    fold_id=fold_id,
                    eeg=eeg[start:stop],
                    eye=eye[start:stop],
                    intensity=intensity[start:stop],
                )
                if not self.subject_ids or self.subject_ids[-1] != subject_id:
                    self.subject_ids.append(subject_id)
            self.num_domains = len(self.subject_ids)
            storage = "RAM" if self.cache_load_to_ram else "memory-map"
            print(f"Loaded SEED-VII NPY cache ({self.cache_namespace}, {storage}): {self.cache_dir}")
            self._print_summary()
            return True
        except Exception as exc:
            warnings.warn(f"Ignoring invalid SEED-VII NPY cache at {self.cache_dir}: {exc}")
            return False

    @staticmethod
    def _atomic_save_npy(path: Path, array: np.ndarray) -> None:
        temporary = path.with_name(f".{path.name}.tmp.{os.getpid()}")
        with open(temporary, "wb") as handle:
            np.save(handle, array, allow_pickle=False)
        os.replace(temporary, path)

    def _save_npy_cache(self, fingerprint: str) -> None:
        paths = self._cache_paths()
        if not paths:
            return
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        keys = self.clip_keys()
        records = [self.clips[key] for key in keys]
        lengths = np.asarray([len(record.eeg) for record in records], dtype=np.int64)
        offsets = np.concatenate((np.zeros(1, dtype=np.int64), np.cumsum(lengths)))
        metadata = np.asarray(
            [
                (
                    record.subject_id,
                    record.domain_label,
                    record.video_id,
                    record.label,
                    record.session_id,
                    record.trial_in_session,
                    record.fold_id,
                )
                for record in records
            ],
            dtype=np.int64,
        )
        self._atomic_save_npy(paths["eeg"], np.concatenate([r.eeg for r in records], axis=0))
        self._atomic_save_npy(paths["eye"], np.concatenate([r.eye for r in records], axis=0))
        self._atomic_save_npy(paths["intensity"], np.concatenate([r.intensity for r in records], axis=0))
        self._atomic_save_npy(paths["offsets"], offsets)
        self._atomic_save_npy(paths["metadata"], metadata)
        manifest = {
            "schema_version": self.CACHE_SCHEMA_VERSION,
            "source_fingerprint": fingerprint,
            "clips": len(records),
            "segments": int(offsets[-1]),
            "cache_namespace": self.cache_namespace,
        }
        temporary_manifest = paths["manifest"].with_name(f".manifest.json.tmp.{os.getpid()}")
        temporary_manifest.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        os.replace(temporary_manifest, paths["manifest"])
        print(f"Saved SEED-VII NPY cache: {self.cache_dir}")

    def _print_summary(self) -> None:
        segment_label_counter = Counter()
        video_label_counter = Counter()
        fold_counter = Counter()
        total_segments = 0
        for record in self.clips.values():
            segments = int(record.eeg.shape[0])
            total_segments += segments
            segment_label_counter[LABEL_NAMES[record.label]] += segments
            video_label_counter[LABEL_NAMES[record.label]] += 1
            fold_counter[record.fold_id] += segments
        print("Loaded clips:", len(self.clips), "segments:", total_segments, "subjects:", self.subject_ids)
        print("Video label counts:", dict(video_label_counter))
        print("Segment label counts:", dict(segment_label_counter))
        print("Fold segment counts:", dict(sorted(fold_counter.items())))

    def _matched_subject_files(self) -> List[Tuple[str, str, str, str]]:
        eeg_files = list_subject_files(self.eeg_feature_dir)
        eye_files = list_subject_files(self.eye_feature_dir)
        cont_files = list_subject_files(self.continuous_label_dir)
        eeg_stems = {Path(f).stem: f for f in eeg_files}
        eye_stems = {Path(f).stem: f for f in eye_files}
        cont_stems = {Path(f).stem: f for f in cont_files}
        common = sorted(
            set(eeg_stems) & set(eye_stems) & set(cont_stems),
            key=lambda x: int(x) if str(x).isdigit() else x,
        )
        if not common:
            raise RuntimeError("No matched subject .mat files among EEG, Eye, and continuous-label folders.")
        return [(eeg_stems[s], eye_stems[s], cont_stems[s], s) for s in common]

    def _eeg_key(self, eeg_data: Dict[str, Any], video_id: int) -> str:
        return get_mat_key(eeg_data, [f"{prefix}_{video_id}" for prefix in self.eeg_prefix_priority])

    @staticmethod
    def _eye_key(eye_data: Dict[str, Any], video_id: int) -> str:
        return get_mat_key(eye_data, [str(video_id)])

    @staticmethod
    def _continuous_key(cont_data: Dict[str, Any], video_id: int) -> str:
        return get_mat_key(cont_data, [str(video_id)])

    @staticmethod
    def format_eeg_clip(eeg_clip: Any, subject_id=None, video_id=None, key=None) -> np.ndarray:
        """Return EEG as [T, 62, 5], preserving electrode/band semantics.

        SEED-VII EEG features may be stored in several axis orders. Phase 1
        canonicalizes every supported representation to:
            time/segment x electrode x frequency-band = [T, 62, 5]

        A flattened [T, 310] source is only reshaped here to recover the
        original 62 x 5 structure. Phase 1 never exposes flattened EEG to
        the model.
        """
        arr = np.squeeze(np.asarray(eeg_clip, dtype=np.float32))

        if arr.ndim == 3:
            # Common layouts first.
            if arr.shape[1:] == (62, 5):          # [T, 62, 5]
                return arr.astype(np.float32)
            if arr.shape[1:] == (5, 62):          # [T, 5, 62]
                return arr.transpose(0, 2, 1).astype(np.float32)
            if arr.shape[:2] == (62, 5):          # [62, 5, T]
                return arr.transpose(2, 0, 1).astype(np.float32)
            if arr.shape[:2] == (5, 62):          # [5, 62, T]
                return arr.transpose(2, 1, 0).astype(np.float32)

            # Generic 3-D layout: find electrode axis (62), band axis (5),
            # and treat the remaining axis as time.
            channel_axes = [i for i, size in enumerate(arr.shape) if size == 62]
            band_axes = [i for i, size in enumerate(arr.shape) if size == 5]
            for channel_axis in channel_axes:
                for band_axis in band_axes:
                    if channel_axis == band_axis:
                        continue
                    time_axis = next(i for i in range(3) if i not in (channel_axis, band_axis))
                    return arr.transpose(time_axis, channel_axis, band_axis).astype(np.float32)

        # Some exported feature files are already flattened. Recover the
        # canonical [T, 62, 5] representation before it reaches the model.
        if arr.ndim == 2:
            if arr.shape == (62, 5):              # single segment [62, 5]
                return arr.reshape(1, 62, 5).astype(np.float32)
            if arr.shape == (5, 62):              # single segment [5, 62]
                return arr.T.reshape(1, 62, 5).astype(np.float32)
            if arr.shape[1] == 310:                # [T, 310]
                return arr.reshape(arr.shape[0], 62, 5).astype(np.float32)
            if arr.shape[0] == 310:                # [310, T]
                arr = arr.T
                return arr.reshape(arr.shape[0], 62, 5).astype(np.float32)

        if arr.ndim == 1 and arr.size == 310:
            return arr.reshape(1, 62, 5).astype(np.float32)

        raise ValueError(
            f"Unrecognized EEG shape {arr.shape}, subject={subject_id}, "
            f"video={video_id}, key={key}"
        )

    @staticmethod
    def format_eye_clip(eye_clip: Any, subject_id=None, video_id=None, key=None) -> np.ndarray:
        arr = np.squeeze(np.asarray(eye_clip, dtype=np.float32))
        if arr.ndim == 2:
            if arr.shape[1] == 33:
                return arr.astype(np.float32)
            if arr.shape[0] == 33:
                return arr.T.astype(np.float32)
        if arr.ndim == 1 and arr.size == 33:
            return arr.reshape(1, 33).astype(np.float32)
        raise ValueError(f"Unrecognized Eye shape {arr.shape}, subject={subject_id}, video={video_id}, key={key}")

    @staticmethod
    def format_intensity_clip(cont_clip: Any, subject_id=None, video_id=None, key=None) -> np.ndarray:
        arr = np.squeeze(np.asarray(cont_clip, dtype=np.float32))
        if arr.ndim == 0:
            arr = arr.reshape(1)
        if arr.ndim != 1:
            raise ValueError(f"Continuous label must be 1D, got {arr.shape}, subject={subject_id}, video={video_id}, key={key}")
        arr = np.nan_to_num(arr, nan=0.0, posinf=100.0, neginf=0.0).astype(np.float32)
        if arr.size == 0:
            raise ValueError(f"Empty continuous labels for subject={subject_id}, video={video_id}, key={key}")
        if float(np.max(arr)) > 1.0:
            arr = arr / 100.0
        return np.clip(arr, 0.0, 1.0).astype(np.float32)

    def load_all(self) -> None:
        pairs = self._matched_subject_files()
        fingerprint = self._source_fingerprint(pairs)
        if self.cache_enabled and not self.cache_rebuild and self._load_npy_cache(fingerprint):
            return
        self.num_domains = len(pairs)
        total_segments = 0
        segment_label_counter = Counter()
        video_label_counter = Counter()
        fold_counter = Counter()

        for domain_label, (eeg_file, eye_file, cont_file, subject_raw) in enumerate(pairs):
            subject_id = int(subject_raw)
            self.subject_ids.append(subject_id)
            eeg_data = loadmat(os.path.join(self.eeg_feature_dir, eeg_file))
            eye_data = loadmat(os.path.join(self.eye_feature_dir, eye_file))
            cont_data = loadmat(os.path.join(self.continuous_label_dir, cont_file))

            for video_id in range(1, 81):
                eeg_key = self._eeg_key(eeg_data, video_id)
                eye_key = self._eye_key(eye_data, video_id)
                cont_key = self._continuous_key(cont_data, video_id)
                eeg = self.format_eeg_clip(eeg_data[eeg_key], subject_id, video_id, eeg_key)
                eye = self.format_eye_clip(eye_data[eye_key], subject_id, video_id, eye_key)
                intensity = self.format_intensity_clip(cont_data[cont_key], subject_id, video_id, cont_key)

                if not (eeg.shape[0] == eye.shape[0] == intensity.shape[0]):
                    msg = (
                        f"Length mismatch subject={subject_id}, video={video_id}: "
                        f"EEG={eeg.shape[0]}, Eye={eye.shape[0]}, intensity={intensity.shape[0]}"
                    )
                    if self.strict_segment_alignment:
                        raise ValueError(msg)
                    warnings.warn(msg + "; truncating to min length.")
                    T = min(eeg.shape[0], eye.shape[0], intensity.shape[0])
                    eeg, eye, intensity = eeg[:T], eye[:T], intensity[:T]

                label = int(self.video_labels[video_id])
                fold_id = video_id_to_paper_fold_id(video_id)
                rec = ClipRecord(
                    subject_id=subject_id,
                    domain_label=int(domain_label),
                    video_id=int(video_id),
                    label=label,
                    session_id=video_id_to_session_id(video_id),
                    trial_in_session=video_id_to_trial_in_session(video_id),
                    fold_id=fold_id,
                    eeg=np.nan_to_num(eeg, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32),
                    eye=np.nan_to_num(eye, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32),
                    intensity=np.nan_to_num(intensity, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32),
                )
                self.clips[ClipKey(subject_id, video_id)] = rec
                total_segments += int(eeg.shape[0])
                segment_label_counter[LABEL_NAMES[label]] += int(eeg.shape[0])
                video_label_counter[LABEL_NAMES[label]] += 1
                fold_counter[fold_id] += int(eeg.shape[0])

        self._print_summary()
        if self.cache_enabled:
            try:
                self._save_npy_cache(fingerprint)
            except Exception as exc:
                warnings.warn(f"Could not save SEED-VII NPY cache at {self.cache_dir}: {exc}")

    def clip_keys(self, subject_ids: Optional[Iterable[int]] = None, fold_ids: Optional[Iterable[int]] = None) -> List[ClipKey]:
        subject_set = set(subject_ids) if subject_ids is not None else None
        fold_set = set(fold_ids) if fold_ids is not None else None
        keys = []
        for k, rec in self.clips.items():
            if subject_set is not None and rec.subject_id not in subject_set:
                continue
            if fold_set is not None and rec.fold_id not in fold_set:
                continue
            keys.append(k)
        return sorted(keys, key=lambda x: (x.subject_id, x.video_id))


class FeatureNormalizer:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        # EEG statistics preserve [electrode, frequency_band] semantics.
        self.eeg_mean = np.zeros((cfg.EEG_CHANNELS, cfg.EEG_BANDS), dtype=np.float32)
        self.eeg_std = np.ones((cfg.EEG_CHANNELS, cfg.EEG_BANDS), dtype=np.float32)
        self.eye_mean = np.zeros(cfg.EYE_DIM, dtype=np.float32)
        self.eye_std = np.ones(cfg.EYE_DIM, dtype=np.float32)
        self.subject_stats: Dict[int, Dict[str, np.ndarray]] = {}

    def fit_train(self, store: SEEDVIIStore, clip_keys: Sequence[ClipKey]) -> None:
        eeg = np.concatenate([store.clips[k].eeg for k in clip_keys], axis=0)
        eye = np.concatenate([store.clips[k].eye for k in clip_keys], axis=0)
        self.eeg_mean = eeg.mean(axis=0).astype(np.float32)
        self.eeg_std = safe_std(eeg.std(axis=0), self.cfg.EPS)
        self.eye_mean = eye.mean(axis=0).astype(np.float32)
        self.eye_std = safe_std(eye.std(axis=0), self.cfg.EPS)

    def fit_subject_train(self, store: SEEDVIIStore, clip_keys: Sequence[ClipKey]) -> None:
        by_subject = defaultdict(list)
        for k in clip_keys:
            by_subject[k.subject_id].append(k)
        for sid, keys in by_subject.items():
            eeg = np.concatenate([store.clips[k].eeg for k in keys], axis=0)
            eye = np.concatenate([store.clips[k].eye for k in keys], axis=0)
            self.subject_stats[int(sid)] = {
                "eeg_mean": eeg.mean(axis=0).astype(np.float32),
                "eeg_std": safe_std(eeg.std(axis=0), self.cfg.EPS),
                "eye_mean": eye.mean(axis=0).astype(np.float32),
                "eye_std": safe_std(eye.std(axis=0), self.cfg.EPS),
            }
        self.fit_train(store, clip_keys)

    def fit_subject_all(self, store: SEEDVIIStore) -> None:
        for sid in store.subject_ids:
            keys = store.clip_keys(subject_ids=[sid])
            eeg = np.concatenate([store.clips[k].eeg for k in keys], axis=0)
            eye = np.concatenate([store.clips[k].eye for k in keys], axis=0)
            self.subject_stats[int(sid)] = {
                "eeg_mean": eeg.mean(axis=0).astype(np.float32),
                "eeg_std": safe_std(eeg.std(axis=0), self.cfg.EPS),
                "eye_mean": eye.mean(axis=0).astype(np.float32),
                "eye_std": safe_std(eye.std(axis=0), self.cfg.EPS),
            }

    def fit(self, store: SEEDVIIStore, train_keys: Sequence[ClipKey]) -> None:
        if self.cfg.ZSCORE_MODE == "train":
            self.fit_train(store, train_keys)
        elif self.cfg.ZSCORE_MODE == "subject_train":
            self.fit_subject_train(store, train_keys)
        elif self.cfg.ZSCORE_MODE == "subject_all":
            self.fit_subject_all(store)
            self.fit_train(store, train_keys)
        else:
            raise ValueError(f"Unknown ZSCORE_MODE={self.cfg.ZSCORE_MODE}")

    def transform(self, rec: ClipRecord) -> Tuple[np.ndarray, np.ndarray]:
        if self.cfg.ZSCORE_MODE in {"subject_train", "subject_all"} and rec.subject_id in self.subject_stats:
            st = self.subject_stats[rec.subject_id]
            eeg = (rec.eeg - st["eeg_mean"]) / st["eeg_std"]
            eye = (rec.eye - st["eye_mean"]) / st["eye_std"]
        else:
            eeg = (rec.eeg - self.eeg_mean) / self.eeg_std
            eye = (rec.eye - self.eye_mean) / self.eye_std
        return eeg.astype(np.float32), eye.astype(np.float32)


def describe_clip_keys(store: SEEDVIIStore, clip_keys: Sequence[ClipKey], name: str) -> Dict[str, Any]:
    labels = [store.clips[k].label for k in clip_keys]
    subjects = [store.clips[k].subject_id for k in clip_keys]
    n_segments = sum(int(store.clips[k].eeg.shape[0]) for k in clip_keys)
    return {
        "name": name,
        "n_clips": int(len(clip_keys)),
        "n_segments": int(n_segments),
        "labels": {LABEL_NAMES[k]: int(v) for k, v in sorted(Counter(labels).items())},
        "subjects": {str(k): int(v) for k, v in sorted(Counter(subjects).items())},
    }


def stratified_val_split(store: SEEDVIIStore, trainval_keys: Sequence[ClipKey], val_fraction: float, seed: int):
    rng = random.Random(seed)
    by_label = defaultdict(list)
    for k in trainval_keys:
        by_label[store.clips[k].label].append(k)
    train_keys, val_keys = [], []
    for _, keys in by_label.items():
        keys = list(keys)
        rng.shuffle(keys)
        if len(keys) <= 1:
            n_val = 0
        else:
            n_val = max(1, int(round(len(keys) * val_fraction)))
            n_val = min(n_val, len(keys) - 1)
        val_keys.extend(keys[:n_val])
        train_keys.extend(keys[n_val:])
    sort_fn = lambda k: (k.subject_id, k.video_id)
    return sorted(train_keys, key=sort_fn), sorted(val_keys, key=sort_fn)


def make_within_split(store: SEEDVIIStore, subject_id: int, test_fold: int, cfg: Config):
    subject_keys = store.clip_keys(subject_ids=[subject_id])
    test_keys = [k for k in subject_keys if store.clips[k].fold_id == test_fold]
    trainval_keys = [k for k in subject_keys if store.clips[k].fold_id != test_fold]
    train_keys, val_keys = stratified_val_split(
        store, trainval_keys, cfg.VAL_FRACTION, cfg.SEED + subject_id * 17 + test_fold
    )
    return train_keys, val_keys, sorted(test_keys, key=lambda k: (k.subject_id, k.video_id))


def make_cross_split(store: SEEDVIIStore, test_subject: int, cfg: Config):
    all_subjects = [sid for sid in store.subject_ids if sid != test_subject]
    rng = random.Random(cfg.SEED + test_subject * 13)
    rng.shuffle(all_subjects)
    val_subjects = sorted(all_subjects[: cfg.CROSS_VAL_SUBJECTS])
    train_subjects = sorted(all_subjects[cfg.CROSS_VAL_SUBJECTS :])
    return (
        store.clip_keys(subject_ids=train_subjects),
        store.clip_keys(subject_ids=val_subjects),
        store.clip_keys(subject_ids=[test_subject]),
    )


class SegmentSEEDVIIDataset(Dataset):
    def __init__(self, store: SEEDVIIStore, clip_keys: Sequence[ClipKey], normalizer: FeatureNormalizer, cfg: Config, split_name: str):
        self.store = store
        self.clip_keys = list(clip_keys)
        self.normalizer = normalizer
        self.cfg = cfg
        self.split_name = split_name
        self.items: List[Tuple[ClipKey, int]] = []
        self.normalized_clips: Dict[ClipKey, Tuple[torch.Tensor, torch.Tensor]] = {}
        for key in self.clip_keys:
            if cfg.CACHE_NORMALIZED_CLIPS:
                eeg, eye = normalizer.transform(store.clips[key])
                self.normalized_clips[key] = (
                    torch.from_numpy(np.ascontiguousarray(eeg)),
                    torch.from_numpy(np.ascontiguousarray(eye)),
                )
            for seg_idx in range(int(store.clips[key].eeg.shape[0])):
                self.items.append((key, seg_idx))

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        key, seg_idx = self.items[idx]
        rec = self.store.clips[key]
        if key in self.normalized_clips:
            eeg_tensor, eye_tensor = self.normalized_clips[key]
            eeg = eeg_tensor[seg_idx]
            eye = eye_tensor[seg_idx]
        else:
            eeg_array, eye_array = self.normalizer.transform(rec)
            eeg = torch.from_numpy(eeg_array[seg_idx])
            eye = torch.from_numpy(eye_array[seg_idx])
        # DataLoader batches these into EEG [B, 62, 5] and Eye [B, 33].
        # Any flattening/reordering after this point belongs to the model.
        return {
            "eeg": eeg,
            "eye": eye,
            "label": torch.tensor(rec.label, dtype=torch.long),
            "intensity": torch.tensor(float(rec.intensity[seg_idx]), dtype=torch.float32),
            "subject_id": torch.tensor(rec.subject_id, dtype=torch.long),
            "domain_label": torch.tensor(rec.domain_label, dtype=torch.long),
            "video_id": torch.tensor(rec.video_id, dtype=torch.long),
            "fold_id": torch.tensor(rec.fold_id, dtype=torch.long),
            "segment_id": torch.tensor(seg_idx, dtype=torch.long),
        }


def make_class_balanced_sampler_segment(dataset: SegmentSEEDVIIDataset, cfg: Config):
    if not cfg.USE_CLASS_BALANCED_SAMPLER:
        return None
    labels = [dataset.store.clips[key].label for key, _ in dataset.items]
    counts = Counter(labels)
    weights = [1.0 / max(counts[y], 1) for y in labels]
    return WeightedRandomSampler(torch.DoubleTensor(weights), num_samples=len(weights), replacement=True)


def make_loader(dataset: Dataset, batch_size: int, cfg: Config, shuffle: bool, sampler=None, drop_last: bool = False):
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=(shuffle and sampler is None),
        sampler=sampler,
        num_workers=cfg.NUM_WORKERS,
        pin_memory=cfg.PIN_MEMORY,
        drop_last=drop_last,
    )


@dataclass
class FoldSpec:
    fold_name: str
    train_keys: List[ClipKey]
    val_keys: List[ClipKey]
    test_keys: List[ClipKey]
    metadata: Dict[str, Any]


@dataclass
class PreparedFold:
    spec: FoldSpec
    normalizer: FeatureNormalizer
    train_ds: SegmentSEEDVIIDataset
    val_ds: SegmentSEEDVIIDataset
    test_ds: SegmentSEEDVIIDataset
    train_loader: DataLoader
    val_loader: DataLoader
    test_loader: DataLoader
    split_info: Dict[str, Any]


def iter_fold_specs(store: SEEDVIIStore, cfg: Config) -> Iterator[FoldSpec]:
    if cfg.SPLIT_MODE == "within":
        subjects = cfg.WITHIN_SUBJECT_IDS or store.subject_ids
        folds = cfg.WITHIN_TEST_FOLDS or [1, 2, 3, 4]
        counter = 0
        for sid in subjects:
            for test_fold in folds:
                counter += 1
                train_keys, val_keys, test_keys = make_within_split(store, int(sid), int(test_fold), cfg)
                yield FoldSpec(
                    fold_name=f"within_s{int(sid):02d}_fold{int(test_fold)}",
                    train_keys=train_keys,
                    val_keys=val_keys,
                    test_keys=test_keys,
                    metadata={"mode": "within", "subject_id": int(sid), "test_fold": int(test_fold)},
                )
                if cfg.MAX_FOLDS is not None and counter >= cfg.MAX_FOLDS:
                    return
    elif cfg.SPLIT_MODE == "cross":
        test_subjects = cfg.CROSS_TEST_SUBJECT_IDS or store.subject_ids
        for i, sid in enumerate(test_subjects, start=1):
            train_keys, val_keys, test_keys = make_cross_split(store, int(sid), cfg)
            yield FoldSpec(
                fold_name=f"cross_test_s{int(sid):02d}",
                train_keys=train_keys,
                val_keys=val_keys,
                test_keys=test_keys,
                metadata={"mode": "cross", "test_subject_id": int(sid)},
            )
            if cfg.MAX_FOLDS is not None and i >= cfg.MAX_FOLDS:
                return
    else:
        raise ValueError(f"Unknown SPLIT_MODE={cfg.SPLIT_MODE}")


def prepare_fold(store: SEEDVIIStore, spec: FoldSpec, cfg: Config) -> PreparedFold:
    normalizer = FeatureNormalizer(cfg)
    normalizer.fit(store, spec.train_keys)

    train_ds = SegmentSEEDVIIDataset(store, spec.train_keys, normalizer, cfg, "train")
    val_ds = SegmentSEEDVIIDataset(store, spec.val_keys, normalizer, cfg, "val")
    test_ds = SegmentSEEDVIIDataset(store, spec.test_keys, normalizer, cfg, "test")
    sampler = make_class_balanced_sampler_segment(train_ds, cfg)
    use_drop_last = cfg.DROP_LAST_TRAIN or (
        cfg.DROP_LAST_TRAIN_WITH_DATAPARALLEL and cfg.MULTI_GPU and torch.cuda.device_count() > 1
    )

    split_info = {
        "train": describe_clip_keys(store, spec.train_keys, "train"),
        "val": describe_clip_keys(store, spec.val_keys, "val"),
        "test": describe_clip_keys(store, spec.test_keys, "test"),
    }

    return PreparedFold(
        spec=spec,
        normalizer=normalizer,
        train_ds=train_ds,
        val_ds=val_ds,
        test_ds=test_ds,
        train_loader=make_loader(train_ds, cfg.BATCH_SIZE, cfg, True, sampler, use_drop_last),
        val_loader=make_loader(val_ds, cfg.BATCH_SIZE, cfg, False),
        test_loader=make_loader(test_ds, cfg.BATCH_SIZE, cfg, False),
        split_info=split_info,
    )
