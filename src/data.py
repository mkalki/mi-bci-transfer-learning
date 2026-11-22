"""Data loading and preprocessing for BCI Competition IV-2a (4-class motor imagery)."""

from pathlib import Path

import numpy as np
from moabb.paradigms import MotorImagery

try:  # class name differs between moabb versions
    from moabb.datasets import BNCI2014_001 as _Dataset
except ImportError:
    from moabb.datasets import BNCI2014001 as _Dataset

from .config import DATA_DIR

# 22 EEG channels of BNCI2014_001 (the 3 EOG channels are excluded).
CHANNELS = [
    "Fz", "FC3", "FC1", "FCz", "FC2", "FC4", "C5", "C3", "C1", "Cz", "C2",
    "C4", "C6", "CP3", "CP1", "CPz", "CP2", "CP4", "P1", "Pz", "P2", "POz",
]
# Fixed label mapping so classes are always the same integers.
CLASS_TO_INT = {"left_hand": 0, "right_hand": 1, "feet": 2, "tongue": 3}
# MOABB session names -> T (train) and E (evaluation).
SESSION_MAP = {"0train": "T", "1test": "E"}

FMIN, FMAX = 4.0, 38.0      # band-pass (Hz)
TMIN, TMAX = 0.5, 2.5       # seconds relative to cue
SFREQ = 250


def load_subject(subject_id: int, force_reload: bool = False) -> dict:
    """Load one subject. Returns dict with X (n,22,t) in microvolts, y (n,) ints 0-3,
    session (n,) array of 'T'/'E'."""
    cache_dir = Path(DATA_DIR) / "processed"
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / f"subject_{subject_id}.npz"

    if cache_path.exists() and not force_reload:
        d = np.load(cache_path, allow_pickle=False)
        return {"X": d["X"], "y": d["y"], "session": d["session"]}

    paradigm = MotorImagery(
        n_classes=4, channels=CHANNELS, fmin=FMIN, fmax=FMAX, tmin=TMIN, tmax=TMAX
    )
    X, labels, meta = paradigm.get_data(dataset=_Dataset(), subjects=[subject_id])

    if X.shape[1] != len(CHANNELS):
        raise ValueError(f"Expected {len(CHANNELS)} channels, got {X.shape[1]}")

    unknown_cls = set(labels) - set(CLASS_TO_INT)
    unknown_ses = set(meta["session"]) - set(SESSION_MAP)
    if unknown_cls or unknown_ses:
        raise ValueError(f"Unexpected labels {unknown_cls} or sessions {unknown_ses}")

    y = np.array([CLASS_TO_INT[l] for l in labels], dtype=np.int64)
    session = np.array([SESSION_MAP[s] for s in meta["session"]])
    X = X.astype(np.float32)  # MOABB already returns microvolts (verified from data range)

    np.savez(cache_path, X=X, y=y, session=session)
    return {"X": X, "y": y, "session": session}


def fit_normalization_stats(X_train: np.ndarray) -> dict:
    """Per-channel mean/std computed from TRAINING data only."""
    mean = X_train.mean(axis=(0, 2))
    std = X_train.std(axis=(0, 2))
    std[std < 1e-8] = 1.0
    return {"mean": mean, "std": std}


def apply_normalization(X: np.ndarray, stats: dict) -> np.ndarray:
    """Apply z-scoring with previously fitted statistics (never refit on test data)."""
    return (X - stats["mean"][None, :, None]) / stats["std"][None, :, None]


def get_class_counts(y: np.ndarray) -> dict:
    unique, counts = np.unique(y, return_counts=True)
    return {int(u): int(c) for u, c in zip(unique, counts)}