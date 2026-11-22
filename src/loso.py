"""Leave-one-subject-out (LOSO) data splits for Condition B (also used to pretrain for Condition C)."""
from __future__ import annotations

import numpy as np
from sklearn.model_selection import train_test_split

from .data import apply_normalization, fit_normalization_stats, load_subject

ALL_SUBJECTS = list(range(1, 10))


def load_all_subjects(subjects: list[int] | None = None) -> dict:
    """Load cached subject data. Returns {subject_id: {'X', 'y', 'session'}}."""
    subjects = ALL_SUBJECTS if subjects is None else subjects
    return {s: load_subject(s) for s in subjects}


def build_loso_split(
    target: int,
    seed: int,
    subject_data: dict,
    val_fraction: float = 0.1,
) -> dict:
    """
    Build the Condition B split for one target subject and seed.

    Source pool = ALL trials (sessions T and E) of the other subjects.
    Validation  = val_fraction of the source pool, stratified by class, seed-dependent.
    Test        = target subject, session E only. The target's session T is never used.
    Normalization statistics are fit on the source-train part only (not on val or test).

    Returns a dict of RAW (un-normalized) arrays plus the fitted stats and provenance
    arrays (subject / session of every train and val trial) used by the leakage checks.
    """
    if target not in subject_data:
        raise ValueError(f"target subject {target} missing from subject_data")
    sources = [s for s in sorted(subject_data) if s != target]
    if not sources:
        raise ValueError("need at least one source subject")

    X_src = np.concatenate([subject_data[s]['X'] for s in sources], axis=0)
    y_src = np.concatenate([subject_data[s]['y'] for s in sources])
    subj_src = np.concatenate(
        [np.full(len(subject_data[s]['y']), s, dtype=np.int64) for s in sources]
    )
    sess_src = np.concatenate([subject_data[s]['session'] for s in sources])

    # Index-based split: the partition depends only on y_src and random_state=seed.
    idx = np.arange(len(y_src))
    train_idx, val_idx = train_test_split(
        idx, test_size=val_fraction, stratify=y_src, random_state=seed
    )

    tgt = subject_data[target]
    test_mask = tgt['session'] == 'E'          # session E of the target ONLY

    X_train, y_train = X_src[train_idx], y_src[train_idx]
    stats = fit_normalization_stats(X_train)   # train part only

    return {
        'target': target,
        'seed': seed,
        'sources': sources,
        'n_pool': len(y_src),
        'train_idx': train_idx,
        'val_idx': val_idx,
        'X_train': X_train,
        'y_train': y_train,
        'X_val': X_src[val_idx],
        'y_val': y_src[val_idx],
        'X_test': tgt['X'][test_mask],
        'y_test': tgt['y'][test_mask],
        'stats': stats,
        'train_subject': subj_src[train_idx],
        'val_subject': subj_src[val_idx],
        'train_session': sess_src[train_idx],
        'val_session': sess_src[val_idx],
        'test_subject': target,
        'test_session': 'E',
    }


def normalize_split(split: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Apply the train-fitted normalization to train, val and test. Never refits."""
    stats = split['stats']
    return (
        apply_normalization(split['X_train'], stats),
        apply_normalization(split['X_val'], stats),
        apply_normalization(split['X_test'], stats),
    )