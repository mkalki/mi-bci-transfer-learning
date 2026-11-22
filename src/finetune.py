"""
Helpers for Condition C (pretrain + fine-tune) and Condition D (from scratch) on k target trials.

Protocol shared by C, C_frozen and D:
  * fine-tuning set = k class-balanced trials (k/4 per class) from subject t, session T ONLY
  * test set        = subject t, session E (evaluated once, after a fixed number of epochs)
  * training        = fixed number of epochs, no validation split, no early stopping
  * normalization   = per-channel z-scoring, chosen as follows:
        D                     : mean/std fit on the k fine-tuning trials only (always)
        C / C_frozen, c_norm='source' (default): the mean/std stored in the pretraining checkpoint
                                (fit on the 90% source-train pool of the other 8 subjects, so no
                                target data), applied to both the fine-tuning and the test data
        C / C_frozen, c_norm='target': refit on the k fine-tuning trials, as for D
"""
from __future__ import annotations

from importlib import metadata
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from .config import CHECKPOINTS_DIR
from .data import apply_normalization, fit_normalization_stats
from .models import build_eegnet
from .train import evaluate
from .utils import set_seed

K_VALUES = [8, 16, 32, 64]
N_CLASSES = 4
CONDITIONS = ['C', 'C_frozen', 'D', 'D_long']
D_FAMILY = ('D', 'D_long')   # from-scratch conditions: random init, lr 1e-3, k-trial normalization
C_NORM_CHOICES = ['source', 'target']

FT_EPOCHS = 30            # fixed number of epochs (k is too small for a validation split)
LR_FINETUNE = 1e-4        # Conditions C and C_frozen (starting from pretrained weights)
LR_SCRATCH = 1e-3         # Condition D (random init uses the Condition A learning rate)
BATCH_SIZE_MAX = 16       # batch size = min(16, k)
BN_MOMENTUM = 0.1
D_LONG_EPOCHS = 100       # Condition D_long: identical to D but trained this many epochs instead of FT_EPOCHS


def library_versions() -> dict:
    """Installed versions of the main libraries (logged next to the results files)."""
    out = {}
    for pkg in ['torch', 'braindecode', 'moabb', 'mne', 'numpy', 'scikit-learn', 'pandas']:
        try:
            out[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            out[pkg] = 'not found'
    return out


def draw_balanced_subset(y_pool: np.ndarray, k: int, seed: int, target: int) -> np.ndarray:
    """
    Pick k/4 trials per class from y_pool, without replacement, with a seed-dependent RNG.

    The RNG depends only on (seed, k, target), so the result is the same every time it is
    called and the same for Conditions C and D. Returns sorted indices into y_pool.
    """
    if k % N_CLASSES != 0:
        raise ValueError(f"k must be a multiple of {N_CLASSES}, got {k}")
    per_class = k // N_CLASSES
    rng = np.random.default_rng([seed, k, target])
    picks = []
    for c in range(N_CLASSES):
        class_idx = np.flatnonzero(y_pool == c)
        if len(class_idx) < per_class:
            raise ValueError(f"class {c} has {len(class_idx)} trials, need {per_class}")
        picks.append(rng.choice(class_idx, size=per_class, replace=False))
    return np.sort(np.concatenate(picks))


def build_finetune_split(target: int, seed: int, k: int, subject_data: dict) -> dict:
    """
    Build the k-trial fine-tuning set and the test set for one (target, seed, k).

    Fine-tuning trials come from session T of the target only. Test = target session E.
    The returned 'stats' are fit on the k fine-tuning trials only. They are the statistics
    used by Condition D and by Condition C with c_norm='target'. (Condition C with
    c_norm='source' ignores them; see prepare_run_data.)

    ft_idx holds absolute indices into the target subject's trial array.
    """
    d = subject_data[target]
    abs_t = np.flatnonzero(d['session'] == 'T')
    abs_e = np.flatnonzero(d['session'] == 'E')
    pick = draw_balanced_subset(d['y'][abs_t], k, seed, target)
    ft_abs = abs_t[pick]
    X_ft, y_ft = d['X'][ft_abs], d['y'][ft_abs]
    return {
        'target': target, 'seed': seed, 'k': k,
        'ft_idx': ft_abs,
        'ft_subject': np.full(k, target, dtype=np.int64),
        'ft_session': d['session'][ft_abs],
        'X_ft': X_ft, 'y_ft': y_ft,
        'X_test': d['X'][abs_e], 'y_test': d['y'][abs_e],
        'stats': fit_normalization_stats(X_ft),
    }


def checkpoint_path(target: int, seed: int, ckpt_dir: Path = CHECKPOINTS_DIR) -> Path:
    """Path of the Condition B pretraining checkpoint for (target, seed)."""
    return Path(ckpt_dir) / f"pretrain_loso_subject{target}_seed{seed}.pt"


def load_checkpoint(path: Path, target: int | None = None, seed: int | None = None) -> dict:
    """Load a Condition B checkpoint; if target/seed are given, the file must be for that pair."""
    ckpt = torch.load(path, map_location='cpu', weights_only=True)
    if target is not None and (ckpt.get('target_subject') != target or ckpt.get('seed') != seed):
        raise ValueError(f"checkpoint {Path(path).name} is for target {ckpt.get('target_subject')}/"
                         f"seed {ckpt.get('seed')}, expected target {target}/seed {seed}")
    return ckpt


def model_from_checkpoint(ckpt: dict) -> nn.Module:
    """Rebuild EEGNet from the checkpoint's model_kwargs and load its weights."""
    model = build_eegnet(**ckpt['model_kwargs'])
    model.load_state_dict(ckpt['state_dict'])
    return model


def prepare_run_data(
    condition: str, target: int, seed: int, k: int, subject_data: dict,
    c_norm: str = 'source', ckpt_dir: Path = CHECKPOINTS_DIR,
) -> dict:
    """
    Single entry point that gives Conditions C, C_frozen and D their data and normalization.

    The k-trial subset and the test set never depend on the condition or on c_norm. Only the
    normalization statistics do:
      D, D_long, or C/C_frozen with c_norm='target' : fit on the k fine-tuning trials (norm_mode 'k_trials')
      C/C_frozen with c_norm='source'       : the statistics stored in the checkpoint
                                              (norm_mode 'checkpoint'): source subjects only,
                                              no target data, nothing refit on target data
    Adds 'norm_stats' (the statistics actually applied), 'norm_mode', 'X_ft_norm', 'X_test_norm'.
    """
    if condition not in CONDITIONS:
        raise ValueError(f"condition must be one of {CONDITIONS}, got {condition!r}")
    if c_norm not in C_NORM_CHOICES:
        raise ValueError(f"c_norm must be one of {C_NORM_CHOICES}, got {c_norm!r}")
    split = build_finetune_split(target, seed, k, subject_data)

    if condition in D_FAMILY or c_norm == 'target':
        norm_stats, norm_mode = split['stats'], 'k_trials'
    else:
        ckpt = load_checkpoint(checkpoint_path(target, seed, ckpt_dir), target, seed)
        norm_stats = {'mean': ckpt['norm_mean'].numpy().copy(), 'std': ckpt['norm_std'].numpy().copy()}
        norm_mode = 'checkpoint'

    split['norm_stats'] = norm_stats
    split['norm_mode'] = norm_mode
    split['X_ft_norm'] = apply_normalization(split['X_ft'], norm_stats)
    split['X_test_norm'] = apply_normalization(split['X_test'], norm_stats)   # never refit on test
    return split


def freeze_temporal_block(model: nn.Module) -> list[nn.Module]:
    """
    Freeze the first temporal convolution and its BatchNorm (braindecode names
    'conv_temporal' and 'bnorm_temporal'). Returns the modules whose BatchNorm running
    statistics must also be kept fixed (put in eval mode) during training.
    """
    for module in (model.conv_temporal, model.bnorm_temporal):
        for p in module.parameters():
            p.requires_grad = False
    return [model.conv_temporal, model.bnorm_temporal]


def finetune_fixed_epochs(
    model: nn.Module, X: np.ndarray, y: np.ndarray, lr: float, batch_size: int,
    epochs: int, device: str, frozen_modules: list[nn.Module] | None = None,
) -> list[float]:
    """
    Train for exactly `epochs` epochs with Adam and cross-entropy. No validation, no early
    stopping, no best-epoch selection: the weights after the last epoch are used.
    Returns the mean training loss of each epoch.
    """
    frozen_modules = frozen_modules or []
    model = model.to(device)
    optimizer = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=lr)
    criterion = nn.CrossEntropyLoss()
    loader = DataLoader(
        TensorDataset(torch.tensor(X, dtype=torch.float32), torch.tensor(y, dtype=torch.long)),
        batch_size=batch_size, shuffle=True,
    )
    losses = []
    for _ in range(epochs):
        model.train()
        for m in frozen_modules:   # keep frozen BatchNorm running stats fixed
            m.eval()
        total, n_batches = 0.0, 0
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()
            total += loss.item()
            n_batches += 1
        losses.append(total / n_batches)
    return losses


def predict_labels(model: nn.Module, X: np.ndarray, device: str = "cpu") -> np.ndarray:
    """Predicted class (argmax) of every trial, computed in eval mode without gradients."""
    model = model.to(device)
    model.eval()
    with torch.no_grad():
        out = model(torch.tensor(X, dtype=torch.float32).to(device))
    return out.argmax(dim=1).cpu().numpy()


def run_single(
    condition: str, target: int, seed: int, k: int, subject_data: dict, device: str,
    ckpt_dir: Path = CHECKPOINTS_DIR, c_norm: str = 'source', d_long_epochs: int = D_LONG_EPOCHS,
    return_predictions: bool = False,
) -> dict:
    """
    Run one (condition, target, seed, k) experiment and return accuracy, kappa and final train loss.

    C / C_frozen: load pretrain_loso_subject{target}_seed{seed}.pt, fine-tune with lr 1e-4,
                  normalized according to c_norm (see prepare_run_data).
    D: fresh random EEGNet (same seed), lr 1e-3, normalized with the k-trial statistics.
    D_long: identical to D (same seed so same initial weights, same subset, lr 1e-3, same batch size,
            k-trial statistics) but trained for d_long_epochs epochs instead of 30. Final weights are used.
    All: batch size min(16, k), 30 epochs, test on session E once at the end.
    If return_predictions is True the result also holds y_true and y_pred (test labels and predicted classes).
    """
    data = prepare_run_data(condition, target, seed, k, subject_data, c_norm=c_norm, ckpt_dir=ckpt_dir)
    X_ft, y_ft = data['X_ft_norm'], data['y_ft']
    set_seed(seed)
    n_epochs = d_long_epochs if condition == 'D_long' else FT_EPOCHS

    frozen: list[nn.Module] = []
    if condition in D_FAMILY:
        model = build_eegnet(n_chans=X_ft.shape[1], n_outputs=4, n_times=X_ft.shape[2],
                             bn_momentum=BN_MOMENTUM)
        lr = LR_SCRATCH
    else:
        # Guard: the file must belong to this (target, seed) and match the data shape.
        ckpt = load_checkpoint(checkpoint_path(target, seed, ckpt_dir), target, seed)
        kw = ckpt['model_kwargs']
        if kw['n_chans'] != X_ft.shape[1] or kw['n_times'] != X_ft.shape[2]:
            raise ValueError(f"checkpoint input shape {kw} does not match data {X_ft.shape}")
        model = model_from_checkpoint(ckpt)
        lr = LR_FINETUNE
        if condition == 'C_frozen':
            frozen = freeze_temporal_block(model)

    losses = finetune_fixed_epochs(model, X_ft, y_ft, lr=lr, batch_size=min(BATCH_SIZE_MAX, k),
                                   epochs=n_epochs, device=device, frozen_modules=frozen)
    # Single evaluation on target session E, after the fixed number of epochs.
    acc, kappa = evaluate(model, data['X_test_norm'], data['y_test'], device)
    result = {'accuracy': acc, 'kappa': kappa, 'final_train_loss': losses[-1], 'norm_mode': data['norm_mode'],
              'epochs': n_epochs}
    if return_predictions:
        # A second eval-mode forward pass on the same final weights and the same normalized test data.
        y_true = data['y_test']
        y_pred = predict_labels(model, data['X_test_norm'], device)
        if abs(float(np.mean(y_pred == y_true)) - acc) > 1e-9:
            raise RuntimeError("predictions do not reproduce the accuracy returned by evaluate()")
        result['y_true'], result['y_pred'] = y_true, y_pred
    return result