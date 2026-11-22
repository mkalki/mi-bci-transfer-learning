"""
Gradient x input attribution for the EEGNet models of Conditions B and C (plain PyTorch autograd, no captum).

Method. For a trial x (22 channels x 501 samples, z-scored with the model's own normalization statistics) and
the model's PREDICTED class c, the attribution is  d logit_c / d x  *  x  (gradient x input), computed in eval
mode, so batch-norm uses its running statistics and dropout is off. Trials are processed in batches; because
eval-mode batch-norm acts per sample, summing the selected logits over a batch gives each sample's own gradient.

Only session E trials of the target subject that the model classified CORRECTLY are used (see
channel_importance). Nothing here trains or tunes anything: the models are fixed before attribution starts, and
the attribution results are never fed back into training, model selection or hyperparameters.

The C model is rebuilt with the same code path as scripts/run_condition_c.py (run_single in src/finetune.py,
source normalization, k=32): same k-trial subset, same checkpoint, same seed, epochs, lr and batch size. The
caller must check that its test accuracy equals the value in condition_C.csv before using it.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from .config import CHECKPOINTS_DIR, LABEL_MAP
from .data import CHANNELS, SFREQ, TMIN, apply_normalization
from .finetune import (
    BATCH_SIZE_MAX, FT_EPOCHS, LR_FINETUNE, checkpoint_path, finetune_fixed_epochs,
    load_checkpoint, model_from_checkpoint, predict_labels, prepare_run_data,
)
from .utils import set_seed

N_CHANNELS = len(CHANNELS)
N_CLASSES = 4
EXPLAIN_K = 32            # Condition C is rebuilt at k = 32 (source normalization)
EXPLAIN_SEED = 20240      # fixed seed of the random-channel draws in the ablation sanity check
SENSORIMOTOR = ['C3', 'C1', 'Cz', 'C2', 'C4', 'CP3', 'CPz', 'CP4', 'FC3', 'FCz', 'FC4']
SM_IDX = [CHANNELS.index(c) for c in SENSORIMOTOR]
CLASS_NAMES = [LABEL_MAP[i] for i in range(N_CLASSES)]


# ----------------------------------------------------------------------------------------------
# Models and inputs
# ----------------------------------------------------------------------------------------------
def session_e_inputs(subject: int, subject_data: dict, norm_stats: dict) -> dict:
    """
    Session E trials of `subject` (and nothing else), raw and normalized with `norm_stats`.

    The statistics are applied, never refit. This is the only place where explain.py gets its attribution inputs.
    """
    d = subject_data[subject]
    mask = d['session'] == 'E'
    X_raw, y = d['X'][mask], d['y'][mask]
    return {'subject': subject, 'session': 'E', 'X_raw': X_raw, 'y': y,
            'X_norm': apply_normalization(X_raw, norm_stats)}


def load_model_B(subject: int, seed: int, ckpt_dir: Path = CHECKPOINTS_DIR) -> tuple[nn.Module, dict]:
    """Condition B model (best-epoch weights) and its stored normalization statistics (source subjects only)."""
    ckpt = load_checkpoint(checkpoint_path(subject, seed, ckpt_dir), subject, seed)
    model = model_from_checkpoint(ckpt)
    stats = {'mean': ckpt['norm_mean'].numpy().copy(), 'std': ckpt['norm_std'].numpy().copy()}
    return model, stats


def rebuild_model_C(
    subject: int, seed: int, subject_data: dict, k: int = EXPLAIN_K, device: str = "cpu",
    ckpt_dir: Path = CHECKPOINTS_DIR,
) -> tuple[nn.Module, dict, dict]:
    """
    Rebuild the Condition C (source norm) model for (subject, seed, k) exactly as run_single() does.

    Order of operations mirrors run_single(): data from prepare_run_data, set_seed(seed), load the checkpoint,
    build the model (which consumes random numbers), fine-tune all layers for FT_EPOCHS with Adam lr 1e-4 and
    batch size min(16, k). Returns (model, norm_stats, data); data also holds X_test_norm for a consistency check.
    """
    data = prepare_run_data('C', subject, seed, k, subject_data, c_norm='source', ckpt_dir=ckpt_dir)
    X_ft, y_ft = data['X_ft_norm'], data['y_ft']
    set_seed(seed)
    ckpt = load_checkpoint(checkpoint_path(subject, seed, ckpt_dir), subject, seed)
    kw = ckpt['model_kwargs']
    if kw['n_chans'] != X_ft.shape[1] or kw['n_times'] != X_ft.shape[2]:
        raise ValueError(f"checkpoint input shape {kw} does not match data {X_ft.shape}")
    model = model_from_checkpoint(ckpt)
    finetune_fixed_epochs(model, X_ft, y_ft, lr=LR_FINETUNE, batch_size=min(BATCH_SIZE_MAX, k),
                          epochs=FT_EPOCHS, device=device, frozen_modules=[])
    return model, data['norm_stats'], data


def accuracy_of(model: nn.Module, X: np.ndarray, y: np.ndarray, device: str = "cpu") -> float:
    """Fraction of trials whose argmax prediction equals the label (eval mode, no gradients)."""
    return float(np.mean(predict_labels(model, X, device) == y))


def model_fingerprint(model: nn.Module) -> str:
    """SHA-1 of all parameters and buffers, used to show that attribution and ablation do not change a model."""
    h = hashlib.sha1()
    for name, tensor in sorted(model.state_dict().items()):
        h.update(name.encode())
        h.update(tensor.detach().cpu().numpy().tobytes())
    return h.hexdigest()


# ----------------------------------------------------------------------------------------------
# Attribution
# ----------------------------------------------------------------------------------------------
def gradient_x_input(
    model: nn.Module, X: np.ndarray, device: str = "cpu", batch_size: int = 64
) -> tuple[np.ndarray, np.ndarray]:
    """
    Gradient x input of the predicted-class logit with respect to the (normalized) input.

    Returns (attr, pred): attr has the shape of X (trials, channels, time); pred is the predicted class per trial.
    Uses torch.autograd.grad on the input only, so no parameter gradient is created and the model is not changed.
    """
    model = model.to(device)
    model.eval()
    dtype = next(model.parameters()).dtype
    attrs, preds = [], []
    for start in range(0, len(X), batch_size):
        xb = torch.as_tensor(np.asarray(X[start:start + batch_size]), dtype=dtype, device=device)
        xb = xb.clone().requires_grad_(True)
        with torch.enable_grad():
            logits = model(xb)
            pred = logits.argmax(dim=1)
            selected = logits.gather(1, pred[:, None]).sum()   # per-sample independent in eval mode
            (grad,) = torch.autograd.grad(selected, xb)
        attrs.append((grad * xb).detach().cpu().numpy())
        preds.append(pred.detach().cpu().numpy())
    return np.concatenate(attrs, axis=0), np.concatenate(preds, axis=0)


def _normalize_sum_to_one(v: np.ndarray) -> np.ndarray | None:
    """Scale a non-negative vector so it sums to 1 (None if it is all zero)."""
    s = float(v.sum())
    return v / s if s > 0 else None


def channel_importance(attr: np.ndarray, y_true: np.ndarray, pred: np.ndarray) -> dict:
    """
    Per-channel importance of one run, from correctly classified trials only.

    For each trial: mean over time of |attribution| per channel. Then the mean over the correct trials, either
    all of them ('all') or those of one true class (0-3), scaled so the 22 channels sum to 1.
    Returns {'all' | class: (vector of 22, number of trials)}; classes without a correct trial are absent.
    """
    correct = pred == y_true
    per_trial = np.abs(attr).mean(axis=2)             # (trials, channels)
    out = {}
    groups = [('all', correct)] + [(c, correct & (y_true == c)) for c in range(N_CLASSES)]
    for key, mask in groups:
        if mask.any():
            vec = _normalize_sum_to_one(per_trial[mask].mean(axis=0))
            if vec is not None:
                out[key] = (vec, int(mask.sum()))
    return out


def temporal_profile(attr: np.ndarray, y_true: np.ndarray, pred: np.ndarray) -> np.ndarray | None:
    """
    Mean |attribution| over channels and correct trials at each time sample, divided by its own mean over time,
    so 1.0 means 'average importance' and the profile is comparable between models. None if no correct trial.
    """
    correct = pred == y_true
    if not correct.any():
        return None
    prof = np.abs(attr[correct]).mean(axis=(0, 1))
    return prof / prof.mean() if prof.mean() > 0 else None


def sensorimotor_share(vec: np.ndarray) -> float:
    """Share of the (sum-to-one) importance that sits on the sensorimotor channel group."""
    return float(np.asarray(vec)[SM_IDX].sum())


# ----------------------------------------------------------------------------------------------
# Ablation sanity check
# ----------------------------------------------------------------------------------------------
def zero_channels(X: np.ndarray, channels) -> np.ndarray:
    """Copy of X with the given channels set to 0. X is z-scored, so 0 is the channel's training mean."""
    Xc = np.array(X, copy=True)
    Xc[:, list(channels), :] = 0.0
    return Xc


def ablation_test(
    model: nn.Module, X: np.ndarray, y: np.ndarray, importance: np.ndarray, device: str,
    rng: np.random.Generator, n_random: int = 10, n_drop: int = 5,
) -> dict:
    """
    Accuracy drop when the n_drop most important channels are zeroed, versus n_random draws of n_drop random channels.

    Same model, same trials (all session E trials of the target), nothing is retrained.
    """
    base = accuracy_of(model, X, y, device)
    top = np.sort(np.argsort(-np.asarray(importance), kind='stable')[:n_drop])
    acc_top = accuracy_of(model, zero_channels(X, top), y, device)
    rand_sets, rand_accs = [], []
    for _ in range(n_random):
        chans = np.sort(rng.choice(N_CHANNELS, size=n_drop, replace=False))
        rand_sets.append(chans)
        rand_accs.append(accuracy_of(model, zero_channels(X, chans), y, device))
    rand_accs = np.asarray(rand_accs)
    rand_drops = base - rand_accs
    return {'base_acc': base, 'top_channels': top, 'acc_top': acc_top, 'drop_top': base - acc_top,
            'rand_sets': rand_sets, 'rand_accs': rand_accs, 'rand_drops': rand_drops,
            'mean_rand_acc': float(rand_accs.mean()), 'mean_rand_drop': float(rand_drops.mean()),
            'std_rand_drop': float(rand_drops.std(ddof=1)) if n_random > 1 else float('nan')}