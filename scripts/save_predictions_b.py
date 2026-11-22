"""
Save per-trial predictions of the Condition B models for the confusion matrices. No retraining.

For each target subject (default 1-9) and seed (default 0 1 2):
  1. load results/checkpoints/pretrain_loso_subject{t}_seed{s}.pt (best-epoch weights of Condition B)
  2. normalize the target's session E with the statistics stored in that checkpoint (source subjects only)
  3. predict, and compare the recomputed accuracy with the row in results/condition_B.csv
  4. if it matches (difference <= 1e-6), save y_true / y_pred to results/predictions/B_subject{t}_seed{s}.npz
A difference above 1e-6 is printed as MISMATCH and that file is NOT written. condition_B.csv is only read.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import CHECKPOINTS_DIR, PREDICTIONS_DIR, RESULTS_DIR
from src.data import apply_normalization, load_subject
from src.finetune import checkpoint_path, load_checkpoint, model_from_checkpoint, predict_labels

TOL = 1e-6


def predict_session_e(subject: int, seed: int, device: str) -> tuple[np.ndarray, np.ndarray]:
    """Predict session E of `subject` with the Condition B checkpoint for (subject, seed)."""
    # load_checkpoint also checks that the file belongs to this (target, seed).
    ckpt = load_checkpoint(checkpoint_path(subject, seed, CHECKPOINTS_DIR), subject, seed)
    data = load_subject(subject)
    test = data['session'] == 'E'
    stats = {'mean': ckpt['norm_mean'].numpy(), 'std': ckpt['norm_std'].numpy()}   # source-train pool only
    model = model_from_checkpoint(ckpt)
    y_pred = predict_labels(model, apply_normalization(data['X'][test], stats), device)
    return data['y'][test], y_pred


def csv_accuracy(df: pd.DataFrame, subject: int, seed: int) -> float | None:
    """Accuracy of the single matching Condition B row, or None."""
    sub = df[(df['subject'] == subject) & (df['seed'] == seed) & (df['condition'] == 'B')]
    return float(sub['accuracy'].iloc[0]) if len(sub) == 1 else None


def main() -> None:
    parser = argparse.ArgumentParser(description='Save Condition B predictions (no retraining)')
    parser.add_argument('--subjects', type=int, nargs='+', default=list(range(1, 10)))
    parser.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2])
    parser.add_argument('--results_csv', type=str, default='condition_B.csv', help='File name inside RESULTS_DIR')
    args = parser.parse_args()

    csv_path = RESULTS_DIR / Path(args.results_csv).name
    if not csv_path.exists():
        sys.exit(f"{csv_path} not found. Nothing was done.")
    df = pd.read_csv(csv_path)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Using device: {device}; reading {csv_path} (never modified); writing {PREDICTIONS_DIR}\\B_*.npz")

    counts = {'ok': 0, 'mismatch': 0, 'no_row': 0, 'no_ckpt': 0}
    for subject in args.subjects:
        for seed in args.seeds:
            head = f"Subject {subject}, seed {seed}"
            if not checkpoint_path(subject, seed, CHECKPOINTS_DIR).exists():
                print(f"{head}: checkpoint not found, skipped (no fallback to another seed)")
                counts['no_ckpt'] += 1
                continue
            csv_acc = csv_accuracy(df, subject, seed)
            if csv_acc is None:
                print(f"{head}: no single row in {csv_path.name}, skipped")
                counts['no_row'] += 1
                continue
            y_true, y_pred = predict_session_e(subject, seed, device)
            acc = float(np.mean(y_true == y_pred))
            diff = abs(acc - csv_acc)
            msg = f"{head}: recomputed_acc={acc:.6f}, csv_acc={csv_acc:.6f}, diff={diff:.2e}, n_test={len(y_true)}"
            if diff > TOL:
                print(f"{msg}  MISMATCH, file NOT written")
                counts['mismatch'] += 1
                continue
            out = PREDICTIONS_DIR / f"B_subject{subject}_seed{seed}.npz"
            existed = out.exists()
            np.savez(out, y_true=y_true, y_pred=y_pred, subject=subject, seed=seed, accuracy=acc)
            print(f"{msg}  OK -> {out.name}" + (" (overwrote the previous file)" if existed else ""))
            counts['ok'] += 1

    print(f"\n{counts['ok']} files written and matching the CSV, {counts['mismatch']} MISMATCH, "
          f"{counts['no_row']} skipped (no CSV row), {counts['no_ckpt']} skipped (missing checkpoint).")
    if counts['mismatch']:
        print("MISMATCH means the saved checkpoint did not reproduce the stored accuracy. Those runs have no "
              "prediction file and must not be used for the confusion matrix.")
        sys.exit(1)


if __name__ == '__main__':
    main()