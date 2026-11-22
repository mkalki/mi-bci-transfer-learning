"""
CSP + LDA baseline (classical reference for Condition A).

For each subject 1-9: fit CSP and LDA on session T only, test once on session E.
Uses the same data loading and window as Condition A (src/data.py).
No z-scoring is applied: CSP works on channel covariances, and log-variance features
are fed to LDA. Nothing is fit on session E.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import mne
from mne.decoding import CSP
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import accuracy_score, cohen_kappa_score
from sklearn.pipeline import make_pipeline

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import RESULTS_DIR
from src.data import load_subject

# mne 1.13.2 CSP has no verbose argument, so silence its per-fit INFO messages globally (no effect on results).
mne.set_log_level('ERROR')


def run_baseline_subject(subject: int) -> dict:
    """Fit CSP(8, log) + LDA on session T, evaluate once on session E."""
    data = load_subject(subject)
    X, y, session = data['X'], data['y'], data['session']

    X_train, y_train = X[session == 'T'].astype(np.float64), y[session == 'T']
    X_test, y_test = X[session == 'E'].astype(np.float64), y[session == 'E']

    # Pipeline.fit only ever sees session T; CSP filters and LDA weights come from T.
    clf = make_pipeline(CSP(n_components=8, log=True), LinearDiscriminantAnalysis())
    clf.fit(X_train, y_train)

    preds = clf.predict(X_test)
    return {
        'subject': subject,
        'accuracy': accuracy_score(y_test, preds),
        'kappa': cohen_kappa_score(y_test, preds),
    }


def main():
    parser = argparse.ArgumentParser(description='CSP+LDA baseline on BCI IV-2a')
    parser.add_argument('--out', type=str, default='baseline_csp_lda.csv',
                        help='Output CSV file name (saved inside RESULTS_DIR)')
    parser.add_argument('--overwrite', action='store_true',
                        help='Allow overwriting an existing output file')
    args = parser.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / Path(args.out).name
    if out_path.exists() and not args.overwrite:
        print(f"{out_path} already exists. Use --overwrite or a different --out. Nothing was run.")
        sys.exit(1)

    rows = []
    for subject in range(1, 10):
        row = run_baseline_subject(subject)
        print(f"Subject {subject}: acc={row['accuracy']:.4f} kappa={row['kappa']:.4f}")
        rows.append(row)

    df = pd.DataFrame(rows, columns=['subject', 'accuracy', 'kappa'])
    df.to_csv(out_path, index=False)
    print(f"\nResults saved to {out_path}\n")
    print(df.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(f"\nMean accuracy: {df['accuracy'].mean():.4f}   Mean kappa: {df['kappa'].mean():.4f}")


if __name__ == '__main__':
    main()