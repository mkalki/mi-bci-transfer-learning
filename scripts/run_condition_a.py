"""
Run Condition A: Within-subject baseline.
Train on session T, validate on a held-out split of T, test on session E.
"""
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import RESULTS_DIR, FIGURES_DIR
from src.data import load_subject, fit_normalization_stats, apply_normalization
from src.models import build_eegnet
from src.train import train_model, evaluate
from src.utils import set_seed

def run_condition_a(
    subjects: list[int],
    seeds: list[int],
    max_epochs: int,
    out_path: Path,
    smoke_test: bool = False,
    es_metric: str = 'acc',
):
    """
    Run Condition A for specified subjects and seeds.
    
    Args:
        subjects: List of subject IDs (1-9).
        seeds: List of random seeds.
        max_epochs: Maximum training epochs.
        out_path: Output CSV path.
        smoke_test: If True, run smoke test (subject 1, seed 0, plot loss curves).
        es_metric: Early-stopping criterion: 'acc' (val accuracy, ties by lower val loss) or 'loss'.
    """
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    print(f"Early-stopping metric: {es_metric}")
    
    # Load or create results CSV
    if out_path.exists():
        results_df = pd.read_csv(out_path)
        print(f"Loaded existing results from {out_path}")
    else:
        results_df = pd.DataFrame(columns=['subject', 'seed', 'k', 'condition', 'accuracy', 'kappa', 'best_epoch'])
        print(f"Creating new results file at {out_path}")
    
    all_results = []
    
    for subject in subjects:
        print(f"\n{'='*60}")
        print(f"Subject {subject}")
        print('='*60)
        
        # Load subject data
        data = load_subject(subject)
        X_all, y_all, session = data['X'], data['y'], data['session']
        
        # Split into train pool (session T) and test (session E)
        train_pool_mask = session == 'T'
        test_mask = session == 'E'
        
        X_train_pool = X_all[train_pool_mask]
        y_train_pool = y_all[train_pool_mask]
        X_test = X_all[test_mask]
        y_test = y_all[test_mask]
        
        for seed in seeds:
            # Check if this run already exists
            existing = results_df[
                (results_df['subject'] == subject) &
                (results_df['seed'] == seed) &
                (results_df['condition'] == 'A')
            ]
            if len(existing) > 0:
                print(f"  Subject {subject}, seed {seed}: already exists, skipping")
                continue
            
            set_seed(seed)
            
            # Split session T into 80% train / 20% validation (stratified)
            X_train, X_val, y_train, y_val = train_test_split(
                X_train_pool, y_train_pool,
                test_size=0.2,
                stratify=y_train_pool,
                random_state=seed
            )
            
            # Fit normalization on training set ONLY
            norm_stats = fit_normalization_stats(X_train)
            X_train = apply_normalization(X_train, norm_stats)
            X_val = apply_normalization(X_val, norm_stats)
            X_test_norm = apply_normalization(X_test, norm_stats)
            
            # Build and train model
            model = build_eegnet(n_chans=22, n_outputs=4, n_times=501)
            history, best_epoch = train_model(
                model, X_train, y_train, X_val, y_val,
                lr=1e-3,
                batch_size=64,
                max_epochs=max_epochs,
                patience=30,
                device=device,
                es_metric=es_metric
            )
            
            # best_epoch is 0-indexed; a very early best epoch means the model never really learned.
            if best_epoch <= 2:
                print(f"  WARNING: subject {subject}, seed {seed}: best_epoch={best_epoch} (<= 2), model may not have learned")

            # Evaluate on validation and test sets
            val_acc, val_kappa = evaluate(model, X_val, y_val, device)
            test_acc, test_kappa = evaluate(model, X_test_norm, y_test, device)
            
            print(f"  Subject {subject}, seed {seed}: "
                  f"best_epoch={best_epoch}, val_acc={val_acc:.4f}, test_acc={test_acc:.4f}, test_kappa={test_kappa:.4f}")
            
            # Save result
            result_row = {
                'subject': subject,
                'seed': seed,
                'k': len(X_train),  # Number of training trials
                'condition': 'A',
                'accuracy': test_acc,
                'kappa': test_kappa,
                'best_epoch': best_epoch
            }
            all_results.append(result_row)
            
            # Smoke test: plot loss curves
            if smoke_test and subject == 1 and seed == 0:
                fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
                
                epochs = range(len(history['train_loss']))
                ax1.plot(epochs, history['train_loss'], label='Train Loss')
                ax1.plot(epochs, history['val_loss'], label='Val Loss')
                ax1.axvline(best_epoch, color='r', linestyle='--', label=f'Best Epoch ({best_epoch})')
                ax1.set_xlabel('Epoch')
                ax1.set_ylabel('Loss')
                ax1.set_title('Training and Validation Loss')
                ax1.legend()
                ax1.grid(True, alpha=0.3)
                
                ax2.plot(epochs, history['val_acc'], label='Val Accuracy', color='green')
                ax2.axvline(best_epoch, color='r', linestyle='--', label=f'Best Epoch ({best_epoch})')
                ax2.set_xlabel('Epoch')
                ax2.set_ylabel('Accuracy')
                ax2.set_title('Validation Accuracy')
                ax2.legend()
                ax2.grid(True, alpha=0.3)
                
                plt.tight_layout()
                smoke_path = FIGURES_DIR / 'smoke_test_subject1.png'
                plt.savefig(smoke_path, dpi=150)
                print(f"\nSmoke test plot saved to {smoke_path}")
                print(f"Final test accuracy: {test_acc:.4f}")
                print(f"Final test kappa: {test_kappa:.4f}")
                
                # Check if training loss decreased
                if history['train_loss'][-1] < history['train_loss'][0]:
                    print("✓ Training loss decreased (expected behavior)")
                else:
                    print("✗ WARNING: Training loss did not decrease!")
    
    # Append new results to CSV
    if all_results:
        new_df = pd.DataFrame(all_results)
        results_df = pd.concat([results_df, new_df], ignore_index=True)
        results_df.to_csv(out_path, index=False)
        print(f"\nResults saved to {out_path}")
    
    # Print summary statistics
    if not smoke_test:
        print("\n" + "="*60)
        print("SUMMARY")
        print("="*60)
        
        condition_a_results = results_df[results_df['condition'] == 'A']
        
        # Per-subject statistics
        print("\nPer-subject accuracy (mean ± std across seeds):")
        for subject in subjects:
            subj_results = condition_a_results[condition_a_results['subject'] == subject]
            if len(subj_results) > 0:
                mean_acc = subj_results['accuracy'].mean()
                std_acc = subj_results['accuracy'].std()
                print(f"  Subject {subject}: {mean_acc:.4f} ± {std_acc:.4f}")
        
        # Overall statistics
        print(f"\nOverall accuracy: {condition_a_results['accuracy'].mean():.4f} ± {condition_a_results['accuracy'].std():.4f}")
        print(f"Overall kappa: {condition_a_results['kappa'].mean():.4f} ± {condition_a_results['kappa'].std():.4f}")
        
        # Per-subject sanity check: FLAG if mean accuracy < 0.35 or any run has best_epoch <= 2.
        print("\nSanity check per subject (FLAG = mean accuracy < 0.35 or any run with best_epoch <= 2):")
        has_best_epoch = 'best_epoch' in condition_a_results.columns
        if not has_best_epoch:
            print("  (best_epoch column missing in this file; only the accuracy check is possible)")
        for subject in subjects:
            subj_results = condition_a_results[condition_a_results['subject'] == subject]
            if len(subj_results) == 0:
                continue
            reasons = []
            subj_mean = subj_results['accuracy'].mean()
            if subj_mean < 0.35:
                reasons.append(f"mean accuracy {subj_mean:.4f} < 0.35")
            if has_best_epoch:
                n_early = int((subj_results['best_epoch'] <= 2).sum())
                if n_early > 0:
                    reasons.append(f"{n_early} of {len(subj_results)} runs with best_epoch <= 2")
            status = "FLAG: " + "; ".join(reasons) if reasons else "ok"
            print(f"  Subject {subject}: {status}")

def main():
    parser = argparse.ArgumentParser(description='Run Condition A: Within-subject baseline')
    parser.add_argument('--subjects', type=int, nargs='+', default=list(range(1, 10)),
                        help='Subject IDs to process (default: 1-9)')
    parser.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2, 3, 4],
                        help='Random seeds (default: 0-4)')
    parser.add_argument('--max_epochs', type=int, default=200,
                        help='Maximum training epochs (default: 200)')
    parser.add_argument('--out', type=str, default='condition_A.csv',
                        help='Output CSV file name only; it is always saved inside RESULTS_DIR')
    parser.add_argument('--es_metric', type=str, choices=['acc', 'loss'], default='acc',
                        help='Early-stopping criterion: val accuracy (ties by lower val loss) or val loss')
    parser.add_argument('--smoke_test', action='store_true',
                        help='Run smoke test (subject 1, seed 0, 30 epochs, plot loss)')
    
    args = parser.parse_args()
    
    # Smoke test overrides
    if args.smoke_test:
        args.subjects = [1]
        args.seeds = [0]
        args.max_epochs = 30
        print("Running SMOKE TEST: subject 1, seed 0, 30 epochs")
    
    # Use only the file name so a value like 'results/condition_A.csv' cannot be joined to RESULTS_DIR twice.
    out_path = RESULTS_DIR / Path(args.out).name
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    
    run_condition_a(
        subjects=args.subjects,
        seeds=args.seeds,
        max_epochs=args.max_epochs,
        out_path=out_path,
        smoke_test=args.smoke_test,
        es_metric=args.es_metric
    )

if __name__ == '__main__':
    main()