"""
Run Condition B: zero-shot leave-one-subject-out (LOSO) transfer.

For each target subject t and seed s:
  source = ALL trials (sessions T and E) of the other 8 subjects
  validation = 10% of the source trials (stratified by class, seed-dependent)
  normalization fit on the remaining 90% source-train pool only
  test = subject t, session E only (evaluated once, after best-epoch weights are restored)
The pretrained weights and normalization stats are saved for Condition C.
"""
import argparse
import json
import sys
import time
from datetime import datetime
from importlib import metadata
from pathlib import Path

import matplotlib
matplotlib.use('Agg')  # non-interactive backend
import matplotlib.pyplot as plt
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import CHECKPOINTS_DIR, FIGURES_DIR, RESULTS_DIR
from src.loso import build_loso_split, load_all_subjects, normalize_split
from src.models import build_eegnet
from src.train import evaluate, train_model
from src.utils import set_seed

COLUMNS = ['subject', 'seed', 'k', 'condition', 'accuracy', 'kappa', 'best_epoch']

# Hyperparameters (Adam lr / batch size as in Condition A).
LR = 1e-3
BATCH_SIZE = 64
PATIENCE = 20          # epochs without improvement before stopping
MIN_EPOCHS = 30       # stopping cannot trigger before this epoch (same rule as train_model default)
ES_METRIC = 'acc'      # validation accuracy, ties broken by lower validation loss
BN_MOMENTUM = 0.1
VAL_FRACTION = 0.1


def library_versions() -> dict:
    """Installed versions of the main libraries (logged next to the results file)."""
    out = {}
    for pkg in ['torch', 'braindecode', 'moabb', 'mne', 'numpy', 'scikit-learn', 'pandas']:
        try:
            out[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            out[pkg] = 'not found'
    return out


def save_run_log(out_path: Path, args: argparse.Namespace, device: str) -> None:
    """Append one JSON line with hyperparameters and library versions for this invocation."""
    entry = {
        'time': datetime.now().isoformat(timespec='seconds'),
        'args': vars(args),
        'device': device,
        'hparams': {
            'lr': LR, 'batch_size': BATCH_SIZE, 'patience': PATIENCE, 'min_epochs': MIN_EPOCHS,
            'es_metric': ES_METRIC, 'bn_momentum': BN_MOMENTUM, 'val_fraction': VAL_FRACTION,
        },
        'versions': library_versions(),
    }
    log_path = out_path.with_name(out_path.stem + '_runlog.jsonl')
    with open(log_path, 'a', encoding='utf-8') as f:
        f.write(json.dumps(entry) + '\n')


def save_loss_curves(history: dict, best_epoch: int, path: Path) -> None:
    """Plot train/val loss and val accuracy with the selected best epoch marked."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    epochs = range(len(history['train_loss']))
    ax1.plot(epochs, history['train_loss'], label='Train loss')
    ax1.plot(epochs, history['val_loss'], label='Val loss')
    ax1.axvline(best_epoch, color='r', linestyle='--', label=f'Best epoch ({best_epoch})')
    ax1.set_xlabel('Epoch'); ax1.set_ylabel('Loss'); ax1.set_title('Condition B: loss')
    ax1.legend(); ax1.grid(True, alpha=0.3)
    ax2.plot(epochs, history['val_acc'], label='Val accuracy', color='green')
    ax2.axvline(best_epoch, color='r', linestyle='--', label=f'Best epoch ({best_epoch})')
    ax2.set_xlabel('Epoch'); ax2.set_ylabel('Accuracy'); ax2.set_title('Condition B: validation accuracy')
    ax2.legend(); ax2.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close(fig)


def print_summary(out_path: Path, subjects: list[int]) -> None:
    """Per-subject mean/std over seeds, with FLAG for mean < 0.35 or any best_epoch <= 2."""
    df = pd.read_csv(out_path)
    df = df[(df['condition'] == 'B') & (df['subject'].isin(subjects))]
    print("\n" + "=" * 60)
    print("SUMMARY (all rows in the file for the requested subjects)")
    print("=" * 60)
    if df.empty:
        print("No rows.")
        return
    means = []
    for s in subjects:
        sub = df[df['subject'] == s]
        if sub.empty:
            continue
        mean, std = sub['accuracy'].mean(), sub['accuracy'].std()
        means.append(mean)
        reasons = []
        if mean < 0.35:
            reasons.append(f"mean accuracy {mean:.4f} < 0.35")
        n_early = int((sub['best_epoch'] <= 2).sum())
        if n_early > 0:
            reasons.append(f"{n_early} of {len(sub)} runs with best_epoch <= 2")
        status = "FLAG: " + "; ".join(reasons) if reasons else "ok"
        print(f"  Subject {s}: {mean:.4f} ± {std:.4f} (n={len(sub)})  {status}")
    print(f"\nMean of subject means: {sum(means) / len(means):.4f}")


def run_condition_b(
    subjects: list[int], seeds: list[int], max_epochs: int, out_path: Path, smoke_test: bool = False,
) -> None:
    """Run Condition B for the given target subjects and seeds, appending one CSV row per run."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    print(f"Early stopping: metric={ES_METRIC}, patience={PATIENCE}, min_epochs={MIN_EPOCHS}, "
          f"max_epochs={max_epochs}")

    if out_path.exists():
        rows = pd.read_csv(out_path).to_dict('records')
        print(f"Loaded {len(rows)} existing rows from {out_path}")
    else:
        rows = []
        print(f"Creating new results file at {out_path}")

    subject_data = load_all_subjects()   # all 9 subjects: target (session E only is used) + 8 sources
    ckpt_prefix = 'smoke_' if smoke_test else ''   # smoke checkpoints never collide with real ones

    for target in subjects:
        print(f"\n{'=' * 60}\nTarget subject {target} (train on the other 8)\n{'=' * 60}")
        for seed in seeds:
            if any(r['subject'] == target and r['seed'] == seed and r['condition'] == 'B' for r in rows):
                print(f"  Subject {target}, seed {seed}: already in {out_path.name}, skipping")
                continue

            t0 = time.time()
            set_seed(seed)
            split = build_loso_split(target, seed, subject_data, val_fraction=VAL_FRACTION)
            # Runtime guard: no trial of the target subject may be in train or validation.
            assert target not in split['train_subject'] and target not in split['val_subject']
            X_train, X_val, X_test = normalize_split(split)
            y_train, y_val, y_test = split['y_train'], split['y_val'], split['y_test']

            model = build_eegnet(n_chans=X_train.shape[1], n_outputs=4, n_times=X_train.shape[2],
                                 bn_momentum=BN_MOMENTUM)
            history, best_epoch = train_model(
                model, X_train, y_train, X_val, y_val,
                lr=LR, batch_size=BATCH_SIZE, max_epochs=max_epochs, patience=PATIENCE,
                device=device, es_metric=ES_METRIC, min_epochs=MIN_EPOCHS,
            )
            # train_model has restored the best-epoch weights; test once, on target session E.
            val_acc, _ = evaluate(model, X_val, y_val, device)
            test_acc, test_kappa = evaluate(model, X_test, y_test, device)

            if best_epoch <= 2:
                print(f"  WARNING: subject {target}, seed {seed}: best_epoch={best_epoch} (<= 2), "
                      f"model may not have learned")
            print(f"  Subject {target}, seed {seed}: best_epoch={best_epoch}, val_acc={val_acc:.4f}, "
                  f"test_acc={test_acc:.4f}, test_kappa={test_kappa:.4f}, "
                  f"epochs_run={len(history['val_acc'])}, elapsed={time.time() - t0:.0f}s")

            # Save pretrained weights + normalization stats for Condition C.
            ckpt_path = CHECKPOINTS_DIR / f"{ckpt_prefix}pretrain_loso_subject{target}_seed{seed}.pt"
            if ckpt_path.exists():
                print(f"  Note: overwriting existing checkpoint {ckpt_path.name} (no matching CSV row)")
            torch.save({
                'state_dict': {k: v.detach().cpu() for k, v in model.state_dict().items()},
                'norm_mean': torch.from_numpy(split['stats']['mean']),
                'norm_std': torch.from_numpy(split['stats']['std']),
                'target_subject': target,
                'seed': seed,
                'best_epoch': best_epoch,
                'k': len(y_train),
                'model_kwargs': {'n_chans': X_train.shape[1], 'n_outputs': 4,
                                 'n_times': X_train.shape[2], 'bn_momentum': BN_MOMENTUM},
                'lr': LR, 'batch_size': BATCH_SIZE, 'es_metric': ES_METRIC,
            }, ckpt_path)

            # Append the row and write the CSV right away so an interrupted run loses nothing.
            rows.append({
                'subject': target, 'seed': seed, 'k': len(y_train), 'condition': 'B',
                'accuracy': test_acc, 'kappa': test_kappa, 'best_epoch': best_epoch,
            })
            pd.DataFrame(rows, columns=COLUMNS).to_csv(out_path, index=False)

            if smoke_test:
                fig_path = FIGURES_DIR / 'smoke_test_condition_b.png'
                save_loss_curves(history, best_epoch, fig_path)
                print(f"\nSmoke test loss curves saved to {fig_path}")
                if history['train_loss'][-1] < history['train_loss'][0]:
                    print("Training loss decreased over the run")
                else:
                    print("WARNING: training loss did not decrease")

    print(f"\nResults file: {out_path}")
    print_summary(out_path, subjects)


def main() -> None:
    parser = argparse.ArgumentParser(description='Condition B: zero-shot leave-one-subject-out')
    parser.add_argument('--subjects', type=int, nargs='+', default=list(range(1, 10)),
                        help='Target subject IDs (default: 1-9)')
    parser.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2, 3, 4],
                        help='Random seeds (default: 0-4)')
    parser.add_argument('--max_epochs', type=int, default=100, help='Maximum epochs (default: 100)')
    parser.add_argument('--out', type=str, default='condition_B.csv',
                        help='Output CSV file name only; always saved inside RESULTS_DIR')
    parser.add_argument('--smoke_test', action='store_true',
                        help='Subject 2, seed 0, 15 epochs, writes condition_B_smoke.csv and a loss figure')
    args = parser.parse_args()

    if args.smoke_test:
        args.subjects, args.seeds, args.max_epochs = [2], [0], 15
        args.out = 'condition_B_smoke.csv'
        print("Running SMOKE TEST: target subject 2, seed 0, 15 epochs")
    if any(s not in range(1, 10) for s in args.subjects):
        parser.error('subjects must be in 1-9')

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    CHECKPOINTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / Path(args.out).name

    device = "cuda" if torch.cuda.is_available() else "cpu"
    save_run_log(out_path, args, device)
    run_condition_b(args.subjects, args.seeds, args.max_epochs, out_path, args.smoke_test)


if __name__ == '__main__':
    main()