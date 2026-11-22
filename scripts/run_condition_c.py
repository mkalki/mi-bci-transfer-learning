"""
Run Conditions C and D (and the C_frozen variant): adapt to a target subject with k labelled trials.

For target subject t, seed s and k in {8, 16, 32, 64}:
  fine-tuning set = k class-balanced trials (k/4 per class) from subject t, session T only
  test            = subject t, session E, evaluated once after the fixed 30 epochs
  C        : Condition B checkpoint (pretrained WITHOUT subject t), all layers, Adam lr 1e-4
  C_frozen : as C, but first temporal conv + its BatchNorm frozen (--freeze_temporal)
  D        : fresh random EEGNet, same data, Adam lr 1e-3 (different from C on purpose)
  D_long   : as D (same init, same subset, lr 1e-3) but --d_long_epochs epochs (default 100)
  All use batch size min(16, k), no validation split, no early stopping, final weights;
  30 epochs (D_long: --d_long_epochs).
Normalization (per-channel z-scoring):
  D always uses mean/std fit on its k fine-tuning trials.
  C / C_frozen use --c_norm:
    source (default): the mean/std stored in the pretraining checkpoint (source subjects only, no
                      target data), applied to the fine-tuning and test data
    target          : mean/std refit on the k fine-tuning trials (same as D)
Results: results/condition_C.csv (C, C_frozen; has a 'norm' column holding the --c_norm value) and
results/condition_D.csv (D and D_long). Rows with different 'norm' values are separate runs.
Predictions (opt-in, for the confusion matrices): --save_predictions also writes y_true / y_pred of C (source
norm) and D_long at k=32 to results/predictions/ for runs computed in that invocation; --recompute_for_predictions
reruns only those existing runs, writes only the .npz files, compares each recomputed accuracy with its CSV row
(MISMATCH if different) and never touches the CSVs.
"""
import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import CHECKPOINTS_DIR, PREDICTIONS_DIR, RESULTS_DIR
from src.data import load_subject
from src.finetune import (
    BATCH_SIZE_MAX, BN_MOMENTUM, C_NORM_CHOICES, D_FAMILY, D_LONG_EPOCHS, FT_EPOCHS, K_VALUES,
    LR_FINETUNE, LR_SCRATCH,
    checkpoint_path, library_versions, run_single,
)

PRED_K = 32          # predictions are saved only at this k
PRED_TOL = 1e-6      # recomputed accuracy must match the CSV row within this tolerance
COLUMNS_D = ['subject', 'seed', 'k', 'condition', 'accuracy', 'kappa']
COLUMNS_C = COLUMNS_D + ['norm']      # C rows also record the --c_norm value


def conditions_to_run(which: str, freeze_temporal: bool) -> list[str]:
    """Condition names for --condition C | D | D_long | both (C and D) | all (C, D and D_long)."""
    conds = []
    if which in ('C', 'both', 'all'):
        conds.append('C')
        if freeze_temporal:
            conds.append('C_frozen')
    if which in ('D', 'both', 'all'):
        conds.append('D')
    if which in ('D_long', 'all'):
        conds.append('D_long')
    return conds


def load_rows(path: Path, needs_norm: bool) -> list[dict]:
    """Existing result rows (empty list if the file does not exist yet)."""
    if not path.exists():
        print(f"Creating new results file at {path}")
        return []
    df = pd.read_csv(path)
    if needs_norm and len(df) > 0 and 'norm' not in df.columns:
        sys.exit(f"{path} has rows but no 'norm' column, so it is unclear how they were normalized. "
                 f"Rename the file or choose another name with --out_c. Nothing was run.")
    print(f"Loaded {len(df)} existing rows from {path}")
    return df.to_dict('records')


def row_exists(rows: list[dict], subject: int, seed: int, k: int, condition: str,
               norm: str | None = None) -> bool:
    """True if this exact run is already in the results (C rows are matched on 'norm' too)."""
    return any(r['subject'] == subject and r['seed'] == seed and r['k'] == k
               and r['condition'] == condition and (norm is None or r.get('norm') == norm)
               for r in rows)


def append_row(path: Path, row: dict, columns: list[str]) -> None:
    """
    Append one result row to the CSV, writing the header only for a new file.

    Existing rows are never rewritten, so earlier results stay byte-identical. The file's
    header must equal `columns`; otherwise the run stops instead of writing misaligned data.
    """
    is_new = (not path.exists()) or path.stat().st_size == 0
    if not is_new:
        with open(path, encoding='utf-8') as f:
            header = f.readline().strip().split(',')
        if header != columns:
            sys.exit(f"{path} has header {header}, expected {columns}. Nothing was written.")
    pd.DataFrame([row], columns=columns).to_csv(path, mode='a', header=is_new, index=False)


def save_run_log(log_path: Path, args: argparse.Namespace, device: str) -> None:
    """Append one JSON line with hyperparameters and library versions for this invocation."""
    entry = {
        'time': datetime.now().isoformat(timespec='seconds'),
        'args': vars(args), 'device': device,
        'hparams': {'epochs': FT_EPOCHS, 'lr_finetune_C': LR_FINETUNE, 'lr_scratch_D': LR_SCRATCH,
                    'batch_size': f'min({BATCH_SIZE_MAX}, k)', 'bn_momentum': BN_MOMENTUM,
                    'c_norm': args.c_norm, 'd_long_epochs': args.d_long_epochs,
                    'normalization_C': ('checkpoint (source subjects only)' if args.c_norm == 'source'
                                        else 'refit on the k fine-tuning trials'),
                    'normalization_D': 'refit on the k fine-tuning trials'},
        'versions': library_versions(),
    }
    with open(log_path, 'a', encoding='utf-8') as f:
        f.write(json.dumps(entry) + '\n')


def print_pivot(paths: list[Path], subjects: list[int], seeds: list[int], ks: list[int]) -> None:
    """Mean test accuracy by condition (and norm) and k, for the requested subjects/seeds/ks."""
    frames = []
    for p in paths:
        if not p.exists():
            continue
        f = pd.read_csv(p)
        if 'norm' in f.columns:
            f['label'] = f['condition'] + ' (norm=' + f['norm'].astype(str) + ')'
        else:
            f['label'] = f['condition'] + ' (norm=k trials)'
        frames.append(f)
    if not frames:
        print("\nNo result files to summarize.")
        return
    df = pd.concat(frames, ignore_index=True)
    df = df[df['subject'].isin(subjects) & df['seed'].isin(seeds) & df['k'].isin(ks)]
    if df.empty:
        print("\nNo rows for the requested subjects/seeds/k.")
        return
    base = ['C', 'C_frozen', 'D', 'D_long']
    order = sorted(set(df['label']), key=lambda s: (base.index(s.split(' ')[0]), s))
    mean = df.pivot_table(index='label', columns='k', values='accuracy', aggfunc='mean').reindex(order)
    count = df.pivot_table(index='label', columns='k', values='accuracy', aggfunc='count').reindex(order)
    print("\n" + "=" * 60)
    print("MEAN TEST ACCURACY by condition/normalization (rows) and k (columns)")
    print("(mean over all subject x seed runs in the files for the requested subjects/seeds)")
    print("=" * 60)
    print(mean.round(4).to_string())
    print("\nNumber of runs behind each cell:")
    print(count.to_string())


def prediction_path(cond: str, target: int, seed: int, k: int) -> Path:
    """File holding y_true / y_pred of one run, e.g. results/predictions/C_subject3_seed0_k32.npz."""
    return PREDICTIONS_DIR / f"{cond}_subject{target}_seed{seed}_k{k}.npz"


def wants_predictions(cond: str, k: int, c_norm: str) -> bool:
    """Predictions are saved only for C (source norm) and D_long at k = PRED_K."""
    return k == PRED_K and (cond == 'D_long' or (cond == 'C' and c_norm == 'source'))


def save_prediction_file(cond: str, target: int, seed: int, k: int, res: dict) -> None:
    """Write y_true / y_pred (plus the run identity and accuracy) to the run's .npz file."""
    PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)
    path = prediction_path(cond, target, seed, k)
    existed = path.exists()
    np.savez(path, y_true=res['y_true'], y_pred=res['y_pred'], subject=target, seed=seed, k=k,
             accuracy=res['accuracy'])
    print(f"      predictions saved to {path}" + (" (overwrote the previous file)" if existed else ""))


def csv_accuracy(df: pd.DataFrame | None, cond: str, target: int, seed: int, k: int,
                 norm: str | None = None) -> float | None:
    """Accuracy of the single matching CSV row, or None if there is no row or more than one."""
    if df is None:
        return None
    m = ((df['subject'] == target) & (df['seed'] == seed) & (df['k'] == k) & (df['condition'] == cond))
    if norm is not None:
        if 'norm' not in df.columns:
            return None
        m &= df['norm'] == norm
    sub = df[m]
    return float(sub['accuracy'].iloc[0]) if len(sub) == 1 else None


def run_recompute_predictions(subjects: list[int], seeds: list[int], out_c: Path, out_d: Path,
                              args: argparse.Namespace) -> None:
    """
    Rerun C (source norm) and D_long at k=PRED_K for runs that already have a CSV row, save
    y_true / y_pred to .npz files, and compare each recomputed accuracy with the CSV row.

    Only the .npz files are written; the result CSVs and the run log are not touched. A run whose
    recomputed accuracy differs from its CSV row by more than PRED_TOL is reported as MISMATCH
    and its file is NOT written.
    """
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    print(f"RECOMPUTE FOR PREDICTIONS: C (source norm) and D_long at k={PRED_K}, only runs that already have "
          f"a CSV row. Writes only {PREDICTIONS_DIR}\\*.npz; the CSVs are only read.")
    df_c = pd.read_csv(out_c) if out_c.exists() else None
    df_d = pd.read_csv(out_d) if out_d.exists() else None
    counts = {'ok': 0, 'mismatch': 0, 'no_row': 0, 'no_ckpt': 0}
    t_start = time.time()
    for target in subjects:
        print(f"\n{'=' * 60}\nTarget subject {target}\n{'=' * 60}")
        subject_data = {target: load_subject(target)}
        for seed in seeds:
            for cond in ('C', 'D_long'):
                label = 'C/source' if cond == 'C' else 'D_long'
                csv_acc = csv_accuracy(df_c if cond == 'C' else df_d, cond, target, seed, PRED_K,
                                       'source' if cond == 'C' else None)
                head = f"  [{label}] subject {target}, seed {seed}, k={PRED_K}"
                if csv_acc is None:
                    print(f"{head}: skipped, no single CSV row to compare against")
                    counts['no_row'] += 1
                    continue
                if cond == 'C' and not checkpoint_path(target, seed, CHECKPOINTS_DIR).exists():
                    print(f"{head}: skipped, checkpoint not found (no fallback to another seed)")
                    counts['no_ckpt'] += 1
                    continue
                t0 = time.time()
                res = run_single(cond, target, seed, PRED_K, subject_data, device, CHECKPOINTS_DIR,
                                 c_norm='source', d_long_epochs=args.d_long_epochs, return_predictions=True)
                diff = abs(res['accuracy'] - csv_acc)
                msg = (f"{head}: recomputed_acc={res['accuracy']:.6f}, csv_acc={csv_acc:.6f}, "
                       f"diff={diff:.2e}, elapsed={time.time() - t0:.1f}s")
                if diff > PRED_TOL:
                    print(f"{msg}  MISMATCH, file NOT written")
                    counts['mismatch'] += 1
                else:
                    print(f"{msg}  OK")
                    save_prediction_file(cond, target, seed, PRED_K, res)
                    counts['ok'] += 1
    print(f"\nFinished in {time.time() - t_start:.1f}s: {counts['ok']} files written and matching the CSV, "
          f"{counts['mismatch']} MISMATCH, {counts['no_row']} skipped (no CSV row), "
          f"{counts['no_ckpt']} skipped (missing checkpoint).")
    if counts['mismatch']:
        print("MISMATCH means the rerun did not reproduce the stored result (different code, library or "
              "non-deterministic floating-point behaviour). Those runs have no prediction file; do not use "
              "them for the confusion matrices.")
        sys.exit(1)


def run(conditions: list[str], subjects: list[int], seeds: list[int], ks: list[int],
        out_c: Path, out_d: Path, log_path: Path, args: argparse.Namespace) -> None:
    """Run all requested (subject, seed, k, condition) combinations, appending one CSV row per run."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    c_norm = args.c_norm
    print(f"Using device: {device}")
    print(f"Conditions: {conditions}; k values: {ks}; epochs={FT_EPOCHS}; "
          f"lr C={LR_FINETUNE}, lr D={LR_SCRATCH}; batch=min({BATCH_SIZE_MAX}, k)")
    if any(c not in D_FAMILY for c in conditions):
        print(f"C normalization (--c_norm): {c_norm} "
              f"({'checkpoint statistics, source subjects only' if c_norm == 'source' else 'refit on the k trials'}); "
              f"D normalization: refit on the k trials")
    save_run_log(log_path, args, device)

    rows_c = load_rows(out_c, needs_norm=True) if any(c not in D_FAMILY for c in conditions) else []
    rows_d = load_rows(out_d, needs_norm=False) if any(c in D_FAMILY for c in conditions) else []
    n_done = n_skipped_existing = n_skipped_ckpt = 0
    t_start = time.time()

    for target in subjects:
        print(f"\n{'=' * 60}\nTarget subject {target}\n{'=' * 60}")
        subject_data = {target: load_subject(target)}
        for seed in seeds:
            ckpt_ok = checkpoint_path(target, seed, CHECKPOINTS_DIR).exists()
            for k in ks:
                for cond in conditions:
                    is_d = cond in D_FAMILY   # D and D_long: stored in condition_D.csv, no checkpoint, no 'norm' column
                    rows, path = (rows_d, out_d) if is_d else (rows_c, out_c)
                    norm = None if is_d else c_norm
                    label = cond if is_d else f"{cond}/{c_norm}"
                    if row_exists(rows, target, seed, k, cond, norm):
                        print(f"  [{label}] subject {target}, seed {seed}, k={k}: already in {path.name}, skipping")
                        n_skipped_existing += 1
                        continue
                    if not is_d and not ckpt_ok:
                        print(f"  [{label}] subject {target}, seed {seed}, k={k}: SKIPPED, checkpoint "
                              f"{checkpoint_path(target, seed, CHECKPOINTS_DIR).name} not found "
                              f"(no fallback to another seed)")
                        n_skipped_ckpt += 1
                        continue
                    t0 = time.time()
                    want_pred = args.save_predictions and wants_predictions(cond, k, c_norm)
                    res = run_single(cond, target, seed, k, subject_data, device, CHECKPOINTS_DIR, c_norm=c_norm,
                                  d_long_epochs=args.d_long_epochs,
                                     return_predictions=want_pred)
                    print(f"  [{label}] subject {target}, seed {seed}, k={k}: test_acc={res['accuracy']:.4f}, "
                          f"test_kappa={res['kappa']:.4f}, final_train_loss={res['final_train_loss']:.4f}, "
                          f"epochs={res['epochs']}, norm_stats={res['norm_mode']}, elapsed={time.time() - t0:.1f}s")
                    if want_pred:   # the flag only writes the .npz file; CSV rows are handled exactly as without it
                        save_prediction_file(cond, target, seed, k, res)
                    row = {'subject': target, 'seed': seed, 'k': k, 'condition': cond,
                           'accuracy': res['accuracy'], 'kappa': res['kappa']}
                    if not is_d:
                        row['norm'] = c_norm
                    rows.append(row)
                    # Write immediately so an interrupted run loses nothing.
                    append_row(path, row, COLUMNS_D if is_d else COLUMNS_C)
                    n_done += 1

    print(f"\nFinished: {n_done} runs, {n_skipped_existing} already present, "
          f"{n_skipped_ckpt} skipped (missing checkpoint). Total runtime {time.time() - t_start:.1f}s")
    print_pivot([out_c, out_d], subjects, seeds, ks)


def main() -> None:
    parser = argparse.ArgumentParser(description='Conditions C and D: k-trial adaptation of a target subject')
    parser.add_argument('--condition', choices=['C', 'D', 'D_long', 'both', 'all'], default='both',
                        help="C, D, D_long, 'both' = C and D (as before), 'all' = C, D and D_long")
    parser.add_argument('--d_long_epochs', type=int, default=D_LONG_EPOCHS,
                        help='Epochs for Condition D_long (default 100). D_long rows are saved to '
                             'condition_D.csv as condition "D_long".')
    parser.add_argument('--c_norm', choices=C_NORM_CHOICES, default='source',
                        help="Normalization for C/C_frozen: 'source' = statistics stored in the pretraining "
                             "checkpoint (source subjects only); 'target' = refit on the k fine-tuning trials. "
                             "D always uses the k-trial statistics.")
    parser.add_argument('--freeze_temporal', action='store_true',
                        help='Also run C_frozen (first temporal conv + its BatchNorm frozen)')
    parser.add_argument('--subjects', type=int, nargs='+', default=list(range(1, 10)))
    parser.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2, 3, 4])
    parser.add_argument('--ks', type=int, nargs='+', default=K_VALUES, help='k values (default 8 16 32 64)')
    parser.add_argument('--out_c', type=str, default='condition_C.csv', help='File name inside RESULTS_DIR')
    parser.add_argument('--out_d', type=str, default='condition_D.csv', help='File name inside RESULTS_DIR')
    parser.add_argument('--smoke_test', action='store_true',
                        help='One subject (--smoke_subject), seed 0, k=32; writes '
                             'condition_C_smoke.csv / condition_D_smoke.csv')
    parser.add_argument('--smoke_subject', type=int, default=2,
                        help='Target subject used by --smoke_test (default 2)')
    parser.add_argument('--save_predictions', action='store_true',
                        help='Also save y_true / y_pred of C (source norm) and D_long at k=32 to '
                             'results/predictions/ for runs computed in this invocation. Adds no CSV rows by itself.')
    parser.add_argument('--recompute_for_predictions', action='store_true',
                        help='Rerun only C (source norm) and D_long at k=32 for runs that already have a CSV row, '
                             'write only the .npz prediction files and compare each recomputed accuracy with its '
                             'CSV row (MISMATCH if different). Never writes the CSVs. Use with --seeds 0 1 2.')
    args = parser.parse_args()

    if args.smoke_test:
        args.subjects, args.seeds, args.ks = [args.smoke_subject], [0], [32]
        args.out_c, args.out_d = 'condition_C_smoke.csv', 'condition_D_smoke.csv'
        print(f"Running SMOKE TEST: target subject {args.smoke_subject}, seed 0, k=32")
    elif args.smoke_subject != 2:
        print("Note: --smoke_subject is ignored without --smoke_test")
    if any(s not in range(1, 10) for s in args.subjects):
        parser.error('subjects must be in 1-9')
    if any(k % 4 != 0 or k <= 0 for k in args.ks):
        parser.error('every k must be a positive multiple of 4 (class-balanced)')
    if args.freeze_temporal and args.condition in ('D', 'D_long'):
        print("Note: --freeze_temporal has no effect with --condition D")
    if args.condition in ('D', 'D_long') and args.c_norm != 'source':
        print("Note: --c_norm has no effect with --condition D (D always uses the k-trial statistics)")

    if args.recompute_for_predictions:
        args.save_predictions = True
        if args.smoke_test:
            parser.error('--recompute_for_predictions cannot be combined with --smoke_test')
        if args.c_norm != 'source':
            parser.error('--recompute_for_predictions reproduces the source-norm C rows; remove --c_norm target')
        if args.d_long_epochs != D_LONG_EPOCHS:
            parser.error(f'--recompute_for_predictions must use the default --d_long_epochs {D_LONG_EPOCHS}')
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_c, out_d = RESULTS_DIR / Path(args.out_c).name, RESULTS_DIR / Path(args.out_d).name
    log_path = RESULTS_DIR / ('condition_CD_smoke_runlog.jsonl' if args.smoke_test else 'condition_CD_runlog.jsonl')
    conditions = conditions_to_run(args.condition, args.freeze_temporal)
    if args.d_long_epochs <= 0:
        parser.error('--d_long_epochs must be positive')
    if 'D_long' in conditions and args.d_long_epochs != D_LONG_EPOCHS:
        print(f"WARNING: --d_long_epochs={args.d_long_epochs} differs from the default {D_LONG_EPOCHS}. "
              f"Rows are still labelled 'D_long' and existing D_long rows are skipped; use --out_d with "
              f"a different file name to keep different epoch counts apart.")
    if args.recompute_for_predictions:
        run_recompute_predictions(args.subjects, args.seeds, out_c, out_d, args)
        return
    run(conditions, args.subjects, args.seeds, args.ks, out_c, out_d, log_path, args)


if __name__ == '__main__':
    main()