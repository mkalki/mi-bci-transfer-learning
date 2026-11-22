"""
Analysis of Conditions A, B, C, C_frozen, D and D_long. Reads CSV files only.

Every number printed or saved is computed from results/condition_A.csv, condition_B.csv,
condition_C.csv, condition_D.csv and baseline_csp_lda.csv. Nothing is hardcoded and nothing is
simulated. Only seeds in --seeds (default 0 1 2) are used; other rows are counted and ignored.

Aggregation: for each condition and k, accuracy is first averaged over seeds within each subject,
then the mean and the standard deviation (ddof=1) are taken ACROSS SUBJECTS. The standard
deviation therefore describes subject-to-subject spread and does not include seed-to-seed spread
(reported separately as mean_seed_std).

Outputs (derived files, regenerated on every run; the input CSVs are never modified):
  results/summary_table.csv, results/summary_table.md, results/per_subject_k32.csv (k = --table_k),
  results/stats.csv, results/negative_transfer_k32.csv, results/missing_runs.csv,
  figures/accuracy_vs_k.png, figures/per_subject_bars.png
Confusion matrices (figures/confusion_matrix_B.png, _C_k32.png, _D_long_k32.png) are drawn from the saved
per-trial predictions in results/predictions/ (written by scripts/save_predictions_b.py and
scripts/run_condition_c.py --recompute_for_predictions). A figure is drawn only when every expected file exists
and reproduces the accuracy in the result CSV; otherwise the missing files are listed.
Main comparisons (k=32): C vs D_long and C vs B. All other tests are exploratory.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')  # non-interactive backend
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FixedLocator, ScalarFormatter
from scipy.stats import wilcoxon

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import FIGURES_DIR, LABEL_MAP, RESULTS_DIR

ORDER = ['A', 'B', 'C_source', 'C_target', 'C_frozen_source', 'C_frozen_target', 'D', 'D_long']
LABEL = {
    'A': 'A (within-subject)', 'B': 'B (zero-shot LOSO)',
    'C_source': 'C (source norm)', 'C_target': 'C (target norm)',
    'C_frozen_source': 'C_frozen (source norm)', 'C_frozen_target': 'C_frozen (target norm)',
    'D': 'D (from scratch)', 'D_long': 'D_long (from scratch, longer)',
}
MAIN_K = 32   # k of the two main comparisons: C vs D_long and C vs B (everything else is exploratory)
K_FREE = ('A', 'B')   # not defined per fine-tuning k: A trains on target session T, B on the other subjects
BASE_COLS = ['subject', 'seed', 'k', 'condition', 'accuracy', 'kappa']


def read_csv_checked(path: Path, required: list[str]) -> pd.DataFrame | None:
    """Read a CSV; return None (with a warning) if it is missing or lacks required columns."""
    if not path.exists():
        print(f"WARNING: {path} not found; the conditions stored in it are skipped.")
        return None
    df = pd.read_csv(path)
    missing = [c for c in required if c not in df.columns]
    if missing:
        print(f"WARNING: {path} has no column(s) {missing}; the conditions stored in it are skipped.")
        return None
    return df


def load_runs(results_dir: Path, seeds: list[int]) -> tuple[pd.DataFrame, dict, dict]:
    """
    Load all conditions into one long table with columns key, subject, seed, k, train_trials,
    accuracy, kappa. k is the number of fine-tuning trials (NaN for A and B, whose 'k' column in
    the files is the training-set size, kept as train_trials). Keys: A, B, C_source, C_target,
    C_frozen_source, C_frozen_target, D, D_long. Also returns rows excluded by the seed filter and
    duplicate rows dropped, per key.
    """
    frames, n_excluded = [], {}
    sources = [('condition_A.csv', ['A'], False), ('condition_B.csv', ['B'], False),
               ('condition_C.csv', ['C', 'C_frozen'], True), ('condition_D.csv', ['D', 'D_long'], False)]
    for fname, conds, has_norm in sources:
        df = read_csv_checked(results_dir / fname, BASE_COLS + (['norm'] if has_norm else []))
        if df is None:
            continue
        df = df[df['condition'].isin(conds)].copy()
        if has_norm:
            df['key'] = df['condition'] + '_' + df['norm'].astype(str)
        else:
            df['key'] = df['condition']
        out_of_seeds = ~df['seed'].isin(seeds)
        for key, n in df[out_of_seeds].groupby('key').size().items():
            n_excluded[key] = int(n)
        df = df[~out_of_seeds].copy()
        df['train_trials'] = df['k']
        if fname in ('condition_A.csv', 'condition_B.csv'):
            df['k'] = np.nan
        frames.append(df[['key', 'subject', 'seed', 'k', 'train_trials', 'accuracy', 'kappa']])
    cols = ['key', 'subject', 'seed', 'k', 'train_trials', 'accuracy', 'kappa']
    if not frames:
        return pd.DataFrame(columns=cols), n_excluded, {}
    runs = pd.concat(frames, ignore_index=True)
    dup = runs.duplicated(['key', 'subject', 'seed', 'k'], keep='first')
    n_dupes = {key: int(n) for key, n in runs[dup].groupby('key').size().items()}
    return runs[~dup].reset_index(drop=True), n_excluded, n_dupes


def load_baseline(results_dir: Path) -> pd.DataFrame | None:
    """CSP+LDA reference (one deterministic run per subject, no seeds)."""
    return read_csv_checked(results_dir / 'baseline_csp_lda.csv', ['subject', 'accuracy', 'kappa'])


def subject_stats(runs: pd.DataFrame, key: str, k: int | None = None, metric: str = 'accuracy') -> pd.DataFrame:
    """Per-subject mean, std and count over seeds for one condition (and one k, if given)."""
    sub = runs[runs['key'] == key]
    if k is not None:
        sub = sub[sub['k'] == k]
    if sub.empty:
        return pd.DataFrame({'mean': pd.Series(dtype=float), 'std': pd.Series(dtype=float),
                             'count': pd.Series(dtype=int)})
    return sub.groupby('subject')[metric].agg(['mean', 'std', 'count'])


def build_summary(runs, baseline, ks, subjects) -> pd.DataFrame:
    """Main table: mean/std across subjects of seed-averaged accuracy, per condition and k."""
    rows = []
    for key in ORDER:
        for k in ([None] if key in K_FREE else ks):
            sa = subject_stats(runs, key, k)
            sa = sa[sa.index.isin(subjects)]
            if sa.empty:
                continue
            sk = subject_stats(runs, key, k, 'kappa')
            sk = sk[sk.index.isin(subjects)]
            if k is None:
                train = runs[runs['key'] == key]['train_trials']
                train = int(train.median()) if len(train) else np.nan
            else:
                train = k
            rows.append({'condition': key, 'k': np.nan if k is None else k, 'train_trials': train,
                         'n_subjects': len(sa), 'mean_accuracy': sa['mean'].mean(),
                         'std_accuracy': sa['mean'].std(), 'mean_seed_std': sa['std'].mean(),
                         'mean_kappa': sk['mean'].mean()})
    if baseline is not None:
        b = baseline[baseline['subject'].isin(subjects)]
        rows.append({'condition': 'CSP+LDA (reference)', 'k': np.nan, 'train_trials': np.nan,
                     'n_subjects': len(b), 'mean_accuracy': b['accuracy'].mean(),
                     'std_accuracy': b['accuracy'].std(), 'mean_seed_std': np.nan,
                     'mean_kappa': b['kappa'].mean()})
    return pd.DataFrame(rows)


def per_subject_table(runs, baseline, subjects, k) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per-subject accuracy at k (A and B are k-independent). Returns (numeric, display) tables."""
    idx = pd.Index(subjects, name='subject')
    num, txt = pd.DataFrame(index=idx), pd.DataFrame(index=idx)
    for key in ORDER:
        st = subject_stats(runs, key, None if key in K_FREE else k).reindex(subjects)
        if st['mean'].isna().all():
            continue
        num[key], num[key + '_seedstd'] = st['mean'], st['std']
        txt[LABEL[key]] = [f"{m:.4f} ± {s:.4f}" if pd.notna(m) and pd.notna(s) else
                           (f"{m:.4f}" if pd.notna(m) else '-') for m, s in zip(st['mean'], st['std'])]
    if baseline is not None:
        b = baseline.set_index('subject')['accuracy'].reindex(subjects)
        num['CSP_LDA'] = b
        txt['CSP+LDA'] = [f"{v:.4f}" if pd.notna(v) else '-' for v in b]
    mean_row = {col: f"{num[key].mean():.4f}" for col, key in
                [(LABEL[k_], k_) for k_ in ORDER if k_ in num.columns] + [('CSP+LDA', 'CSP_LDA')] if key in num.columns}
    txt.loc['mean over subjects'] = pd.Series(mean_row)
    return num, txt


def paired_wilcoxon(a: pd.Series, b: pd.Series) -> dict:
    """Two-sided paired Wilcoxon signed-rank test on per-subject values (first minus second)."""
    common = a.dropna().index.intersection(b.dropna().index)
    x, y = a.loc[common].to_numpy(float), b.loc[common].to_numpy(float)
    d = x - y
    nz = d[d != 0]
    n_eff = len(nz)
    out = {'n': len(d), 'mean_diff': float(d.mean()) if len(d) else np.nan,
           'median_diff': float(np.median(d)) if len(d) else np.nan,
           'n_positive': int((d > 0).sum()), 'n_negative': int((d < 0).sum()), 'n_zero': int((d == 0).sum()),
           'min_possible_p_exact': 2.0 / 2 ** n_eff if n_eff > 0 else np.nan,
           'ties_or_zeros': bool((d == 0).any() or len(np.unique(np.round(np.abs(nz), 12))) < n_eff),
           'statistic': np.nan, 'p_value': np.nan, 'note': ''}
    if len(d) == 0:
        out['note'] = 'no common subjects (condition missing)'
    elif n_eff == 0:
        out['note'] = 'all differences are zero'
    else:
        try:
            res = wilcoxon(x, y, alternative='two-sided')
            out['statistic'], out['p_value'] = float(res.statistic), float(res.pvalue)
        except ValueError as e:
            out['note'] = f"test failed: {e}"
    if out['ties_or_zeros'] and n_eff > 0:
        out['note'] = (out['note'] + ' ' if out['note'] else '') + \
            'zeros or tied differences present: scipy may use a normal approximation instead of the exact test'
    return out


def build_stats(runs, subjects, ks, primary, alpha) -> tuple[pd.DataFrame, str]:
    """Paired Wilcoxon tests per k across subjects (per-subject means over seeds)."""
    ck, fk = f"C_{primary}", f"C_frozen_{primary}"
    pairs = [(ck, 'D'), (ck, 'D_long'), (ck, 'B'), ('C_source', 'C_target'), (ck, fk)]
    rows = []
    for k in ks:
        for a_key, b_key in pairs:
            sa = subject_stats(runs, a_key, None if a_key in K_FREE else k)['mean']
            sb = subject_stats(runs, b_key, None if b_key in K_FREE else k)['mean']
            sa, sb = sa[sa.index.isin(subjects)], sb[sb.index.isin(subjects)]
            rows.append({'k': k, 'comparison': f"{a_key} vs {b_key}", 'diff_is': f"{a_key} minus {b_key}",
                         **paired_wilcoxon(sa, sb)})
    df = pd.DataFrame(rows)
    n_tests = int(df['p_value'].notna().sum())
    df['n_tests_in_family'] = n_tests
    df['p_bonferroni'] = (df['p_value'] * n_tests).clip(upper=1.0) if n_tests else np.nan
    # The two main comparisons (at MAIN_K); every other row is exploratory.
    is_main = (df['k'] == MAIN_K) & df['comparison'].isin([f"{ck} vs D_long", f"{ck} vs B"])
    n_main = int((is_main & df['p_value'].notna()).sum())
    df['role'] = np.where(is_main, 'main', 'exploratory')
    df['p_bonferroni_main_family'] = np.where(is_main, (df['p_value'] * n_main).clip(upper=1.0), np.nan)
    n_pairs = len(subjects)
    min_p = 2.0 / 2 ** n_pairs
    msg = (f"Wilcoxon signed-rank, two-sided, paired across n={n_pairs} subjects. With {n_pairs} pairs and no "
           f"zero differences the smallest attainable exact two-sided p-value is 2/2^{n_pairs} = {min_p:.6f}. "
           f"Power is low: only large, consistent differences can reach small p-values. "
           f"stats.csv holds {n_tests} tests with computed p-values; p_value is UNCORRECTED, and "
           f"p_bonferroni multiplies by {n_tests} (family = all rows in stats.csv). ")
    if n_tests:
        thr = alpha / n_tests
        msg += (f"The Bonferroni threshold {alpha}/{n_tests} = {thr:.6f} is "
                f"{'BELOW' if thr < min_p else 'not below'} the smallest attainable p, so "
                f"{'no test in this family can pass a Bonferroni correction.' if thr < min_p else 'a corrected result is possible only for the most extreme outcomes.'} "
                f"About {alpha * n_tests:.1f} of {n_tests} uncorrected tests would fall below {alpha} by chance if every null were true. "
                f"The comparisons are not independent (shared C and D data across k), so treat all p-values as descriptive.")
    return df, msg


def negative_transfer_table(runs, subjects, k, primary) -> pd.DataFrame:
    """Per subject at k: C minus B and C minus A (plus C minus D), with flags where C is lower."""
    ck = f"C_{primary}"
    A = subject_stats(runs, 'A').reindex(subjects)['mean']
    B = subject_stats(runs, 'B').reindex(subjects)['mean']
    C = subject_stats(runs, ck, k).reindex(subjects)
    D = subject_stats(runs, 'D', k).reindex(subjects)['mean']
    df = pd.DataFrame({'subject': subjects, 'A': A.values, 'B': B.values, 'C': C['mean'].values,
                       'C_seedstd': C['std'].values, 'D': D.values})
    df['C_minus_B'], df['C_minus_A'], df['C_minus_D'] = df['C'] - df['B'], df['C'] - df['A'], df['C'] - df['D']
    flags = []
    for _, r in df.iterrows():
        f = [name for col, name in [('C_minus_B', 'C<B (adapting k trials ends below zero-shot)'),
                                    ('C_minus_A', 'C<A (below within-subject)'),
                                    ('C_minus_D', 'C<D (pretraining worse than scratch)')]
             if pd.notna(r[col]) and r[col] < 0]
        flags.append('; '.join(f) if f else 'none')
    df['flags'] = flags
    return df


def integrity_check(runs, seeds, ks, subjects, n_excluded, n_dupes) -> tuple[str, pd.DataFrame]:
    """Row counts per condition against the expected grid, and the list of missing combinations."""
    present, expected, missing = {}, {}, []
    for key in ORDER:
        kk = [None] if key in K_FREE else ks
        combos = [(s, sd, k) for s in subjects for sd in seeds for k in kk]
        sub = runs[runs['key'] == key]
        have = {(int(r.subject), int(r.seed), None if key in K_FREE else int(r.k)) for r in sub.itertuples()}
        expected[key] = len(combos)
        present[key] = sum(1 for c in combos if c in have)
        missing += [{'condition': key, 'subject': c[0], 'seed': c[1], 'k': c[2]} for c in combos if c not in have]
    line = ("INTEGRITY: rows used/expected: " + ", ".join(f"{k} {present[k]}/{expected[k]}" for k in ORDER)
            + f"; missing combinations: {len(missing)}"
            + (f"; rows ignored by the seed filter: {n_excluded}" if n_excluded else "")
            + (f"; duplicate rows dropped: {n_dupes}" if n_dupes else ""))
    return line, pd.DataFrame(missing, columns=['condition', 'subject', 'seed', 'k'])


def md_table(df: pd.DataFrame, digits: int = 4) -> str:
    """Render a DataFrame as a GitHub-style markdown table (no tabulate dependency)."""
    def fmt(v) -> str:
        if isinstance(v, (float, np.floating)):
            return '-' if np.isnan(v) else f"{v:.{digits}f}"
        return str(v)
    head = '| ' + ' | '.join(map(str, df.columns)) + ' |'
    sep = '|' + '|'.join(['---'] * len(df.columns)) + '|'
    body = ['| ' + ' | '.join(fmt(v) for v in row) + ' |' for row in df.itertuples(index=False, name=None)]
    return '\n'.join([head, sep] + body)


def write_file(path: Path, writer) -> None:
    """Run writer(path) and say whether an existing derived file was overwritten."""
    existed = path.exists()
    path.parent.mkdir(parents=True, exist_ok=True)
    writer(path)
    print(f"  wrote {path}" + (" (overwrote the previous version)" if existed else ""))


def plot_accuracy_vs_k(runs, ks, subjects, primary, path: Path) -> None:
    """Accuracy vs k for C, C_frozen, D, D_long (mean +- std across subjects), with B and A as lines."""
    fig, ax = plt.subplots(figsize=(8, 5.5))
    series = [(f'C_{primary}', f'C ({primary} norm)', 'tab:blue', 'o'),
              (f'C_frozen_{primary}', f'C_frozen ({primary} norm)', 'tab:cyan', 's'),
              ('D', 'D (30 epochs)', 'tab:red', '^'),
              ('D_long', 'D_long (100 epochs)', 'tab:orange', 'v')]
    for key, label, color, marker in series:
        xs, ms, ss = [], [], []
        for k in ks:
            st = subject_stats(runs, key, k)
            st = st[st.index.isin(subjects)]
            if st.empty:
                continue
            xs.append(k)
            ms.append(st['mean'].mean())
            ss.append(st['mean'].std())
        if xs:
            ax.errorbar(xs, ms, yerr=ss, label=label, color=color, marker=marker, capsize=3, linewidth=1.5)
    for key, color, style in [('B', 'tab:green', '--'), ('A', 'black', '-.')]:
        st = subject_stats(runs, key)
        st = st[st.index.isin(subjects)]
        if not st.empty:
            m = st['mean'].mean()
            ax.axhline(m, color=color, linestyle=style, label=f"{LABEL[key]}, mean {m:.3f}")
    ax.axhline(0.25, color='gray', linestyle=':', label='chance (0.25)')
    ax.set_xscale('log', base=2)
    ax.set_xticks(ks)
    ax.xaxis.set_major_formatter(ScalarFormatter())
    ax.minorticks_off()
    ax.set_xlabel('k (fine-tuning trials from target session T)')
    ax.set_ylabel('Test accuracy (target session E)')
    ax.set_title('Accuracy vs k: mean over subjects, error bars = std across subjects')
    ax.set_ylim(0, 1)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8, loc='best')
    plt.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(path, dpi=150)
    plt.close(fig)


def plot_per_subject_bars(num: pd.DataFrame, primary: str, k: int, path: Path) -> None:
    """Per-subject accuracy for A, B, C and D at k; error bars = std across seeds."""
    cols = [('A', 'A (within-subject)'), ('B', 'B (zero-shot)'),
            (f'C_{primary}', f'C ({primary} norm), k={k}'), ('D', f'D, k={k}')]
    cols = [(key, lab) for key, lab in cols if key in num.columns]
    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(num.index))
    width = 0.8 / max(len(cols), 1)
    for i, (key, lab) in enumerate(cols):
        err = num[key + '_seedstd'].fillna(0).to_numpy() if (key + '_seedstd') in num.columns else None
        ax.bar(x + i * width - 0.4 + width / 2, num[key].to_numpy(), width, yerr=err, capsize=2, label=lab)
    ax.axhline(0.25, color='gray', linestyle=':', label='chance (0.25)')
    ax.set_xticks(x)
    ax.set_xticklabels([f"S{s}" for s in num.index])
    ax.set_ylabel('Test accuracy (target session E)')
    ax.set_title('Per-subject accuracy (mean over seeds, error bars = std across seeds)')
    ax.set_ylim(0, 1)
    ax.grid(True, axis='y', alpha=0.3)
    ax.legend(fontsize=8, ncol=3)
    plt.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(path, dpi=150)
    plt.close(fig)


PRED_SPECS = [
    # (key in the run table, file name pattern, k filter, figure file, title)
    ('B', 'B_subject{subject}_seed{seed}.npz', None, 'confusion_matrix_B.png',
     'Condition B (zero-shot LOSO)'),
    ('C_source', 'C_subject{subject}_seed{seed}_k' + str(MAIN_K) + '.npz', MAIN_K,
     f'confusion_matrix_C_k{MAIN_K}.png', f'Condition C (source norm), k={MAIN_K}'),
    ('D_long', 'D_long_subject{subject}_seed{seed}_k' + str(MAIN_K) + '.npz', MAIN_K,
     f'confusion_matrix_D_long_k{MAIN_K}.png', f'Condition D_long, k={MAIN_K}'),
]
PRED_TOL = 1e-6


def confusion_counts(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int = 4) -> np.ndarray:
    """Confusion matrix of counts: rows = true class, columns = predicted class."""
    idx = y_true.astype(int) * n_classes + y_pred.astype(int)
    return np.bincount(idx, minlength=n_classes * n_classes).reshape(n_classes, n_classes)


def row_normalize(cm: np.ndarray) -> np.ndarray:
    """Divide each row by its sum (rows with no trials become NaN and are ignored in the average)."""
    sums = cm.sum(axis=1, keepdims=True).astype(float)
    with np.errstate(invalid='ignore', divide='ignore'):
        return np.where(sums > 0, cm / sums, np.nan)


def plot_confusion(cm: np.ndarray, n_runs: int, title: str, path: Path) -> None:
    """Draw a row-normalized confusion matrix with the cell values written in."""
    names = [LABEL_MAP[i] for i in range(cm.shape[0])]
    fig, ax = plt.subplots(figsize=(5.8, 5.0))
    im = ax.imshow(cm, vmin=0, vmax=1, cmap='Blues')
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, rotation=30, ha='right')
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names)
    ax.set_xlabel('Predicted class')
    ax.set_ylabel('True class')
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, f"{cm[i, j]:.2f}", ha='center', va='center',
                    color='white' if cm[i, j] > 0.5 else 'black')
    ax.set_title(f"{title}\nrow-normalized, mean of {n_runs} subject x seed runs", fontsize=10)
    fig.colorbar(im, ax=ax, fraction=0.046, label='fraction of true-class trials')
    plt.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(path, dpi=150)
    plt.close(fig)


def confusion_figures(runs, subjects, seeds, results_dir: Path, figures_dir: Path) -> None:
    """
    Draw the three confusion matrices from results/predictions/*.npz.

    A figure is drawn only if every expected (subject, seed) file exists AND the accuracy computed from
    each file equals the accuracy in the result CSV (tolerance 1e-6); otherwise the problem is printed
    and no figure is drawn. Each run's matrix is row-normalized; the figure is the mean over all
    subject x seed runs (equal weight per run, which equals averaging seeds within a subject and then
    subjects, because every subject has the same number of seeds).
    """
    pred_dir = results_dir / 'predictions'
    for key, pattern, k, fig_name, title in PRED_SPECS:
        expected = [(s, d) for s in subjects for d in seeds]
        found, missing = {}, []
        for s, d in expected:
            path = pred_dir / pattern.format(subject=s, seed=d)
            if path.exists():
                found[(s, d)] = path
            else:
                missing.append(path.name)
        print(f"  {fig_name}: {len(found)}/{len(expected)} prediction files found in {pred_dir}")
        if missing:
            shown = ', '.join(missing[:12]) + (f", ... ({len(missing) - 12} more)" if len(missing) > 12 else '')
            print(f"    MISSING, figure not drawn: {shown}")
            continue
        mats, accs = [], {}
        for (s, d), path in found.items():
            with np.load(path, allow_pickle=False) as z:
                y_true, y_pred = z['y_true'], z['y_pred']
            if y_true.shape != y_pred.shape or y_true.size == 0:
                print(f"    PROBLEM: {path.name} has inconsistent y_true / y_pred shapes; figure not drawn")
                mats = []
                break
            mats.append(row_normalize(confusion_counts(y_true, y_pred)))
            accs[(s, d)] = float(np.mean(y_true == y_pred))
        if not mats:
            continue
        sub = runs[runs['key'] == key]
        if k is not None:
            sub = sub[sub['k'] == k]
        csv_acc = {(int(r.subject), int(r.seed)): float(r.accuracy) for r in sub.itertuples()}
        bad = [sd for sd in accs if sd not in csv_acc or abs(accs[sd] - csv_acc[sd]) > PRED_TOL]
        if bad:
            print(f"    MISMATCH between prediction files and the CSV for (subject, seed) {bad[:10]}; "
                  f"figure not drawn")
            continue
        cm = np.nanmean(np.stack(mats), axis=0)
        plot_confusion(cm, len(mats), title, figures_dir / fig_name)
        recall = ', '.join(f"{LABEL_MAP[i]} {cm[i, i]:.2f}" for i in range(cm.shape[0]))
        print(f"    wrote {figures_dir / fig_name}; accuracies in the files match the CSV (max diff <= {PRED_TOL})")
        print(f"    per-class recall (diagonal): {recall}")


def display_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Printable copy of the summary table: integer k / train_trials, '-' where not applicable."""
    out = df.copy()
    for col in ('k', 'train_trials'):
        out[col] = out[col].map(lambda v: '-' if pd.isna(v) else str(int(v)))
    out['n_subjects'] = out['n_subjects'].astype(int)
    out['condition'] = out['condition'].map(lambda c: LABEL.get(c, c))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description='Analysis of Conditions A-D from the saved CSV files')
    parser.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2], help='Seeds to use (default 0 1 2)')
    parser.add_argument('--ks', type=int, nargs='+', default=[8, 16, 32, 64])
    parser.add_argument('--subjects', type=int, nargs='+', default=list(range(1, 10)))
    parser.add_argument('--table_k', type=int, default=32, help='k for the per-subject and negative-transfer tables')
    parser.add_argument('--c_norm_primary', choices=['source', 'target'], default='source',
                        help="Which Condition C normalization is 'C' in the figures, the stats tests and the "
                             "negative-transfer table (default source = the --c_norm default)")
    parser.add_argument('--alpha', type=float, default=0.05)
    parser.add_argument('--results_dir', type=str, default=str(RESULTS_DIR))
    parser.add_argument('--figures_dir', type=str, default=str(FIGURES_DIR))
    args = parser.parse_args()
    results_dir, figures_dir = Path(args.results_dir), Path(args.figures_dir)
    primary, subjects, ks = args.c_norm_primary, args.subjects, args.ks

    runs, n_excluded, n_dupes = load_runs(results_dir, args.seeds)
    if runs.empty:
        sys.exit("No result rows found for the requested seeds. Nothing was written.")
    baseline = load_baseline(results_dir)
    print(f"Using seeds {args.seeds}, subjects {subjects}, k {ks}; 'C' in figures/tests = {primary} normalization")

    # g. integrity check first, so any gap is visible before the numbers
    line, missing = integrity_check(runs, args.seeds, ks, subjects, n_excluded, n_dupes)
    print("\n" + line)
    if len(missing):
        print("Missing (condition, subject, seed, k), first 20:")
        print(missing.head(20).to_string(index=False))

    # a. summary table
    summary = build_summary(runs, baseline, ks, subjects)
    shown = display_summary(summary)
    print("\n" + "=" * 78)
    print("SUMMARY: test accuracy on target session E (seed-average per subject, then mean/std ACROSS subjects)")
    print("=" * 78)
    print(shown.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    num, txt = per_subject_table(runs, baseline, subjects, args.table_k)
    print(f"\nPer-subject accuracy at k={args.table_k} (A, B and CSP+LDA do not depend on k; ± = std across seeds):")
    print(txt.to_string())

    # e. statistics
    stats, stats_msg = build_stats(runs, subjects, ks, primary, args.alpha)
    min_p = 2.0 / 2 ** len(subjects)
    main_note = (
        f"MAIN COMPARISONS (both at k={MAIN_K}): C_{primary} vs D_long and C_{primary} vs B. Every other test in "
        f"stats.csv (other k, C vs D, C vs C_frozen, C_source vs C_target) is EXPLORATORY. These two were named "
        f"after the first summary output had been seen, so this marks emphasis and is not a pre-registration. "
        f"For the two main tests, p_bonferroni_main_family multiplies p by 2 (threshold {args.alpha}/2 = "
        f"{args.alpha / 2:.4f}; the smallest attainable p with n={len(subjects)} is {min_p:.4f}, so a corrected "
        f"result is possible). The exploratory rows make no multiplicity claim beyond the p_bonferroni column "
        f"(family of {int(stats['p_value'].notna().sum())} tests).")
    print("\n" + "=" * 78)
    print("PAIRED WILCOXON TESTS (see stats.csv for every column)")
    print("=" * 78)
    print(stats_msg)
    print(main_note)
    print(stats[['k', 'comparison', 'role', 'n', 'mean_diff', 'p_value', 'p_bonferroni', 'note']].to_string(
        index=False, float_format=lambda v: f"{v:.4f}", max_colwidth=40))

    # f. negative transfer
    neg = negative_transfer_table(runs, subjects, args.table_k, primary)
    print(f"\nNEGATIVE TRANSFER at k={args.table_k} (C = {primary} norm; negative = C is lower):")
    print(neg.to_string(index=False, float_format=lambda v: f"{v:+.4f}" if abs(v) < 1 else f"{v:.4f}"))
    n_hurt = int((neg['C_minus_B'] < 0).sum())
    print(f"Subjects where C is below zero-shot B at k={args.table_k}: {n_hurt} of {len(neg)}; "
          f"below within-subject A: {int((neg['C_minus_A'] < 0).sum())} of {len(neg)}")

    # write files
    print("\nWriting derived files:")
    write_file(results_dir / 'summary_table.csv', lambda q: summary.to_csv(q, index=False))
    md = [f"# Summary table (seeds {args.seeds}, n={len(subjects)} subjects)", "",
          "Test accuracy on target session E. Each subject's accuracy is first averaged over seeds; mean and "
          "std are then taken across subjects (std excludes seed-to-seed spread, shown as mean_seed_std). "
          "For A and B, k is not defined and train_trials is the median training-set size.", "",
          md_table(shown), "", f"## Per-subject accuracy at k={args.table_k}", "",
          "A, B and CSP+LDA do not depend on k. ± is the std across seeds.", "",
          md_table(txt.reset_index().rename(columns={'index': 'subject'})), "",
          f"## Negative transfer at k={args.table_k} (C = {primary} norm)", "", md_table(neg), "",
          "## Statistics", "", stats_msg, "", main_note, "", md_table(stats[['k', 'comparison', 'role', 'n', 'mean_diff', 'p_value',
                                                           'p_bonferroni', 'min_possible_p_exact']]), "",
          "## Integrity", "", line, ""]
    write_file(results_dir / 'summary_table.md', lambda q: q.write_text('\n'.join(md), encoding='utf-8'))
    write_file(results_dir / f'per_subject_k{args.table_k}.csv', lambda q: num.to_csv(q))
    write_file(results_dir / 'stats.csv', lambda q: stats.to_csv(q, index=False))
    write_file(results_dir / f'negative_transfer_k{args.table_k}.csv', lambda q: neg.to_csv(q, index=False))
    write_file(results_dir / 'missing_runs.csv', lambda q: missing.to_csv(q, index=False))

    # b, c. figures
    print("Writing figures:")
    plot_accuracy_vs_k(runs, ks, subjects, primary, figures_dir / 'accuracy_vs_k.png')
    print(f"  wrote {figures_dir / 'accuracy_vs_k.png'}")
    plot_per_subject_bars(num, primary, args.table_k, figures_dir / 'per_subject_bars.png')
    print(f"  wrote {figures_dir / 'per_subject_bars.png'}")

    # d. confusion matrices need predictions that are not in the CSVs
    print("\nConfusion matrices from the saved predictions (results/predictions/):")
    confusion_figures(runs, subjects, args.seeds, results_dir, figures_dir)


if __name__ == '__main__':
    main()
