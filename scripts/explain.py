"""
Explainability extension (exploratory): which EEG channels do the Condition B and Condition C models use?

For every target subject and seed (default 1-9 and 0 1 2):
  B = the saved pretraining checkpoint (with its stored normalization statistics)
  C = the source-norm model fine-tuned on k=32 trials, rebuilt with the same code path as run_condition_c.py
Each model's session E accuracy is recomputed and compared with results/condition_B.csv / condition_C.csv
(tolerance 1e-6). A model that does not reproduce its CSV accuracy is reported as MISMATCH and skipped.

Then, on the session E trials of the target that the model classified correctly:
  * gradient x input of the predicted-class logit w.r.t. the normalized input (plain PyTorch autograd)
  * mean |attribution| per channel (overall and per true class), normalized to sum to 1 per run
  * temporal profile over the 0.5-2.5 s window
  * ablation sanity check: zero the 5 most important channels vs 5 random channels (10 draws, fixed seed)
Nothing is trained or tuned with these results; the result CSVs of Conditions A-D are only read.

Outputs (new files; the script refuses to overwrite existing ones unless --overwrite is given):
  results/explain_channel_importance.csv  condition, subject, seed, class, channel, importance, n_trials
  results/explain_temporal.csv            condition, subject, seed, time_s, relative_importance (source of the figure)
  results/explain_summary.csv             sensorimotor share per subject, B vs C, paired Wilcoxon (n=9, exploratory)
  results/explain_sanity.csv              top-5 vs random-5 ablation per run
  figures/channel_importance_B_vs_C.png, topomap_B_vs_C.png, channel_importance_by_subject.png (C),
  channel_importance_by_subject_B.png, temporal_importance_B_vs_C.png
With --smoke_test every output name gets the suffix _smoke.
"""
import argparse
import sys
import time
import warnings
from pathlib import Path

import matplotlib
matplotlib.use('Agg')  # non-interactive backend
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy.stats import wilcoxon

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.attribution import (
    CLASS_NAMES, EXPLAIN_K, EXPLAIN_SEED, N_CHANNELS, SENSORIMOTOR, ablation_test, channel_importance,
    gradient_x_input, load_model_B, model_fingerprint, rebuild_model_C, sensorimotor_share, session_e_inputs,
    temporal_profile,
)
from src.config import CHECKPOINTS_DIR, FIGURES_DIR, RESULTS_DIR
from src.data import CHANNELS, SFREQ, TMIN, load_subject
from src.finetune import checkpoint_path
from src.train import evaluate

TOL = 1e-6                       # recomputed accuracy must equal the CSV value within this tolerance
COND_ID = {'B': 0, 'C': 1}       # part of the seed of the random-channel draws
COND_LABEL = {'B': 'B (zero-shot LOSO)', 'C': f'C (source norm, k={EXPLAIN_K})'}


def output_paths(suffix: str, results_dir: Path, figures_dir: Path) -> dict:
    """All files this script writes (suffix is '_smoke' for the smoke test)."""
    return {
        'channel_csv': results_dir / f'explain_channel_importance{suffix}.csv',
        'temporal_csv': results_dir / f'explain_temporal{suffix}.csv',
        'summary_csv': results_dir / f'explain_summary{suffix}.csv',
        'sanity_csv': results_dir / f'explain_sanity{suffix}.csv',
        'fig_bars': figures_dir / f'channel_importance_B_vs_C{suffix}.png',
        'fig_topo': figures_dir / f'topomap_B_vs_C{suffix}.png',
        'fig_heat_C': figures_dir / f'channel_importance_by_subject{suffix}.png',
        'fig_heat_B': figures_dir / f'channel_importance_by_subject_B{suffix}.png',
        'fig_temporal': figures_dir / f'temporal_importance_B_vs_C{suffix}.png',
    }


def read_result_csv(path: Path) -> pd.DataFrame | None:
    """Read a result CSV (read only); None if it does not exist."""
    return pd.read_csv(path) if path.exists() else None


def csv_accuracy(df: pd.DataFrame | None, cond: str, subject: int, seed: int) -> float | None:
    """Accuracy of the single matching row in condition_B.csv / condition_C.csv (C: source norm, k=32)."""
    if df is None:
        return None
    m = (df['subject'] == subject) & (df['seed'] == seed) & (df['condition'] == cond)
    if cond == 'C':
        m &= (df['k'] == EXPLAIN_K) & (df['norm'] == 'source')
    sub = df[m]
    return float(sub['accuracy'].iloc[0]) if len(sub) == 1 else None


def explain_run(cond: str, subject: int, seed: int, subject_data: dict, device: str, csv_acc: float,
                n_random: int, n_drop: int) -> dict | None:
    """
    Build the model, check it against the CSV, attribute, and run the ablation check for one (condition, subject, seed).
    Returns None (after printing why) if the rebuilt model does not reproduce its CSV accuracy.
    """
    t0 = time.time()
    if cond == 'B':
        model, stats = load_model_B(subject, seed)
        data_c = None
    else:
        model, stats, data_c = rebuild_model_C(subject, seed, subject_data, device=device)
    # The model is final from here on: everything below only reads it.
    inp = session_e_inputs(subject, subject_data, stats)
    if data_c is not None and not np.array_equal(inp['X_norm'], data_c['X_test_norm']):
        raise RuntimeError("session E inputs differ from the ones used for the C accuracy in run_condition_c.py")
    acc, _ = evaluate(model, inp['X_norm'], inp['y'], device)
    head = f"  [{cond}] subject {subject}, seed {seed}: recomputed_acc={acc:.6f}, csv_acc={csv_acc:.6f}"
    if abs(acc - csv_acc) > TOL:
        print(head + "  MISMATCH, run skipped (this model does not reproduce its CSV result)")
        return None

    fp_before = model_fingerprint(model)
    attr, pred = gradient_x_input(model, inp['X_norm'], device)
    y = inp['y']
    importance = channel_importance(attr, y, pred)
    if 'all' not in importance:
        print(head + "  no correctly classified trial, run skipped")
        return None
    profile = temporal_profile(attr, y, pred)
    rng = np.random.default_rng([EXPLAIN_SEED, subject, seed, COND_ID[cond]])
    sanity = ablation_test(model, inp['X_norm'], y, importance['all'][0], device, rng, n_random, n_drop)
    if abs(sanity['base_acc'] - acc) > 1e-9:
        raise RuntimeError("ablation baseline accuracy differs from the evaluated accuracy")
    if model_fingerprint(model) != fp_before:
        raise RuntimeError("the model changed during attribution or ablation")

    vec = importance['all'][0]
    top_names = '+'.join(CHANNELS[i] for i in sanity['top_channels'])
    print(f"{head}  OK  n_correct={importance['all'][1]}/{len(y)}  sensorimotor_share={sensorimotor_share(vec):.3f}  "
          f"top5={top_names}  drop_top5={sanity['drop_top']:+.4f}  mean_drop_random5={sanity['mean_rand_drop']:+.4f}  "
          f"elapsed={time.time() - t0:.1f}s")
    return {'cond': cond, 'subject': subject, 'seed': seed, 'acc': acc, 'n_test': len(y),
            'importance': importance, 'profile': profile, 'sanity': sanity, 'top_names': top_names}


def compute_all(subjects: list[int], seeds: list[int], device: str, df_B, df_C, n_random: int, n_drop: int) -> list[dict]:
    """Run B and C for every subject and seed; skip (and say why) anything that is missing or does not reproduce."""
    runs = []
    for subject in subjects:
        print(f"\n{'=' * 60}\nTarget subject {subject}\n{'=' * 60}")
        subject_data = {subject: load_subject(subject)}
        for seed in seeds:
            for cond, df in (('B', df_B), ('C', df_C)):
                if not checkpoint_path(subject, seed, CHECKPOINTS_DIR).exists():
                    print(f"  [{cond}] subject {subject}, seed {seed}: checkpoint not found, skipped "
                          f"(no fallback to another seed)")
                    continue
                csv_acc = csv_accuracy(df, cond, subject, seed)
                if csv_acc is None:
                    print(f"  [{cond}] subject {subject}, seed {seed}: no single matching CSV row, skipped")
                    continue
                run = explain_run(cond, subject, seed, subject_data, device, csv_acc, n_random, n_drop)
                if run is not None:
                    runs.append(run)
    return runs


def build_tables(runs: list[dict]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Channel-importance, temporal and sanity tables (one row per value) from the accepted runs."""
    chan, temporal, sanity = [], [], []
    times = TMIN + np.arange(len(runs[0]['profile'])) / SFREQ if runs and runs[0]['profile'] is not None else None
    for r in runs:
        for key, (vec, n_trials) in r['importance'].items():
            name = 'all' if key == 'all' else CLASS_NAMES[key]
            for ch, v in zip(CHANNELS, vec):
                chan.append({'condition': r['cond'], 'subject': r['subject'], 'seed': r['seed'], 'class': name,
                             'channel': ch, 'importance': float(v), 'n_trials': n_trials})
        if r['profile'] is not None:
            for t, v in zip(times, r['profile']):
                temporal.append({'condition': r['cond'], 'subject': r['subject'], 'seed': r['seed'],
                                 'time_s': float(t), 'relative_importance': float(v)})
        s = r['sanity']
        sanity.append({'condition': r['cond'], 'subject': r['subject'], 'seed': r['seed'], 'n_test': r['n_test'],
                       'base_acc': s['base_acc'], 'top5_channels': r['top_names'], 'acc_top5': s['acc_top'],
                       'drop_top5': s['drop_top'], 'n_random_draws': len(s['rand_accs']),
                       'mean_acc_random5': s['mean_rand_acc'], 'mean_drop_random5': s['mean_rand_drop'],
                       'std_drop_random5': s['std_rand_drop']})
    return pd.DataFrame(chan), pd.DataFrame(temporal), pd.DataFrame(sanity)


def build_summary(chan_df: pd.DataFrame) -> tuple[pd.DataFrame, str]:
    """
    Sensorimotor share of the total importance per subject (mean over seeds) for B and C, and a paired two-sided
    Wilcoxon signed-rank test across subjects. Exploratory, low power.
    """
    sm = chan_df[(chan_df['class'] == 'all') & chan_df['channel'].isin(SENSORIMOTOR)]
    share = sm.groupby(['condition', 'subject', 'seed'])['importance'].sum().reset_index()
    per_subject = share.groupby(['condition', 'subject'])['importance'].mean().unstack('condition')
    n_seeds = share.groupby(['condition', 'subject']).size().unstack('condition')
    uniform = len(SENSORIMOTOR) / N_CHANNELS
    rows = []
    for subject, r in per_subject.iterrows():
        b, c = r.get('B', np.nan), r.get('C', np.nan)
        rows.append({'row_type': 'subject', 'subject': subject, 'share_B': b, 'share_C': c,
                     'diff_C_minus_B': c - b, 'n_seeds_B': n_seeds.get('B', pd.Series()).get(subject, 0),
                     'n_seeds_C': n_seeds.get('C', pd.Series()).get(subject, 0),
                     'expected_share_if_uniform': uniform})
    paired = per_subject.dropna(subset=[c for c in ('B', 'C') if c in per_subject.columns])
    msg = ''
    if {'B', 'C'} <= set(per_subject.columns) and len(paired) >= 2:
        d = (paired['C'] - paired['B']).to_numpy()
        n = len(d)
        n_nz = int((d != 0).sum())
        min_p = 2.0 / 2 ** n_nz if n_nz else float('nan')
        stat = p = float('nan')
        note = ''
        if n_nz:
            res = wilcoxon(paired['C'].to_numpy(), paired['B'].to_numpy(), alternative='two-sided')
            stat, p = float(res.statistic), float(res.pvalue)
        else:
            note = 'all differences are zero'
        rows.append({'row_type': 'mean', 'share_B': float(paired['B'].mean()), 'share_C': float(paired['C'].mean()),
                     'diff_C_minus_B': float(d.mean()), 'expected_share_if_uniform': uniform})
        rows.append({'row_type': 'wilcoxon', 'diff_C_minus_B': float(d.mean()), 'n_subjects': n,
                     'n_positive': int((d > 0).sum()), 'n_negative': int((d < 0).sum()), 'statistic': stat,
                     'p_value': p, 'min_possible_p': min_p, 'expected_share_if_uniform': uniform,
                     'note': (note + ' ' if note else '') + 'exploratory; low power; uncorrected p-value'})
        msg = (f"Sensorimotor share (11 of 22 channels; 0.5 would be a uniform spread): B {paired['B'].mean():.3f}, "
               f"C {paired['C'].mean():.3f}, mean difference C-B {d.mean():+.3f} over n={n} subjects "
               f"({int((d > 0).sum())} up, {int((d < 0).sum())} down). Paired Wilcoxon signed-rank, two-sided: "
               f"p={p:.4f} (statistic {stat:.1f}). The smallest attainable p with {n_nz} non-zero differences is "
               f"{min_p:.4f}; with n=9 the test has low power. This is exploratory: one test, uncorrected, "
               f"on a quantity chosen by hand.")
    else:
        msg = "Not enough subjects with both B and C runs for a paired test (need at least 2)."
    return pd.DataFrame(rows), msg


def print_sanity(sanity_df: pd.DataFrame) -> None:
    """Mean accuracy drop for top-5 vs random-5 channels per condition, with a WARNING if top-5 does not hurt more."""
    print("\nABLATION SANITY CHECK: accuracy drop on session E when 5 channels are set to 0 (same model, no retraining)")
    for cond in ('B', 'C'):
        s = sanity_df[sanity_df['condition'] == cond]
        if s.empty:
            continue
        top, rnd = s['drop_top5'].mean(), s['mean_drop_random5'].mean()
        more = int((s['drop_top5'] > s['mean_drop_random5']).sum())
        print(f"  {COND_LABEL[cond]}: runs={len(s)}  mean drop top-5 = {top:+.4f}  mean drop random-5 = {rnd:+.4f}  "
              f"(top-5 drop larger in {more} of {len(s)} runs)")
        if not top > rnd:
            print(f"  WARNING: for {COND_LABEL[cond]} zeroing the top-5 channels did not hurt more than random "
                  f"channels. The importance ranking is not supported by this check; do not interpret the maps.")


# ----------------------------------------------------------------------------------------------
# Tables used by the figures
# ----------------------------------------------------------------------------------------------
def run_matrix(chan_df: pd.DataFrame, cond: str) -> pd.DataFrame:
    """Overall ('all') importance, one row per (subject, seed) run and one column per channel."""
    sub = chan_df[(chan_df['condition'] == cond) & (chan_df['class'] == 'all')]
    return sub.pivot_table(index=['subject', 'seed'], columns='channel', values='importance').reindex(columns=CHANNELS)


def subject_matrix(chan_df: pd.DataFrame, cond: str) -> pd.DataFrame:
    """Importance per subject (mean over that subject's seeds) and channel."""
    return run_matrix(chan_df, cond).groupby(level='subject').mean()


def mean_vector(chan_df: pd.DataFrame, cond: str) -> np.ndarray | None:
    """Mean importance over subjects and seeds (mean of the per-subject seed means), or None if there is no run."""
    sm = subject_matrix(chan_df, cond)
    return None if sm.empty else sm.mean(axis=0).to_numpy()


# ----------------------------------------------------------------------------------------------
# Figures
# ----------------------------------------------------------------------------------------------
def style_channel_ticks(ax, rotation: int = 60) -> None:
    """Channel names on the x axis; sensorimotor channels in bold red."""
    ax.set_xticks(range(N_CHANNELS))
    ax.set_xticklabels(CHANNELS, rotation=rotation, ha='right' if rotation else 'center')
    for lab in ax.get_xticklabels():
        if lab.get_text() in SENSORIMOTOR:
            lab.set_fontweight('bold')
            lab.set_color('firebrick')


def plot_channel_bars(chan_df: pd.DataFrame, path: Path) -> None:
    """22-channel bar chart, B and C side by side. Bars = mean over subjects and seeds; error bars = std across subjects."""
    fig, ax = plt.subplots(figsize=(13, 5))
    x, w = np.arange(N_CHANNELS), 0.4
    for i, cond in enumerate(('B', 'C')):
        sm = subject_matrix(chan_df, cond)
        if sm.empty:
            continue
        err = sm.std(axis=0, ddof=1).to_numpy() if len(sm) > 1 else None
        ax.bar(x + (i - 0.5) * w, sm.mean(axis=0).to_numpy(), w, yerr=err, capsize=2,
               label=f"{COND_LABEL[cond]}, {len(sm)} subjects", color=('tab:green', 'tab:blue')[i], alpha=0.85)
    ax.axhline(1 / N_CHANNELS, color='gray', linestyle=':', label='uniform (1/22)')
    style_channel_ticks(ax)
    ax.set_ylabel('Importance (22 channels sum to 1)')
    ax.set_title('Gradient x input channel importance, correctly classified session E trials\n'
                 'mean over subjects and seeds, error bars = std across subjects; bold red = sensorimotor group')
    ax.grid(True, axis='y', alpha=0.3)
    ax.legend()
    plt.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(path, dpi=150)
    plt.close(fig)


def plot_subject_heatmap(chan_df: pd.DataFrame, cond: str, path: Path) -> bool:
    """Heat map subject x channel for one condition (mean over seeds). False if there is no data."""
    sm = subject_matrix(chan_df, cond)
    if sm.empty:
        return False
    fig, ax = plt.subplots(figsize=(13, 0.55 * len(sm) + 2.8))
    im = ax.imshow(sm.to_numpy(), aspect='auto', cmap='viridis', vmin=0)
    style_channel_ticks(ax)
    ax.set_yticks(range(len(sm)))
    ax.set_yticklabels([f"S{s}" for s in sm.index])
    ax.set_title(f"Channel importance per subject, {COND_LABEL[cond]} (mean over seeds; each row sums to 1)")
    fig.colorbar(im, ax=ax, label='importance')
    plt.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(path, dpi=150)
    plt.close(fig)
    return True


def make_info():
    """MNE Info for the 22 channels with the standard 10-05 montage; montage deprecation warnings are suppressed."""
    import mne
    mne.set_log_level('ERROR')
    info = mne.create_info(list(CHANNELS), SFREQ, ch_types='eeg')
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')   # 'standard_1005' is a deprecated alias in mne 1.13.2; the channels are the same
        montage = mne.channels.make_standard_montage('standard_1005')
        info.set_montage(montage, on_missing='raise')   # raises if a channel name is not in the montage
    return info


def plot_topomaps(chan_df: pd.DataFrame, path: Path) -> bool:
    """Scalp maps of the mean importance for B and C on a shared color scale. False if there is no data."""
    from mne.viz import plot_topomap
    vectors = {c: mean_vector(chan_df, c) for c in ('B', 'C')}
    vectors = {c: v for c, v in vectors.items() if v is not None}
    if not vectors:
        return False
    info = make_info()
    vmax = max(float(v.max()) for v in vectors.values())
    fig, axes = plt.subplots(1, len(vectors), figsize=(4.6 * len(vectors) + 1.2, 4.6))
    axes = np.atleast_1d(axes)
    im = None
    for ax, (cond, vec) in zip(axes, vectors.items()):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            res = plot_topomap(vec, info, axes=ax, show=False, cmap='Reds', vlim=(0, vmax), sensors=True)
        im = res[0] if isinstance(res, tuple) else res
        ax.set_title(COND_LABEL[cond], fontsize=10)
    fig.colorbar(im, ax=list(axes), shrink=0.75, label='importance (22 channels sum to 1)')
    fig.suptitle('Mean channel importance (gradient x input), same color scale for both models', fontsize=10)
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    return True


def plot_temporal(temporal_df: pd.DataFrame, path: Path) -> bool:
    """Temporal importance profile over the 0.5-2.5 s window: mean across subjects, band = std across subjects."""
    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    drawn = False
    for cond, color in (('B', 'tab:green'), ('C', 'tab:blue')):
        sub = temporal_df[temporal_df['condition'] == cond]
        if sub.empty:
            continue
        per_subject = sub.groupby(['subject', 'time_s'])['relative_importance'].mean().unstack('time_s')
        t, m = per_subject.columns.to_numpy(float), per_subject.mean(axis=0).to_numpy()
        ax.plot(t, m, color=color, label=f"{COND_LABEL[cond]}, {len(per_subject)} subjects")
        if len(per_subject) > 1:
            s = per_subject.std(axis=0, ddof=1).to_numpy()
            ax.fill_between(t, m - s, m + s, color=color, alpha=0.18)
        drawn = True
    if not drawn:
        plt.close(fig)
        return False
    ax.axhline(1.0, color='gray', linestyle=':', label='average importance (1.0)')
    ax.set_xlabel('Time after cue (s), window 0.5-2.5 s')
    ax.set_ylabel('Relative importance (mean |gradient x input| / its mean over time)')
    ax.set_title('Temporal importance profile, correctly classified session E trials\n'
                 'band = std across subjects (seed means)')
    ax.grid(True, alpha=0.3)
    ax.legend()
    plt.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(path, dpi=150)
    plt.close(fig)
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description='Explainability extension: gradient x input channel importance, B vs C')
    parser.add_argument('--subjects', type=int, nargs='+', default=list(range(1, 10)))
    parser.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2])
    parser.add_argument('--n_random', type=int, default=10, help='random channel sets in the ablation check (default 10)')
    parser.add_argument('--n_drop', type=int, default=5, help='channels zeroed in the ablation check (default 5)')
    parser.add_argument('--smoke_test', action='store_true',
                        help='One subject (--smoke_subject), seed 0; every output file gets the suffix _smoke')
    parser.add_argument('--smoke_subject', type=int, default=3, help='Subject used by --smoke_test (default 3)')
    parser.add_argument('--overwrite', action='store_true', help='Allow overwriting existing explain output files')
    args = parser.parse_args()
    if args.smoke_test:
        args.subjects, args.seeds = [args.smoke_subject], [0]
    if any(s not in range(1, 10) for s in args.subjects):
        parser.error('subjects must be in 1-9')

    suffix = '_smoke' if args.smoke_test else ''
    paths = output_paths(suffix, RESULTS_DIR, FIGURES_DIR)
    existing = [str(q) for q in paths.values() if q.exists()]
    if existing and not args.overwrite:
        sys.exit("These output files already exist and were not overwritten (use --overwrite to replace them):\n  "
                 + "\n  ".join(existing))
    df_B, df_C = read_result_csv(RESULTS_DIR / 'condition_B.csv'), read_result_csv(RESULTS_DIR / 'condition_C.csv')
    if df_B is None or df_C is None:
        sys.exit("results/condition_B.csv and results/condition_C.csv are needed to check each model. Nothing was run.")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}; subjects {args.subjects}, seeds {args.seeds}; C = source norm, k={EXPLAIN_K}")
    print("Exploratory analysis: gradient x input is approximate and does not prove causality. "
          "Nothing is trained or tuned with these results.")
    t_start = time.time()
    runs = compute_all(args.subjects, args.seeds, device, df_B, df_C, args.n_random, args.n_drop)
    if not runs:
        sys.exit("No run was accepted (all missing or MISMATCH). Nothing was written.")
    expected = len(args.subjects) * len(args.seeds)
    for cond in ('B', 'C'):
        n = sum(1 for r in runs if r['cond'] == cond)
        print(f"\n{COND_LABEL[cond]}: {n} of {expected} runs accepted" + ("" if n == expected else "  (some were skipped, see above)"))

    chan_df, temporal_df, sanity_df = build_tables(runs)
    summary_df, summary_msg = build_summary(chan_df)

    print("\nSENSORIMOTOR SHARE of total channel importance per subject (mean over seeds; uniform spread would be 0.5)")
    cols = ['subject', 'share_B', 'share_C', 'diff_C_minus_B', 'n_seeds_B', 'n_seeds_C']
    print(summary_df[summary_df['row_type'] == 'subject'][cols].to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(summary_msg)
    for cond in ('B', 'C'):
        v = mean_vector(chan_df, cond)
        if v is not None:
            order = np.argsort(-v)[:5]
            print(f"Top 5 channels by mean importance, {COND_LABEL[cond]}: "
                  + ", ".join(f"{CHANNELS[i]} {v[i]:.3f}" for i in order))
    print_sanity(sanity_df)

    print("\nWriting files:")
    chan_df.to_csv(paths['channel_csv'], index=False)
    temporal_df.to_csv(paths['temporal_csv'], index=False)
    summary_df.to_csv(paths['summary_csv'], index=False)
    sanity_df.to_csv(paths['sanity_csv'], index=False)
    for key in ('channel_csv', 'temporal_csv', 'summary_csv', 'sanity_csv'):
        print(f"  wrote {paths[key]}")
    plot_channel_bars(chan_df, paths['fig_bars'])
    print(f"  wrote {paths['fig_bars']}")
    if plot_topomaps(chan_df, paths['fig_topo']):
        print(f"  wrote {paths['fig_topo']}")
    for cond, key in (('C', 'fig_heat_C'), ('B', 'fig_heat_B')):
        if plot_subject_heatmap(chan_df, cond, paths[key]):
            print(f"  wrote {paths[key]}")
    if plot_temporal(temporal_df, paths['fig_temporal']):
        print(f"  wrote {paths['fig_temporal']}")
    print(f"\nTotal runtime {time.time() - t_start:.1f}s. These results are exploratory (n=9 subjects, one dataset, "
          f"approximate attribution method).")


if __name__ == '__main__':
    main()
