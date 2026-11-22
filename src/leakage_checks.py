"""
Leakage checks shared by tests/test_no_leakage.py and scripts/sanity_checks.py.

Each check returns a CheckResult (name, passed, detail). Trials are compared by hashing
the raw trial array, so a leak is found even if the index bookkeeping is wrong.

Condition B uses the real split code (src/loso.py).
Condition A: scripts/run_condition_a.py builds its split inline, so build_condition_a_split()
below MIRRORS it (train_test_split, test_size=0.2, stratify=y, random_state=seed on
session T). If the split in run_condition_a.py is ever changed, change this mirror too.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Callable

import numpy as np
import torch
from sklearn.model_selection import train_test_split

from .config import CHECKPOINTS_DIR
from .data import apply_normalization, fit_normalization_stats
from .finetune import CONDITIONS as FT_CONDITIONS
from .finetune import build_finetune_split, checkpoint_path, prepare_run_data
from .loso import build_loso_split

N_CLASSES = 4


@dataclass
class CheckResult:
    """Outcome of one leakage check."""
    name: str
    passed: bool
    detail: str = ""
    skipped: bool = False   # True when a check could not run (reported as SKIP, never a failure)


def trial_hashes(X: np.ndarray) -> list[str]:
    """SHA-1 of every trial array (bytes of the contiguous float array)."""
    return [hashlib.sha1(np.ascontiguousarray(x).tobytes()).hexdigest() for x in X]


def count_overlap(X_a: np.ndarray, X_b: np.ndarray) -> int:
    """Number of distinct trials that appear (byte-identical) in both arrays."""
    return len(set(trial_hashes(X_a)) & set(trial_hashes(X_b)))


def class_counts(y: np.ndarray) -> list[int]:
    """Trials per class 0..3."""
    return np.bincount(y, minlength=N_CLASSES).tolist()


def build_condition_a_split(
    target: int, seed: int, subject_data: dict, val_fraction: float = 0.2
) -> dict:
    """Mirror of the Condition A split: session T -> 80/20 stratified train/val, test = session E."""
    d = subject_data[target]
    is_t, is_e = d['session'] == 'T', d['session'] == 'E'
    X_pool, y_pool = d['X'][is_t], d['y'][is_t]

    idx = np.arange(len(y_pool))
    train_idx, val_idx = train_test_split(
        idx, test_size=val_fraction, stratify=y_pool, random_state=seed
    )
    X_train, y_train = X_pool[train_idx], y_pool[train_idx]
    stats = fit_normalization_stats(X_train)
    return {
        'target': target,
        'seed': seed,
        'n_pool': len(y_pool),
        'train_idx': train_idx,
        'val_idx': val_idx,
        'X_train': X_train,
        'y_train': y_train,
        'X_val': X_pool[val_idx],
        'y_val': y_pool[val_idx],
        'X_test': d['X'][is_e],
        'y_test': d['y'][is_e],
        'stats': stats,
        'train_subject': np.full(len(train_idx), target),
        'val_subject': np.full(len(val_idx), target),
        'train_session': np.full(len(train_idx), 'T'),
        'val_session': np.full(len(val_idx), 'T'),
        'test_subject': target,
        'test_session': 'E',
    }


def _common_checks(
    tag: str, split: dict, target: int, subject_data: dict,
    val_fraction: float, tol: float, other_subjects_only: bool,
) -> list[CheckResult]:
    """Checks 1-4 and 6 for one split (tag is 'A' or 'B')."""
    out: list[CheckResult] = []
    h_train = set(trial_hashes(split['X_train']))
    h_val = set(trial_hashes(split['X_val']))
    h_test = trial_hashes(split['X_test'])
    d = subject_data[target]
    h_target_all = set(trial_hashes(d['X']))                       # sessions T and E
    h_target_e = set(trial_hashes(d['X'][d['session'] == 'E']))

    # (1) subject-level separation
    if other_subjects_only:
        n_subj = int(np.sum(split['train_subject'] == target) + np.sum(split['val_subject'] == target))
        n_hash = len(h_target_all & (h_train | h_val))
        out.append(CheckResult(
            f"{tag}1 no trial of subject {target} in train/val", n_subj == 0 and n_hash == 0,
            f"{n_subj} train/val trials tagged as subject {target}; "
            f"{n_hash} of the target's {len(h_target_all)} trials (T and E) found in train/val by hash"))
    else:
        ok = (np.all(split['train_session'] == 'T') and np.all(split['val_session'] == 'T')
              and np.all(split['train_subject'] == target) and np.all(split['val_subject'] == target))
        out.append(CheckResult(
            f"{tag}1 train/val use only session T of subject {target}", bool(ok),
            f"train sessions={sorted(set(split['train_session'].tolist()))}, "
            f"val sessions={sorted(set(split['val_session'].tolist()))}"))

    # (2) test set (target, session E) is not in train/val and is exactly session E
    overlap = len(set(h_test) & (h_train | h_val))
    exact = set(h_test) == h_target_e and len(h_test) == len(h_target_e)
    out.append(CheckResult(
        f"{tag}2 test trials (subject {target}, session E) not in train/val",
        overlap == 0 and exact,
        f"{overlap} test trials found in train/val; test set equals target session E: {exact} "
        f"(n_test={len(h_test)})"))

    # (3) normalization stats come from the train part only
    ref = fit_normalization_stats(split['X_train'])
    same = (np.array_equal(split['stats']['mean'], ref['mean'])
            and np.array_equal(split['stats']['std'], ref['std']))
    X_all = np.concatenate([split['X_train'], split['X_val'], split['X_test']], axis=0)
    leaky = fit_normalization_stats(X_all)
    differs = not np.array_equal(split['stats']['mean'], leaky['mean'])
    del X_all
    out.append(CheckResult(
        f"{tag}3 normalization stats fit on train part only", bool(same and differs),
        f"stats equal fit(train): {same}; differ from fit(train+val+test): {differs}"))

    # (4) val disjoint from train, and together they cover the pool exactly once
    idx_overlap = len(set(split['train_idx'].tolist()) & set(split['val_idx'].tolist()))
    hash_overlap = len(h_train & h_val)
    covers = (len(split['train_idx']) + len(split['val_idx']) == split['n_pool']
              and len(set(split['train_idx'].tolist()) | set(split['val_idx'].tolist())) == split['n_pool'])
    out.append(CheckResult(
        f"{tag}4 validation trials disjoint from train trials",
        idx_overlap == 0 and hash_overlap == 0 and covers,
        f"index overlap={idx_overlap}, hash overlap={hash_overlap}, "
        f"train+val cover pool exactly once: {covers} (train={len(split['train_idx'])}, val={len(split['val_idx'])})"))

    # (6) class balance
    ct, cv, cs = class_counts(split['y_train']), class_counts(split['y_val']), class_counts(split['y_test'])
    present = min(ct) > 0 and min(cv) > 0 and min(cs) > 0
    dev = max(abs(v / (t + v) - val_fraction) for t, v in zip(ct, cv)) if present else float('nan')
    out.append(CheckResult(
        f"{tag}6 class balance", bool(present and dev <= tol),
        f"class counts [0,1,2,3]: train={ct} val={cv} test={cs}; "
        f"max |val fraction - {val_fraction}| = {dev:.4f} (tolerance {tol})"))
    return out


def check_condition_b(target: int, seed: int, subject_data: dict) -> list[CheckResult]:
    """Checks 1-4 and 6 for Condition B (LOSO)."""
    split = build_loso_split(target, seed, subject_data)
    return _common_checks('B', split, target, subject_data, 0.1, 0.01, other_subjects_only=True)


def check_condition_a(target: int, seed: int, subject_data: dict) -> list[CheckResult]:
    """Checks 1-4 and 6 for Condition A (within-subject, mirrored split)."""
    split = build_condition_a_split(target, seed, subject_data)
    return _common_checks('A', split, target, subject_data, 0.2, 0.02, other_subjects_only=False)


def check_split_determinism(
    tag: str, builder: Callable, target: int, seeds: list[int], subject_data: dict
) -> list[CheckResult]:
    """Check 5: same seed -> same split; different seeds -> different validation sets."""
    first = builder(target, seeds[0], subject_data)
    again = builder(target, seeds[0], subject_data)
    same = (np.array_equal(first['train_idx'], again['train_idx'])
            and np.array_equal(first['val_idx'], again['val_idx']))
    val_sets = {tuple(np.sort(first['val_idx']).tolist())}
    for s in seeds[1:]:
        val_sets.add(tuple(np.sort(builder(target, s, subject_data)['val_idx']).tolist()))
    different = len(val_sets) == len(seeds)
    return [
        CheckResult(f"{tag}5a same seed gives the same split (target {target}, seed {seeds[0]})",
                    bool(same), f"identical train/val indices on rebuild: {same}"),
        CheckResult(f"{tag}5b different seeds give different splits (target {target}, seeds {seeds})",
                    bool(different), f"{len(val_sets)} distinct validation sets from {len(seeds)} seeds"),
    ]


def check_overlap_detector(subject_data: dict) -> list[CheckResult]:
    """Self-test: the hash overlap detector must catch a deliberately injected leak."""
    t = min(subject_data)
    other = next(s for s in sorted(subject_data) if s != t)
    X_target = subject_data[t]['X']
    clean = subject_data[other]['X'][:50]
    leaky = np.concatenate([clean, X_target[:1]], axis=0)
    n_clean, n_leaky = count_overlap(clean, X_target), count_overlap(leaky, X_target)
    return [CheckResult(
        "S0 overlap detector catches an injected leak", n_clean == 0 and n_leaky == 1,
        f"clean overlap={n_clean} (expect 0), injected overlap={n_leaky} (expect 1)")]


# ----------------------------------------------------------------------------------------
# Conditions C and D (k-trial fine-tuning / from-scratch on the target subject)
# ----------------------------------------------------------------------------------------
def check_finetune(target: int, seed: int, k: int, subject_data: dict) -> list[CheckResult]:
    """
    CD1, CD2, CD5, CD6 for the k-trial subset of (target, seed, k).

    Uses condition 'D', whose normalization is always fit on the k trials (needs no checkpoint).
    The same k-trial path is used by C when --c_norm target. The source-norm path is covered by
    check_source_norm (CD8).
    """
    data = prepare_run_data('D', target, seed, k, subject_data, c_norm='target')
    d = subject_data[target]
    tag = f"[t={target} s={seed} k={k}]"
    h_ft = trial_hashes(data['X_ft'])
    h_test = trial_hashes(data['X_test'])
    h_t = set(trial_hashes(d['X'][d['session'] == 'T']))
    h_e = set(trial_hashes(d['X'][d['session'] == 'E']))
    out: list[CheckResult] = []

    # CD1: fine-tuning trials are from session T of subject t only (and distinct)
    only_t = (bool(np.all(data['ft_session'] == 'T')) and bool(np.all(data['ft_subject'] == target))
              and set(h_ft) <= h_t and len(set(h_ft)) == len(h_ft) == k)
    n_in_e = len(set(h_ft) & h_e)
    out.append(CheckResult(
        f"CD1 fine-tuning trials from session T of subject {target} only {tag}",
        bool(only_t and n_in_e == 0),
        f"sessions={sorted(set(data['ft_session'].tolist()))}, subjects={sorted(set(data['ft_subject'].tolist()))}, "
        f"all found in session T by hash: {set(h_ft) <= h_t}, {n_in_e} found in session E, "
        f"distinct trials={len(set(h_ft))} of k={k}"))

    # CD2: fine-tuning trials disjoint from test trials; test set is exactly session E
    overlap = len(set(h_ft) & set(h_test))
    exact = set(h_test) == h_e and len(h_test) == len(h_e)
    out.append(CheckResult(
        f"CD2 fine-tuning trials disjoint from test trials {tag}", overlap == 0 and exact,
        f"{overlap} fine-tuning trials found in the test set; test set equals session E: {exact} "
        f"(n_test={len(h_test)})"))

    # CD5: k-trial normalization stats come only from the k fine-tuning trials
    ref = fit_normalization_stats(data['X_ft'])
    same = (data['norm_mode'] == 'k_trials' and np.array_equal(data['norm_stats']['mean'], ref['mean'])
            and np.array_equal(data['norm_stats']['std'], ref['std']))
    applied = (np.array_equal(data['X_ft_norm'], apply_normalization(data['X_ft'], ref))
               and np.array_equal(data['X_test_norm'], apply_normalization(data['X_test'], ref)))
    leaky = fit_normalization_stats(np.concatenate([data['X_ft'], data['X_test']], axis=0))
    differs = not np.array_equal(data['norm_stats']['mean'], leaky['mean'])
    centered = float(np.abs(data['X_ft_norm'].mean(axis=(0, 2))).max()) < 1e-3
    out.append(CheckResult(
        f"CD5 k-trial normalization stats fit on the k fine-tuning trials only {tag}",
        bool(same and applied and differs and centered),
        f"applied stats equal fit(fine-tuning trials): {same}; normalized arrays equal apply(those stats): "
        f"{applied}; differ from fit(fine-tuning+test): {differs}; "
        f"normalized fine-tuning trials have per-channel mean ~0: {centered}"))

    # CD6: class balance
    ct, cs = class_counts(data['y_ft']), class_counts(data['y_test'])
    ok = all(c == k // 4 for c in ct) and min(cs) > 0
    out.append(CheckResult(
        f"CD6 class balance {tag}", bool(ok),
        f"class counts [0,1,2,3]: fine-tuning={ct} (expect {k // 4} each) test={cs}"))
    return out


def check_finetune_same_subset(target: int, seed: int, k: int, subject_data: dict) -> list[CheckResult]:
    """
    CD3: Conditions C, C_frozen and D receive the identical subset and test set.

    Compares the raw subset (indices, labels, trial arrays) and the raw test set, and, with
    k-trial normalization (c_norm='target', no checkpoint needed), also the normalized arrays.
    With c_norm='source' C intentionally differs from D in normalization only; CD8 covers that.
    All three go through prepare_run_data(), the function run_single() uses, so this checks
    the data path (it cannot see the training loop).
    """
    runs = {c: prepare_run_data(c, target, seed, k, subject_data, c_norm='target') for c in FT_CONDITIONS}
    ref = runs['C']
    notes, ok = [], True
    for c, r in runs.items():
        same = (np.array_equal(r['ft_idx'], ref['ft_idx']) and np.array_equal(r['y_ft'], ref['y_ft'])
                and np.array_equal(r['X_ft'], ref['X_ft']) and np.array_equal(r['X_test'], ref['X_test'])
                and np.array_equal(r['X_ft_norm'], ref['X_ft_norm'])
                and np.array_equal(r['X_test_norm'], ref['X_test_norm']))
        ok = ok and same
        notes.append(f"{c}: identical to C = {same}")
    return [CheckResult(f"CD3 C and D use the same subset [t={target} s={seed} k={k}]", ok,
                        "; ".join(notes) + f"; subset indices (first 8)={ref['ft_idx'][:8].tolist()}")]


def check_finetune_seed_difference(target: int, k: int, seeds: list[int], subject_data: dict) -> list[CheckResult]:
    """CD4: same seed gives the same subset; different seeds give different subsets."""
    first = build_finetune_split(target, seeds[0], k, subject_data)['ft_idx']
    again = build_finetune_split(target, seeds[0], k, subject_data)['ft_idx']
    subsets = {tuple(first.tolist())}
    for s in seeds[1:]:
        subsets.add(tuple(build_finetune_split(target, s, k, subject_data)['ft_idx'].tolist()))
    return [
        CheckResult(f"CD4a same seed gives the same subset [t={target} k={k} s={seeds[0]}]",
                    bool(np.array_equal(first, again)), f"identical on rebuild: {np.array_equal(first, again)}"),
        CheckResult(f"CD4b different seeds give different subsets [t={target} k={k} seeds={seeds}]",
                    len(subsets) == len(seeds), f"{len(subsets)} distinct subsets from {len(seeds)} seeds"),
    ]


def check_checkpoint_source(target: int, seed: int, subject_data: dict, ckpt_dir=None) -> list[CheckResult]:
    """
    CD7: the checkpoint loaded for (target, seed) was pretrained without the target subject.

    The checkpoints written by run_condition_b.py do NOT store an explicit source-subject list.
    They store target_subject, seed, k and the normalization stats of the pretraining train pool.
    Evidence used here: (a) target_subject/seed in the file match; (b) if a 'source_subjects'
    list is present it must exclude the target; (c) the stored normalization stats equal the
    stats recomputed from the Condition B train pool for (target, seed), which excludes the
    target, and differ from the stats of a pool that includes the target; (d) stored k equals
    the size of that pool. The weights themselves cannot be inspected for which data they saw.
    """
    path = checkpoint_path(target, seed) if ckpt_dir is None else checkpoint_path(target, seed, ckpt_dir)
    name = f"CD7 checkpoint for (t={target}, s={seed}) pretrained without subject {target}"
    if not path.exists():
        return [CheckResult(name, True, f"SKIPPED: {path} not found", skipped=True)]
    ckpt = torch.load(path, map_location='cpu', weights_only=True)

    meta_ok = ckpt.get('target_subject') == target and ckpt.get('seed') == seed
    list_ok, list_txt = True, "no source-subject list stored in this checkpoint"
    if 'source_subjects' in ckpt:
        srcs = sorted(int(s) for s in ckpt['source_subjects'])
        list_ok = target not in srcs and srcs == sorted(s for s in subject_data if s != target)
        list_txt = f"source_subjects={srcs}"

    split = build_loso_split(target, seed, subject_data)
    mean_ok = np.allclose(ckpt['norm_mean'].numpy(), split['stats']['mean'], rtol=1e-5, atol=1e-6)
    std_ok = np.allclose(ckpt['norm_std'].numpy(), split['stats']['std'], rtol=1e-5, atol=1e-6)
    with_target = fit_normalization_stats(np.concatenate([split['X_train'], subject_data[target]['X']], axis=0))
    sensitive = not np.allclose(ckpt['norm_mean'].numpy(), with_target['mean'], rtol=1e-5, atol=1e-6)
    k_ok = ckpt.get('k') == len(split['y_train'])

    passed = bool(meta_ok and list_ok and mean_ok and std_ok and sensitive and k_ok)
    return [CheckResult(name, passed,
        f"target_subject/seed match: {meta_ok}; {list_txt}; stored stats equal LOSO train-pool stats "
        f"(target excluded): {bool(mean_ok and std_ok)}; differ from stats of a pool including the target: "
        f"{sensitive}; stored k={ckpt.get('k')} vs pool {len(split['y_train'])}: {k_ok}")]


def check_source_norm(target: int, seed: int, ks: list[int], subject_data: dict, ckpt_dir=None) -> list[CheckResult]:
    """
    CD8: with --c_norm source, Conditions C and C_frozen apply exactly the statistics stored in the
    checkpoint, and those statistics contain no target-subject data.

    CD8a (once): the stored statistics equal the statistics recomputed from the Condition B
        source-train pool for (target, seed) (which excludes the target), and differ from the
        statistics of a pool that includes the target.
    CD8b (per k): the statistics applied by prepare_run_data() are bit-identical to the stored
        ones, the normalized fine-tuning and test arrays equal apply_normalization(raw, stored),
        the applied statistics differ from the k-trial statistics (so nothing was refit on target
        data), and Condition D still uses the k-trial statistics.
    CD8c (once, negative control): with c_norm='target' the applied statistics differ from the
        stored ones, which shows the equality test in CD8b can detect a mix-up.
    """
    ckpt_dir = CHECKPOINTS_DIR if ckpt_dir is None else ckpt_dir
    path = checkpoint_path(target, seed, ckpt_dir)
    if not path.exists():
        return [CheckResult(f"CD8 source-norm stats are the checkpoint's [t={target} s={seed}]", True,
                            f"SKIPPED: {path} not found", skipped=True)]
    ckpt = torch.load(path, map_location='cpu', weights_only=True)
    stored = {'mean': ckpt['norm_mean'].numpy(), 'std': ckpt['norm_std'].numpy()}
    out: list[CheckResult] = []

    # CD8a: the stored statistics contain no target data
    split = build_loso_split(target, seed, subject_data)
    pool_ok = (np.allclose(stored['mean'], split['stats']['mean'], rtol=1e-5, atol=1e-6)
               and np.allclose(stored['std'], split['stats']['std'], rtol=1e-5, atol=1e-6))
    with_target = fit_normalization_stats(np.concatenate([split['X_train'], subject_data[target]['X']], axis=0))
    excludes = not np.allclose(stored['mean'], with_target['mean'], rtol=1e-5, atol=1e-6)
    out.append(CheckResult(
        f"CD8a stored stats contain no target data [t={target} s={seed}]", bool(pool_ok and excludes),
        f"equal stats recomputed from the source-train pool excluding subject {target}: {bool(pool_ok)}; "
        f"differ from stats of a pool including subject {target}: {excludes}"))
    del split, with_target

    # CD8b: the applied statistics are exactly the stored ones
    for k in ks:
        c = prepare_run_data('C', target, seed, k, subject_data, c_norm='source', ckpt_dir=ckpt_dir)
        fz = prepare_run_data('C_frozen', target, seed, k, subject_data, c_norm='source', ckpt_dir=ckpt_dir)
        d = prepare_run_data('D', target, seed, k, subject_data, c_norm='source', ckpt_dir=ckpt_dir)
        ktr = fit_normalization_stats(c['X_ft'])
        exact = all(np.array_equal(r['norm_stats'][key], stored[key]) and r['norm_mode'] == 'checkpoint'
                    for r in (c, fz) for key in ('mean', 'std'))
        arrays = all(np.array_equal(r['X_ft_norm'], apply_normalization(r['X_ft'], stored))
                     and np.array_equal(r['X_test_norm'], apply_normalization(r['X_test'], stored))
                     for r in (c, fz))
        not_refit = not np.array_equal(c['norm_stats']['mean'], ktr['mean'])
        d_ok = (d['norm_mode'] == 'k_trials' and np.array_equal(d['norm_stats']['mean'], ktr['mean'])
                and np.array_equal(d['norm_stats']['std'], ktr['std']))
        out.append(CheckResult(
            f"CD8b C/C_frozen apply exactly the checkpoint's stats [t={target} s={seed} k={k}]",
            bool(exact and arrays and not_refit and d_ok),
            f"applied stats identical to stored: {exact}; normalized arrays equal apply(raw, stored): {arrays}; "
            f"applied stats differ from k-trial stats (not refit on target): {not_refit}; "
            f"D still uses k-trial stats: {d_ok}"))

    # CD8c: negative control
    tgt = prepare_run_data('C', target, seed, ks[0], subject_data, c_norm='target', ckpt_dir=ckpt_dir)
    caught = (not np.array_equal(tgt['norm_stats']['mean'], stored['mean'])) and tgt['norm_mode'] == 'k_trials'
    out.append(CheckResult(
        f"CD8c control: target-fit stats are distinguishable from the checkpoint's [t={target} s={seed}]",
        bool(caught), f"c_norm='target' stats differ from stored stats: {caught}"))
    return out


def check_dlong_same_subset(
    target: int, seed: int, k: int, subject_data: dict, ckpt_dir=None
) -> list[CheckResult]:
    """
    CD9: Condition D_long uses the identical k-trial subset (and test set) as Conditions D and C.

    D_long differs from D only in the number of training epochs, so its data must be identical.
    Compared with D (raw subset, test set, k-trial statistics and normalized arrays), with C using
    c_norm='target' (same comparison, since both refit on the k trials) and, if the checkpoint
    exists, with C using c_norm='source' (raw subset and test set only, because that mode
    normalizes differently on purpose). Also confirms by hash that the D_long subset is k
    distinct session-T trials of the target and that none of them is in session E.
    This checks the data path used by run_single(); it cannot see the training loop.
    """
    ckpt_dir = CHECKPOINTS_DIR if ckpt_dir is None else ckpt_dir
    name = f"CD9 D_long uses the identical subset as C and D [t={target} s={seed} k={k}]"
    dl = prepare_run_data('D_long', target, seed, k, subject_data)

    def raw_same(a: dict, b: dict) -> bool:
        return all(np.array_equal(a[key], b[key]) for key in ('ft_idx', 'y_ft', 'X_ft', 'y_test', 'X_test'))

    def norm_same(a: dict, b: dict) -> bool:
        return (a['norm_mode'] == b['norm_mode']
                and np.array_equal(a['norm_stats']['mean'], b['norm_stats']['mean'])
                and np.array_equal(a['norm_stats']['std'], b['norm_stats']['std'])
                and np.array_equal(a['X_ft_norm'], b['X_ft_norm'])
                and np.array_equal(a['X_test_norm'], b['X_test_norm']))

    notes, ok = [], True
    d = prepare_run_data('D', target, seed, k, subject_data)
    c_t = prepare_run_data('C', target, seed, k, subject_data, c_norm='target', ckpt_dir=ckpt_dir)
    for tag, other in (('D', d), ('C (target norm)', c_t)):
        same = raw_same(dl, other) and norm_same(dl, other)
        ok = ok and same
        notes.append(f"{tag}: identical subset, test set and normalized data = {same}")
    if checkpoint_path(target, seed, ckpt_dir).exists():
        c_s = prepare_run_data('C', target, seed, k, subject_data, c_norm='source', ckpt_dir=ckpt_dir)
        same = raw_same(dl, c_s) and c_s['norm_mode'] == 'checkpoint'
        ok = ok and same
        notes.append(f"C (source norm): identical subset and test set = {same}")
    else:
        notes.append("C (source norm): not compared, checkpoint not found")

    dt = subject_data[target]
    h_ft = trial_hashes(dl['X_ft'])
    h_t = set(trial_hashes(dt['X'][dt['session'] == 'T']))
    h_e = set(trial_hashes(dt['X'][dt['session'] == 'E']))
    from_t = set(h_ft) <= h_t and len(set(h_ft)) == k and bool(np.all(dl['ft_session'] == 'T'))
    n_in_e = len(set(h_ft) & h_e)
    ok = ok and from_t and n_in_e == 0
    notes.append(f"D_long subset: {len(set(h_ft))} distinct trials, all from session T = {from_t}, "
                 f"{n_in_e} found in session E")
    return [CheckResult(name, bool(ok), "; ".join(notes))]
