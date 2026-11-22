"""
Leakage sanity checks for Conditions A, B, C and D with PASS/FAIL output.

Conditions A and B, per (target, seed):
  1 no trial of the target in B train/val (A: train/val use session T only)   2 test not in train/val
  3 normalization from the train part only   4 validation disjoint from train   6 class balance
  5 (per target) same seed -> same split; different seeds -> different splits
Conditions C and D, per (target, seed, k):
  CD1 fine-tuning trials from session T of the target only   CD2 disjoint from the test trials
  CD3 C and D use the same subset   CD5 normalization from the k trials only   CD6 class balance
  CD4 (per target, k) same seed -> same subset; different seeds -> different subsets
  CD7 (per target, seed) checkpoint was pretrained without the target (SKIP if checkpoint missing)
  CD8 (per target, seed) with --c_norm source, C/C_frozen apply exactly the checkpoint's stats, which hold
      no target data (SKIP if checkpoint missing)
  CD9 D_long uses the identical subset as C and D (per target, seed, k)
S0 is a self-test showing the hash detector catches an injected leak.
Exit code is 1 if any check fails. SKIP is not a failure.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.finetune import K_VALUES
from src.leakage_checks import (
    build_condition_a_split, check_checkpoint_source, check_condition_a, check_condition_b,
    check_finetune, check_finetune_same_subset, check_finetune_seed_difference,
    check_dlong_same_subset, check_overlap_detector, check_source_norm, check_split_determinism,
)
from src.loso import build_loso_split, load_all_subjects


def report(results: list) -> tuple[int, int]:
    """Print one PASS/FAIL/SKIP line per check; return (number failed, number skipped)."""
    failed = skipped = 0
    for r in results:
        status = 'SKIP' if r.skipped else ('PASS' if r.passed else 'FAIL')
        print(f"  [{status}] {r.name}\n         {r.detail}")
        failed += 0 if (r.passed or r.skipped) else 1
        skipped += 1 if r.skipped else 0
    return failed, skipped


def main() -> None:
    parser = argparse.ArgumentParser(description='Leakage sanity checks (Conditions A, B, C, D)')
    parser.add_argument('--targets', type=int, nargs='+', default=list(range(1, 10)))
    parser.add_argument('--seeds', type=int, nargs='+', default=[0, 1],
                        help='Seeds to check (need at least 2 for the seed-difference checks)')
    parser.add_argument('--ks', type=int, nargs='+', default=K_VALUES, help='k values for Conditions C/D')
    parser.add_argument('--only', choices=['all', 'AB', 'CD'], default='all',
                        help='Run only the A/B checks or only the C/D checks')
    args = parser.parse_args()
    if len(set(args.seeds)) < 2:
        parser.error('need at least two distinct seeds')

    subject_data = load_all_subjects()
    total = total_failed = total_skipped = 0

    def tally(res: list) -> None:
        nonlocal total, total_failed, total_skipped
        f, s = report(res)
        total += len(res); total_failed += f; total_skipped += s

    print("Self-test of the leak detector")
    tally(check_overlap_detector(subject_data))

    for target in args.targets:
        if args.only in ('all', 'AB'):
            for tag, checker, builder in [('B', check_condition_b, build_loso_split),
                                          ('A', check_condition_a, build_condition_a_split)]:
                for seed in args.seeds:
                    print(f"\nCondition {tag}, target subject {target}, seed {seed}")
                    tally(checker(target, seed, subject_data))
                print(f"\nCondition {tag}, target subject {target}, determinism")
                tally(check_split_determinism(tag, builder, target, args.seeds, subject_data))

        if args.only in ('all', 'CD'):
            for seed in args.seeds:
                for k in args.ks:
                    print(f"\nConditions C/D, target subject {target}, seed {seed}, k={k}")
                    tally(check_finetune(target, seed, k, subject_data))
                    tally(check_finetune_same_subset(target, seed, k, subject_data))
                    tally(check_dlong_same_subset(target, seed, k, subject_data))
                print(f"\nConditions C/D, target subject {target}, seed {seed}, checkpoint")
                tally(check_checkpoint_source(target, seed, subject_data))
                tally(check_source_norm(target, seed, args.ks, subject_data))
            for k in args.ks:
                print(f"\nConditions C/D, target subject {target}, k={k}, seed determinism")
                tally(check_finetune_seed_difference(target, k, args.seeds, subject_data))

    print("\n" + "=" * 60)
    if total_failed == 0:
        print(f"ALL {total} CHECKS PASSED ({total_skipped} skipped)")
    else:
        print(f"{total_failed} OF {total} CHECKS FAILED ({total_skipped} skipped)")
    sys.exit(1 if total_failed else 0)


if __name__ == '__main__':
    main()