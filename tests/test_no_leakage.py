"""Pytest leakage tests for Conditions A, B, C and D (logic lives in src/leakage_checks.py)."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.finetune import K_VALUES
from src.leakage_checks import (
    build_condition_a_split, check_checkpoint_source, check_condition_a, check_condition_b,
    check_finetune, check_finetune_same_subset, check_finetune_seed_difference,
    check_dlong_same_subset, check_overlap_detector, check_source_norm, check_split_determinism,
)
from src.loso import build_loso_split, load_all_subjects

TARGETS = [1, 2, 5, 9]   # a subset keeps pytest quick; scripts/sanity_checks.py covers all 9
SEEDS = [0, 1]


@pytest.fixture(scope="module")
def subject_data():
    """All 9 subjects, loaded once from the processed cache."""
    return load_all_subjects()


def _assert_all_pass(results):
    failed = [f"{r.name}: {r.detail}" for r in results if not r.passed]
    assert not failed, "\n".join(failed)


def test_overlap_detector_catches_injected_leak(subject_data):
    _assert_all_pass(check_overlap_detector(subject_data))


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("seed", SEEDS)
def test_condition_b_no_leakage(subject_data, target, seed):
    _assert_all_pass(check_condition_b(target, seed, subject_data))


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("seed", SEEDS)
def test_condition_a_no_leakage(subject_data, target, seed):
    _assert_all_pass(check_condition_a(target, seed, subject_data))


@pytest.mark.parametrize("target", TARGETS)
def test_condition_b_seed_determinism(subject_data, target):
    _assert_all_pass(check_split_determinism('B', build_loso_split, target, SEEDS, subject_data))


@pytest.mark.parametrize("target", TARGETS)
def test_condition_a_seed_determinism(subject_data, target):
    _assert_all_pass(check_split_determinism('A', build_condition_a_split, target, SEEDS, subject_data))


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("k", K_VALUES)
def test_conditions_cd_no_leakage(subject_data, target, seed, k):
    """CD1, CD2, CD3, CD5, CD6."""
    _assert_all_pass(check_finetune(target, seed, k, subject_data)
                     + check_finetune_same_subset(target, seed, k, subject_data))


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("k", K_VALUES)
def test_conditions_cd_seed_difference(subject_data, target, k):
    """CD4: same seed same subset, different seeds different subsets."""
    _assert_all_pass(check_finetune_seed_difference(target, k, SEEDS, subject_data))


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("seed", SEEDS)
def test_checkpoint_pretrained_without_target(subject_data, target, seed):
    """CD7: skipped when the checkpoint for (target, seed) does not exist yet."""
    results = check_checkpoint_source(target, seed, subject_data)
    if results[0].skipped:
        pytest.skip(results[0].detail)
    _assert_all_pass(results)


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("seed", SEEDS)
def test_source_norm_uses_checkpoint_stats(subject_data, target, seed):
    """CD8: with --c_norm source, C/C_frozen apply exactly the checkpoint's stats (no target data)."""
    results = check_source_norm(target, seed, K_VALUES, subject_data)
    if results[0].skipped:
        pytest.skip(results[0].detail)
    _assert_all_pass(results)


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("k", K_VALUES)
def test_dlong_same_subset_as_c_and_d(subject_data, target, seed, k):
    """CD9: D_long uses the identical subset and test set as C and D."""
    _assert_all_pass(check_dlong_same_subset(target, seed, k, subject_data))
