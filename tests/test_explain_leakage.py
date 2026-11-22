"""
Leakage and sanity tests for the explainability extension (src/attribution.py and scripts/explain.py).

The arithmetic tests use small synthetic arrays to check the code only; no synthetic data is ever used for a result.
Tests that need checkpoints are skipped when the checkpoint does not exist.
"""
import ast
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.attribution import (
    ablation_test, channel_importance, gradient_x_input, model_fingerprint, session_e_inputs, zero_channels,
)
from src.data import apply_normalization, fit_normalization_stats
from src.finetune import checkpoint_path, prepare_run_data
from src.leakage_checks import (
    check_checkpoint_source, check_finetune, check_source_norm, trial_hashes,
)
from src.loso import load_all_subjects
from src.models import build_eegnet

TARGETS = [3, 1]
SEEDS = [0]


@pytest.fixture(scope="module")
def subject_data():
    """All 9 subjects, loaded once from the processed cache."""
    return load_all_subjects()


def _tree(rel: str) -> ast.AST:
    return ast.parse((ROOT / rel).read_text(encoding='utf-8'))


def _names(node: ast.AST) -> set:
    """All identifiers and attribute names used inside an AST node."""
    return ({n.id for n in ast.walk(node) if isinstance(n, ast.Name)}
            | {n.attr for n in ast.walk(node) if isinstance(n, ast.Attribute)})


# ---------------------------------------------------------------- 1. attributions use only session E of the target
@pytest.mark.parametrize("target", TARGETS)
def test_attribution_inputs_are_session_e_of_the_target_only(subject_data, target):
    d = subject_data[target]
    stats = fit_normalization_stats(d['X'][d['session'] == 'T'])    # any stats: only the raw arrays are checked
    inp = session_e_inputs(target, subject_data, stats)
    h_inp = set(trial_hashes(inp['X_raw']))
    h_e = set(trial_hashes(d['X'][d['session'] == 'E']))
    h_t = set(trial_hashes(d['X'][d['session'] == 'T']))
    assert inp['session'] == 'E' and inp['subject'] == target
    assert h_inp == h_e and len(inp['X_raw']) == len(h_e)
    assert not (h_inp & h_t), "session T trials of the target leaked into the attribution inputs"
    for other in subject_data:
        if other != target:
            assert not (h_inp & set(trial_hashes(subject_data[other]['X']))), f"trials of subject {other} found"
    assert np.array_equal(inp['X_norm'], apply_normalization(inp['X_raw'], stats))   # applied, not refit


# ---------------------------------------------------------------- 2. the explained models were not trained on session E
@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("seed", SEEDS)
def test_explained_models_were_not_trained_on_session_e(subject_data, target, seed):
    if not checkpoint_path(target, seed).exists():
        pytest.skip(f"checkpoint for subject {target}, seed {seed} not found")
    # B: pretrained on the other 8 subjects only; C: fine-tuning trials from session T of the target only
    results = (check_checkpoint_source(target, seed, subject_data)
               + check_source_norm(target, seed, [32], subject_data)
               + check_finetune(target, seed, 32, subject_data))
    failed = [f"{r.name}: {r.detail}" for r in results if not r.passed]
    assert not failed, "\n".join(failed)
    data = prepare_run_data('C', target, seed, 32, subject_data, c_norm='source')
    d = subject_data[target]
    h_ft = set(trial_hashes(data['X_ft']))
    assert bool(np.all(data['ft_session'] == 'T')) and len(h_ft) == 32
    assert not (h_ft & set(trial_hashes(d['X'][d['session'] == 'E'])))
    assert data['norm_mode'] == 'checkpoint'


def test_rebuild_model_c_trains_only_on_the_finetuning_trials():
    """The call that trains the C model must receive X_ft / y_ft (session T subset), never the test arrays."""
    fn = next(n for n in ast.walk(_tree('src/attribution.py'))
              if isinstance(n, ast.FunctionDef) and n.name == 'rebuild_model_C')
    calls = [c for c in ast.walk(fn) if isinstance(c, ast.Call)
             and getattr(c.func, 'id', None) == 'finetune_fixed_epochs']
    assert len(calls) == 1
    assert [a.id for a in calls[0].args[1:3]] == ['X_ft', 'y_ft']
    assert not ({'X_test', 'y_test', 'X_test_norm'} & {n.id for a in calls[0].args for n in ast.walk(a)
                                                       if isinstance(n, ast.Name)})


# ---------------------------------------------------------------- 3. nothing is trained or tuned with attribution results
def test_attribution_and_ablation_do_not_change_the_model():
    torch.manual_seed(0)
    model = build_eegnet(n_chans=22, n_outputs=4, n_times=501).eval()
    rng = np.random.default_rng(0)
    X, y = rng.standard_normal((6, 22, 501)).astype(np.float32), rng.integers(0, 4, 6)
    before = model_fingerprint(model)
    attr, pred = gradient_x_input(model, X)
    imp = channel_importance(attr, y, pred)
    ablation_test(model, X, y, imp.get('all', (np.ones(22) / 22, 0))[0], 'cpu', np.random.default_rng(1))
    assert model_fingerprint(model) == before, "attribution/ablation changed the model"
    assert not model.training
    assert all(p.grad is None for p in model.parameters()), "parameter gradients were created"


def test_explain_code_contains_no_training_or_tuning_calls():
    banned = {'Adam', 'SGD', 'optim', 'train_model', 'backward', 'load_state_dict', 'run_single'}
    for rel in ('scripts/explain.py', 'src/attribution.py'):
        used = _names(_tree(rel))
        assert not (banned & used), f"{rel} uses {sorted(banned & used)}"
    # the only training call is inside rebuild_model_C (which reproduces the C model, before any attribution)
    tree = _tree('src/attribution.py')
    for fn in [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)]:
        if fn.name != 'rebuild_model_C':
            assert 'finetune_fixed_epochs' not in _names(fn), f"{fn.name} trains a model"
    assert 'finetune_fixed_epochs' not in _names(_tree('scripts/explain.py'))


def test_explain_script_builds_each_model_before_attributing_and_never_writes_result_csvs():
    tree = _tree('scripts/explain.py')
    fn = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == 'explain_run')
    line = {}
    for c in ast.walk(fn):
        if isinstance(c, ast.Call):
            name = getattr(c.func, 'id', None)
            if name in ('rebuild_model_C', 'load_model_B', 'gradient_x_input', 'ablation_test'):
                line.setdefault(name, []).append(c.lineno)
    assert max(line['rebuild_model_C'] + line['load_model_B']) < min(line['gradient_x_input'])
    assert max(line['gradient_x_input']) < min(line['ablation_test'])
    source = (ROOT / 'scripts/explain.py').read_text(encoding='utf-8')
    for call in [c for c in ast.walk(tree) if isinstance(c, ast.Call) and getattr(c.func, 'attr', '') == 'to_csv']:
        seg = ast.get_source_segment(source, call) or ''
        assert 'condition_' not in seg, f"explain.py writes to a condition result file: {seg}"


# ---------------------------------------------------------------- 4. correctness of the attribution arithmetic
def test_gradient_x_input_matches_the_directional_derivative():
    """sum(grad * x) must equal d/d eps of the predicted logit along the input direction x (float64 check)."""
    torch.manual_seed(0)
    model = build_eegnet(n_chans=22, n_outputs=4, n_times=501).double().eval()
    X = np.random.default_rng(0).standard_normal((3, 22, 501))
    attr, pred = gradient_x_input(model, X)
    eps = 1e-5

    def logit(Xs):
        with torch.no_grad():
            out = model(torch.tensor(Xs, dtype=torch.float64))
        return out[np.arange(len(Xs)), pred].numpy()

    fd = (logit(X * (1 + eps)) - logit(X * (1 - eps))) / (2 * eps)
    np.testing.assert_allclose(attr.sum(axis=(1, 2)), fd, rtol=1e-4, atol=1e-6)


def test_channel_importance_uses_correct_trials_only_and_sums_to_one():
    n, t = 6, 10
    attr = np.zeros((n, 22, t))
    attr[:3, 5, :] = 1.0       # trials 0-2 are classified correctly: all importance on channel 5
    attr[3:, 0, :] = 100.0     # trials 3-5 are wrong: huge values on channel 0 that must be ignored
    y = np.array([0, 1, 2, 3, 0, 1])
    pred = np.array([0, 1, 2, 0, 1, 0])
    out = channel_importance(attr, y, pred)
    vec, count = out['all']
    assert count == 3 and vec[5] == pytest.approx(1.0) and vec[0] == 0.0 and vec.sum() == pytest.approx(1.0)
    assert set(out) == {'all', 0, 1, 2}, "class 3 has no correct trial and must be absent"
    assert all(v[0].sum() == pytest.approx(1.0) for v in out.values())


def test_zero_channels_changes_only_the_requested_channels():
    X = np.random.default_rng(0).standard_normal((4, 22, 20)) + 5.0
    Xz = zero_channels(X, [2, 7])
    assert np.all(Xz[:, [2, 7], :] == 0.0)
    keep = [c for c in range(22) if c not in (2, 7)]
    assert np.array_equal(Xz[:, keep, :], X[:, keep, :])
    assert not np.any(X[:, [2, 7], :] == 0.0), "the original array must not be modified"


def test_ablation_is_reproducible_with_a_fixed_seed():
    torch.manual_seed(0)
    model = build_eegnet(n_chans=22, n_outputs=4, n_times=501).eval()
    rng = np.random.default_rng(0)
    X, y = rng.standard_normal((8, 22, 501)).astype(np.float32), rng.integers(0, 4, 8)
    imp = rng.random(22)
    a = ablation_test(model, X, y, imp, 'cpu', np.random.default_rng(7))
    b = ablation_test(model, X, y, imp, 'cpu', np.random.default_rng(7))
    assert np.array_equal(a['top_channels'], np.sort(np.argsort(-imp, kind='stable')[:5]))
    assert np.array_equal(a['rand_accs'], b['rand_accs']) and a['drop_top'] == b['drop_top']
    assert len(a['rand_sets']) == 10 and all(len(set(s.tolist())) == 5 for s in a['rand_sets'])