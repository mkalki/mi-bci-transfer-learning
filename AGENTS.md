# AGENTS.md

Instructions for the coding agent working on this repository.

## Project

Cross-subject motor imagery (MI) classification on BCI Competition IV-2a (via MOABB `BNCI2014_001`) using EEGNet (braindecode) and transfer learning. Compare four conditions: A) within-subject, B) zero-shot leave-one-subject-out, C) pretrain + fine-tune on k trials, D) from scratch on k trials. The full spec is in the PRD; follow it exactly.

## Core rules (non-negotiable)

1. **Never fabricate results.** Every number, table, and figure must come from a script you actually ran, saved to a CSV in `results/`. If something was not run, say so.
2. **Never use test data for anything except final evaluation.** Test set = target subject, session E. It must not be used for training, validation, early stopping, normalization statistics, or hyperparameter selection.
3. **Normalization is fit on training data only**, then applied to validation/test data.
4. **Run the code you write.** Do not hand back code that you have not executed. Show command output.
5. **Stop and report instead of guessing** when something fails (no internet, API mismatch, results near chance or near 100%). Never simulate or generate fake EEG data to get around a failure.
6. **Work in stages.** Complete one prompt/stage, show results, and wait for approval before moving to the next.
7. **Do not "improve" results by tuning on the test set.** Tune only on validation data from training subjects.

## Environment

- Python 3.10+ in a virtual environment. Pin exact versions in `requirements.txt` (`pip freeze` after install).
- Libraries: torch, braindecode, moabb, mne, scikit-learn, numpy, pandas, scipy, matplotlib, seaborn, tqdm, pytest, captum (extension only).
- Before using a library API, check the installed version's signature (`inspect.signature` or `help`). braindecode argument names differ between versions (`in_chans`/`n_classes`/`input_window_samples` vs `n_chans`/`n_outputs`/`n_times`).
- Dataset downloads automatically through MOABB. If there is no network access, tell the user which files to download and where to put them (`DATA_DIR` in `config.py`). Do not proceed with substitute data.
- Use the GPU if available (`torch.cuda.is_available()`); otherwise CPU, and tell the user.

## Repository structure

```
src/        data.py, models.py, train.py, utils.py, config.py
scripts/    inspect_data.py, sanity_checks.py, run_condition_*.py, analyze.py
tests/      test_no_leakage.py
results/    CSVs, checkpoints/
figures/    plots
docs/       method_summary.md, viva_notes.md, limitations.md
data/       raw and processed data (gitignored)
README.md, requirements.txt, AGENTS.md
```

## Technical specification

- Channels: 22 EEG (drop EOG). Band-pass 4-38 Hz. Epoch 0.5-2.5 s after cue. Keep the window fixed across all conditions.
- Labels: integers 0-3. Chance = 25%.
- Model: braindecode EEGNet, 4 outputs. Adam, cross-entropy, batch size 32-64, early stopping on a validation split.
- Pretraining lr 1e-3; fine-tuning lr 1e-4 (document any change).
- k values: 8, 16, 32, 64 class-balanced trials from session T of the target subject.
- Seeds: 0-4 (reduce only if the user agrees). Each seed draws a different random k-trial subset; Conditions C and D use the same subset for the same seed.
- Metrics: accuracy, Cohen's kappa, per-subject accuracy, confusion matrices. Statistics: Wilcoxon signed-rank across subjects (note n=9).
- Set seeds for python, numpy, torch, and CUDA. Call `model.eval()` and use `torch.no_grad()` at evaluation.

## Results file format

All condition CSVs use the columns: `subject, seed, k, condition, accuracy, kappa` (add extra columns only if documented). One row per run. Never overwrite a results file without telling the user; append or version it.

## Sanity expectations

- Condition A: most subjects roughly 50-80% accuracy.
- Condition B: usually lower than A (often 35-55%).
- Shuffled-label control: about 25%.
- If results fall far outside these ranges, stop and investigate for bugs (leakage, label misalignment, wrong shapes, wrong epoch window).

## Code style

- Clear function names, type hints where practical, a short docstring per function, and comments explaining non-obvious steps (the user must be able to explain this code in a viva).
- Small, testable functions. No hardcoded paths; use `config.py`.
- Log hyperparameters and library versions alongside each results file.
- Commit-friendly: do not leave large files, checkpoints, or data in git (use `.gitignore`).

## Communication

- After each stage, summarize: what was done, commands run, key outputs, problems, and what you propose next.
- Report negative or unexpected results plainly.
- State assumptions explicitly and ask when a requirement is ambiguous.

## Attribution

This project builds on open-source libraries (braindecode, MOABB, MNE-Python) and published methods (EEGNet, BCI Competition IV-2a). The README must credit them and distinguish library code from project-specific code (experimental design, scripts, analysis, extension).
