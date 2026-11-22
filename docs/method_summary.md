# Method summary (design as implemented)

This file describes the experimental design implemented in the code. It contains no results.
Numbers belong in `results/*.csv` and are reported only from those files.

## Data and model
- BCI Competition IV-2a via MOABB `BNCI2014_001`; 22 EEG channels (EOG dropped), band-pass 4-38 Hz,
  window 0.5-2.5 s after the cue (501 samples at 250 Hz), labels 0-3 (chance 25%). Fixed for all conditions.
- Session T = training session, session E = evaluation session. Test set = target subject, session E.
- Model: braindecode 2.0.0 `EEGNet` (4 outputs) with BatchNorm momentum set to 0.1 on every BatchNorm layer
  (the library default 0.01<!--v:bn_old--> made eval-mode statistics lag and the model predicted one class).

## Conditions
| Cond. | Training data | Optimizer / schedule |
|---|---|---|
| A | target session T, 80/20 stratified train/val | Adam 1e-3, batch 64, early stopping on val accuracy (ties by lower val loss), patience 30, no stop before epoch 30, max 200 |
| B | all trials (T and E) of the other 8 subjects, 10% stratified validation | Adam 1e-3, batch 64, same early stopping, patience 20, max 100 |
| C | B checkpoint for (target, seed), then k trials of target session T | Adam 1e-4, batch min(16, k), fixed 30 epochs, no validation |
| C_frozen | as C, first temporal conv and its BatchNorm frozen | as C |
| D | random init, same k trials | Adam 1e-3 (differs from C: random init uses the Condition A rate), batch min(16, k), fixed 30 epochs |
| D_long | as D: same seed (so the same initial weights), same k trials | Adam 1e-3, batch min(16, k), fixed 100 epochs (`--d_long_epochs`), no validation, final weights |

k in {8, 16, 32, 64} class-balanced trials (k/4 per class). Seeds 0-2 for the reported results (the Condition A file also holds seeds 3-4, which `scripts/analyze.py` ignores). In A and B the best-epoch weights are
restored before the single test on session E. In C and D the weights after the last of the 30 epochs (D_long: 100) are used.

## Normalization (per-channel mean/std, never fit on test data)
| Cond. | Statistics fit on | Applied to |
|---|---|---|
| A | the 80% train part of session T | validation and test |
| B | the 90% source-train pool (other 8 subjects) | validation and test; stored in the checkpoint |
| C, C_frozen with `--c_norm source` (default) | the checkpoint's stored statistics (B's source-train pool, other 8 subjects, no target data) | the k fine-tuning trials and the test set |
| C, C_frozen with `--c_norm target` | the k fine-tuning trials of the target (session T) only | the k fine-tuning trials and the test set |
| D and D_long (always) | the k fine-tuning trials of the target (session T) only | the k fine-tuning trials and the test set |

Reasoning for the two C options. The pretrained network was trained on inputs scaled with the source
statistics, so `source` gives the fine-tuning and test data the same scaling the network was trained with and
uses no target data for normalization. `target` refits on the k labelled target trials, which matches D's
preprocessing and so keeps C and D on identical inputs, but it introduces a scale mismatch with the
pretrained weights, and for small k (8, 16) the statistics are noisy.

Consequence for the C versus D comparison: with `--c_norm target` C and D receive identical inputs, so the
difference reflects initialization (and the learning-rate difference) only. With `--c_norm source` C and D
also differ in normalization, so a C-versus-D difference mixes the effect of pretraining with the effect of
the normalization choice. The `target` runs are the way to separate the two. Both options are kept in
`results/condition_C.csv` as separate rows, distinguished by the `norm` column (`source` or `target`); the
`norm` value is part of the key used to decide which runs are already done. `condition_D.csv` has no `norm`
column because D never uses the checkpoint statistics. Do not mix `source` and `target` rows in one mean.

## C and D protocol details
- The k-trial subset is drawn without replacement from session T of the target with a seed-dependent RNG
  `numpy.random.default_rng([seed, k, target])`. C, C_frozen and D call the same function, so the subset for
  a given (target, seed, k) is identical across conditions and across `--c_norm` values. Subsets for different
  k are drawn independently (they are not nested).
- Session E is used only for the single final evaluation. It is not used for training, normalization,
  epoch choice or hyperparameters.
- C_frozen freezes `conv_temporal` and `bnorm_temporal` (parameters and BatchNorm running statistics).
- D_long checks whether D's gap to C is only under-training: it differs from D only in the number of epochs
  (100 instead of 30). Same seed, so the same initial weights; same subset, same lr, same batch size, same
  k-trial normalization. Its rows are stored in `results/condition_D.csv` as condition `D_long`. Results files
  are append-only in `scripts/run_condition_c.py`: existing rows are never rewritten.
- If the checkpoint for (target, seed) is missing, the C run is skipped. There is no fallback to another seed.
  D does not need a checkpoint and runs independently; restrict `--seeds` to seeds that have checkpoints
  to keep C and D paired.

## Saved predictions (for confusion matrices)
The result CSVs hold only accuracy and kappa. Per-trial predictions are saved separately, only for the runs
used in the confusion matrices, as `results/predictions/*.npz` (arrays `y_true`, `y_pred`):
- B: `scripts/save_predictions_b.py` reloads each saved `pretrain_loso_subject{t}_seed{s}.pt` (no retraining),
  applies the normalization statistics stored in it, predicts target session E, and compares the recomputed
  accuracy with `condition_B.csv`.
- C (source norm) and D_long at k=32: `scripts/run_condition_c.py --recompute_for_predictions` reruns only those
  runs (same seed and code, so the same result is expected), writes only the `.npz` files and compares each
  recomputed accuracy with its CSV row. A run that does not reproduce its CSV accuracy is reported as MISMATCH
  and its file is not written. The CSVs are never modified by this mode.
- `scripts/analyze.py` draws a confusion matrix only when every expected file exists and its accuracy equals
  the CSV accuracy. Matrices are row-normalized per run and averaged over all subject x seed runs.
- Main comparisons: C vs D_long and C vs B at k=32. Everything else in `results/stats.csv` is exploratory.
  These two were named after the first analysis output had been seen, so this states emphasis; it is not a
  pre-registration.

## Explainability extension (exploratory)
Implemented in `src/attribution.py` and `scripts/explain.py`; plain PyTorch autograd, no captum. It is an add-on
that changes no result of Conditions A-D and trains or tunes nothing.
- Models: Condition B = the saved pretraining checkpoint with its stored normalization; Condition C = the
  source-norm model at k=32, rebuilt by the same code path as `run_condition_c.py` (same checkpoint, same k trials,
  seed, 30 epochs, lr 1e-4, batch 16). A rebuilt model is used only if its session E accuracy equals the value in
  the result CSV (tolerance 1e-6); otherwise the run is reported as MISMATCH and skipped.
- Attribution: gradient x input of the predicted-class logit with respect to the normalized input, in eval mode,
  on the session E trials of the target subject that the model classified correctly. Per run: mean |attribution|
  over time and over those trials, per channel (22), overall and per true class, scaled so the 22 channels sum to 1;
  then averaged over runs. Temporal profile: mean |attribution| over channels and trials at each time sample,
  divided by its mean over time (1.0 = average).
- Sensorimotor group (C3, C1, Cz, C2, C4, CP3, CPz, CP4, FC3, FCz, FC4): its share of the total importance, per
  subject and model, compared between B and C with a paired Wilcoxon test (n = 9 subjects, low power, exploratory).
  A uniform spread over 22 channels would give 11/22 = 0.5.
- Sanity check: zero the 5 highest-importance channels (zero = the channel's training mean after z-scoring) versus 5
  random channels (10 draws, fixed seed) and measure the session E accuracy drop of the same model. A WARNING is
  printed if the top-5 drop is not larger than the random-5 drop. The top channels come from correctly classified
  session E trials and the drop is measured on all session E trials, so this is a plausibility check, not a test.
- Limitations: attributions are approximate and depend on the method (gradient x input is one of several, and
  other methods can rank channels differently); they describe what the trained network uses, not what the brain
  does, and are not proof of causality; the network's input scaling and the z-scoring influence the numbers; one
  dataset, 9 subjects, 3 seeds. Differences between B and C are descriptive.

## Known limitations
- Condition B checkpoints store `target_subject`, `seed`, `k` and the normalization statistics, but not an
  explicit list of source subjects. The leakage checks CD7 and CD8a therefore verify the metadata and that
  the stored statistics equal those recomputed from the leave-one-subject-out training pool that excludes the
  target. They cannot inspect the weights for the data they saw.
- Validation accuracy in A (58 trials) and B (source-subject validation) is a noisy or indirect guide to
  target-session accuracy; early stopping inherits this.
- The Condition A leakage checks test a mirror of the split in `scripts/run_condition_a.py`
  (`build_condition_a_split` in `src/leakage_checks.py`), not that script's code.
- n = 9 subjects, so Wilcoxon signed-rank tests across subjects have limited power.