# Transfer Learning for Cross-Subject Motor Imagery Classification in Brain-Computer Interfaces

## What this project does

A brain-computer interface (BCI) reads brain activity and turns it into commands. In **motor imagery** (MI) a
person only *imagines* a movement, here moving the left hand, the right hand, both feet or the tongue, and the
EEG recorded from the scalp is commonly described as changing during such imagery. Brains and electrode placements differ
between people, and a classifier trained on one person is commonly described as working less well on another. This project
measures the cross-subject drop on one dataset (Condition B) and does not rely on those general descriptions.

This project asks: **can data from other people reduce the calibration a new person needs?** It uses the public
BCI Competition IV dataset 2a (9 subjects, 22 EEG channels, 4 classes, two recording days called session T and
session E) and a small convolutional network, EEGNet. Everything is evaluated on the new person's session E.
Session E is not used for training, normalization or epoch selection of the reported models. However, the BatchNorm
momentum and the early-stopping rule were chosen after seeing Condition A results on session E, so the test set was not
completely untouched during development (see `docs/limitations.md`).

| Condition | What is trained | Uses data from |
|---|---|---|
| **A** | EEGNet from scratch on the target subject's session T | the target only (within-subject) |
| **B** | EEGNet trained on all trials of the other 8 subjects, no adaptation (zero-shot) | other subjects only |
| **C** | the Condition B model, then fine-tuned on k trials of the target's session T (k = 8, 16, 32, 64) | other subjects, then k target trials |
| **C_frozen** | as C, but the first temporal convolution and its batch norm stay frozen | same as C |
| **D** | EEGNet from scratch on the same k target trials, 30 epochs | k target trials only |
| **D_long** | as D but 100 epochs, to check whether D is simply under-trained | k target trials only |
| **CSP+LDA** | classical Common Spatial Patterns + linear discriminant baseline, session T | the target only |

C and D use the identical k-trial subset for the same subject, seed and k. The results use seeds 0, 1 and 2.
An extension (`scripts/explain.py`) looks at which EEG channels the B and C models rely on.

## Results

Every number in this section comes from the CSV files in `results/`. The table is written by
`scripts/make_readme_table.py` from `results/summary_table.csv`; it is not typed by hand, and
`scripts/verify_numbers.py` checks it again. Accuracy is the test accuracy on the target subject's session E,
first averaged over seeds within each subject, then averaged over the 9 subjects (Â± is the standard deviation
across subjects). Chance level is one in four classes.

<!-- RESULTS_TABLE_START -->
| Condition | k (fine-tuning trials) | Training trials | Test accuracy, mean Â± std across subjects | Cohen's kappa (mean) |
|---|---:|---:|---|---:|
| A: within-subject | - | 230 | 0.5256 Â± 0.2073 | 0.3675 |
| B: zero-shot leave-one-subject-out | - | 4147 | 0.4306 Â± 0.1743 | 0.2407 |
| C: pretrain + fine-tune (source norm) | 8 | 8 | 0.4772 Â± 0.1473 | 0.3030 |
| C: pretrain + fine-tune (source norm) | 16 | 16 | 0.4889 Â± 0.1621 | 0.3186 |
| C: pretrain + fine-tune (source norm) | 32 | 32 | 0.4968 Â± 0.1656 | 0.3290 |
| C: pretrain + fine-tune (source norm) | 64 | 64 | 0.5207 Â± 0.1672 | 0.3609 |
| C: pretrain + fine-tune (target norm) | 8 | 8 | 0.4757 Â± 0.1436 | 0.3009 |
| C: pretrain + fine-tune (target norm) | 16 | 16 | 0.4911 Â± 0.1624 | 0.3215 |
| C: pretrain + fine-tune (target norm) | 32 | 32 | 0.4973 Â± 0.1610 | 0.3297 |
| C: pretrain + fine-tune (target norm) | 64 | 64 | 0.5228 Â± 0.1668 | 0.3637 |
| C_frozen: temporal block frozen (source norm) | 8 | 8 | 0.4716 Â± 0.1461 | 0.2954 |
| C_frozen: temporal block frozen (source norm) | 16 | 16 | 0.4851 Â± 0.1598 | 0.3134 |
| C_frozen: temporal block frozen (source norm) | 32 | 32 | 0.4905 Â± 0.1620 | 0.3206 |
| C_frozen: temporal block frozen (source norm) | 64 | 64 | 0.5129 Â± 0.1647 | 0.3505 |
| C_frozen: temporal block frozen (target norm) | 8 | 8 | 0.4706 Â± 0.1420 | 0.2941 |
| C_frozen: temporal block frozen (target norm) | 16 | 16 | 0.4869 Â± 0.1594 | 0.3158 |
| C_frozen: temporal block frozen (target norm) | 32 | 32 | 0.4913 Â± 0.1575 | 0.3217 |
| C_frozen: temporal block frozen (target norm) | 64 | 64 | 0.5150 Â± 0.1641 | 0.3534 |
| D: from scratch, 30 epochs | 8 | 8 | 0.2828 Â± 0.0336 | 0.0437 |
| D: from scratch, 30 epochs | 16 | 16 | 0.2840 Â± 0.0438 | 0.0453 |
| D: from scratch, 30 epochs | 32 | 32 | 0.3313 Â± 0.0634 | 0.1084 |
| D: from scratch, 30 epochs | 64 | 64 | 0.3760 Â± 0.1198 | 0.1680 |
| D_long: from scratch, longer | 8 | 8 | 0.3085 Â± 0.0575 | 0.0780 |
| D_long: from scratch, longer | 16 | 16 | 0.3216 Â± 0.0701 | 0.0955 |
| D_long: from scratch, longer | 32 | 32 | 0.3753 Â± 0.0955 | 0.1670 |
| D_long: from scratch, longer | 64 | 64 | 0.4135 Â± 0.1269 | 0.2179 |
| CSP+LDA reference | - | - | 0.5883 Â± 0.1648 | 0.4511 |
<!-- RESULTS_TABLE_END -->

What the table supports (each number below is checked by `scripts/verify_numbers.py`):

- At k=32, C is higher than D_long for 9<!--v:npos:C_source:D_long:32--> of 9 subjects. Condition C averages
  0.4968<!--v:acc:C_source:32--> against 0.3753<!--v:acc:D_long:32--> for D_long and 0.3313<!--v:acc:D:32--> for D. The mean difference
  C minus D_long is 0.1215<!--v:diff:C_source:D_long:32--> (Wilcoxon p = 0.0039<!--v:p:C_source:D_long:32-->, the smallest p-value possible with
  9 subjects). C and D_long differ in initialization (pretrained against random weights) and in learning rate (1e-4
  against 1e-3), and D_long was not tuned, so this compares two training recipes and does not isolate the effect of
  pretraining.
- At k=32, C is higher than Condition B (average 0.4306<!--v:acc:B-->) for 9<!--v:npos:C_source:B:32--> of 9
  subjects, with a mean difference of 0.0662<!--v:diff:C_source:B:32-->.
- Within-subject EEGNet (A, average 0.5256<!--v:acc:A-->) is below CSP+LDA (0.5883<!--v:acc:csp-->), a mean difference of
  -0.0628<!--v:diff:A:csp-->. Subjects 2, 5 and 6 have the lowest accuracy in most conditions: they are the three lowest in A, B, D, D_long (at
  k=32) and CSP+LDA, and in C at k=32 two of them are among the three lowest (subject 4, at 0.3900<!--v:subj:C_source:4:32-->, is
  third). Their EEGNet accuracy ranges from 0.2581<!--v:subj:A:5--> to 0.3391<!--v:subj:A:6--> in A, from 0.2442<!--v:subj:B:6--> to
  0.2894<!--v:subj:B:2--> in B, and from 0.2975<!--v:subj:C_source:2:32--> to 0.3970<!--v:subj:C_source:6:32--> in C at k=32 (chance is one in four). Accuracy is
  near chance only in some of these cases, for example B on subject 6.
- These are results from 9 subjects, one dataset and 3 seeds. Only two comparisons were singled out (C vs D_long and C vs B at
  k=32, and they were chosen after the first summary was seen); every other test is exploratory. See
  `docs/limitations.md` before quoting any number.

Figures (made by `scripts/analyze.py` and `scripts/explain.py`) are in `figures/`: `accuracy_vs_k.png`,
`per_subject_bars.png`, `confusion_matrix_B.png`, `confusion_matrix_C_k32.png`, `confusion_matrix_D_long_k32.png`,
`channel_importance_B_vs_C.png`, `topomap_B_vs_C.png`, `channel_importance_by_subject.png` (and `_B`),
`temporal_importance_B_vs_C.png`. Tables: `results/summary_table.md`, `results/stats.csv`,
`results/negative_transfer_k32.csv`, `results/explain_summary.csv`, `results/explain_sanity.csv`.

## Setup on Windows

Use Python 3.12 in a virtual environment and call that environment's interpreter explicitly. A plain `python`
on the PATH may be an MSYS2 Python, which does not match the pinned packages, so do not rely on it.

```powershell
cd path
py -3.12 -m venv venv
.\venv\Scripts\python.exe -m pip install -r requirements.txt
.\venv\Scripts\python.exe -c "import torch, braindecode, moabb, mne; print(torch.__version__, braindecode.__version__)"
```

`requirements.txt` pins exact versions of the packages used (braindecode, moabb, mne, torch, numpy, pandas,
scikit-learn, scipy, matplotlib, pytest and their dependencies). The dataset is downloaded by MOABB on first use,
so the first data command needs an internet connection; the processed arrays are then cached in `data/processed/`.
The `data/` folder and `results/checkpoints/` are git-ignored.

## Reproducing each stage, in order

Run every command from the project root. All commands call the virtual environment's interpreter. Times are
rough, from a CPU-only machine.

```powershell
# 0. Data check: shapes, 288 trials per session, 72 per class, 22 channels (downloads the data once)
.\venv\Scripts\python.exe scripts\inspect_data.py

# 1. Leakage tests and sanity checks (no result files are written)
.\venv\Scripts\python.exe -W ignore -m pytest tests -q
.\venv\Scripts\python.exe -W ignore scripts\sanity_checks.py

# 2. Reference baseline: CSP + LDA, train on session T, test on session E
.\venv\Scripts\python.exe -W ignore scripts\baseline_csp_lda.py

# 3. Condition A: within-subject (the saved file also holds seeds 3-4; the analysis uses seeds 0-2)
.\venv\Scripts\python.exe -W ignore scripts\run_condition_a.py

# 4. Condition B: zero-shot leave-one-subject-out, seeds 0-2 (several hours: 5 to 23 minutes per run)
.\venv\Scripts\python.exe -W ignore scripts\run_condition_b.py --seeds 0 1 2

# 5. Conditions C, C_frozen and D (needs the Condition B checkpoints), then D_long
.\venv\Scripts\python.exe -W ignore scripts\run_condition_c.py --seeds 0 1 2 --freeze_temporal --c_norm source
.\venv\Scripts\python.exe -W ignore scripts\run_condition_c.py --seeds 0 1 2 --freeze_temporal --c_norm target
.\venv\Scripts\python.exe -W ignore scripts\run_condition_c.py --condition D_long --seeds 0 1 2

# 6. Per-trial predictions for the confusion matrices (reruns only B, C and D_long at k=32; writes .npz files)
.\venv\Scripts\python.exe -W ignore scripts\save_predictions_b.py
.\venv\Scripts\python.exe -W ignore scripts\run_condition_c.py --recompute_for_predictions --seeds 0 1 2

# 7. Analysis: tables, statistics, figures; then fill the README table from the summary CSV
.\venv\Scripts\python.exe -W ignore scripts\analyze.py
.\venv\Scripts\python.exe -W ignore scripts\make_readme_table.py

# 8. Explainability extension (gradient x input, plain PyTorch autograd)
.\venv\Scripts\python.exe -W ignore scripts\explain.py

# 9. Check that every number quoted in README.md and docs/ matches the CSV files
.\venv\Scripts\python.exe -W ignore scripts\verify_numbers.py
```

Each run script appends to its result file and skips runs that are already present, so an interrupted run can
simply be started again. Smoke tests (`--smoke_test`) write to separate `*_smoke` files.

## Folder structure

```
mi_bci/
|-- src/
|   |-- config.py            paths and default hyperparameters (no hardcoded paths elsewhere)
|   |-- data.py              data loading through MOABB, label and session mapping, normalization
|   |-- models.py            build_eegnet (braindecode EEGNet + BatchNorm momentum fix)
|   |-- train.py             training loop with early stopping, evaluation
|   |-- loso.py              Condition B split (leave-one-subject-out, 10% validation)
|   |-- finetune.py          Conditions C, C_frozen, D, D_long (k-trial subsets, fixed-epoch training)
|   |-- leakage_checks.py    the leakage checks shared by the tests and sanity_checks.py
|   |-- attribution.py       gradient x input attribution and the ablation check
|   `-- utils.py             seeding
|-- scripts/
|   |-- inspect_data.py  baseline_csp_lda.py  run_condition_a.py  run_condition_b.py  run_condition_c.py
|   |-- save_predictions_b.py  analyze.py  explain.py  sanity_checks.py
|   |-- make_readme_table.py  verify_numbers.py
|   `-- check_model.py  debug_condition_a.py  diagnose_a.py   (diagnostic helpers from development)
|-- tests/                   test_no_leakage.py, test_explain_leakage.py
|-- results/                 condition CSVs, derived tables, checkpoints/ and predictions/ (git-ignored data)
|-- figures/                 generated plots
|-- docs/                    method_summary.md, limitations.md, future_scope.md, viva_notes.md
|-- data/                    downloaded and cached data (git-ignored)
|-- README.md  requirements.txt  AGENTS.md
```

Result files use the columns `subject, seed, k, condition, accuracy, kappa` (plus `best_epoch` for A and B and
`norm` for C). The design of every condition, the normalization choices and the known limitations are written
down in `docs/method_summary.md` and `docs/limitations.md`.

## Limitations and future work

- `docs/limitations.md` lists what these results do and do not show: 9 subjects, one dataset, offline evaluation,
  3 seeds, low-power tests, decisions made after seeing session E results, and the weaknesses of the
  explainability analysis. Read it before quoting any number.
- `docs/future_scope.md` describes possible future work. Nothing in it has been done or tested.

## Attribution

This project builds on open-source libraries and published methods. The experimental code that uses them was
written for this project.

**Library and published code that this project uses (not written here):**

- **braindecode** (Schirrmeister et al., 2017) provides the `EEGNet` model class. The architecture is EEGNet
  from Lawhern et al. (2018). Version 2.0.0 builds its batch-norm layers with momentum 0.01<!--v:bn_old-->, which this project
  changes to 0.1 (see `docs/limitations.md`).
- **MOABB** (Jayaram and Barachant, 2018) downloads the BNCI2014_001 dataset (BCI Competition IV dataset 2a) and
  performs the band-pass filtering and epoching.
- **MNE-Python** (Gramfort et al., 2013) provides the CSP implementation, the standard montage and the scalp-map
  plotting.
- **PyTorch** (training, autograd), **scikit-learn** (LDA, stratified splits, accuracy and kappa), **SciPy**
  (Wilcoxon signed-rank test), **pandas**, **NumPy**, **matplotlib** and **pytest**.
- **Dataset:** Tangermann et al. (2012), BCI Competition IV. **CSP:** Ramoser, MÃ¼ller-Gerking and Pfurtscheller
  (2000). Gradient x input, a standard attribution baseline discussed in Shrikumar et al. (2016), the paper that introduced DeepLIFT; DeepLIFT itself is not used here.

**Project-written code and work:** the experimental design (the conditions A to D_long and C_frozen, the
leave-one-subject-out protocol, the class-balanced k-trial subsets shared by C and D, the normalization options);
`src/` (the data wrapper and normalization, model construction and the BatchNorm fix, training and early
stopping, `loso.py`, `finetune.py`); all scripts in `scripts/`; the leakage checks and tests (`leakage_checks.py`,
`tests/`, `sanity_checks.py`); the analysis and statistics (`analyze.py`, `make_readme_table.py`,
`verify_numbers.py`); and the explainability extension (`attribution.py`, `explain.py`).

**References**

<!-- Details checked by the author against Google Scholar on: -->

- Lawhern, V. J., Solon, A. J., Waytowich, N. R., Gordon, S. M., Hung, C. P., Lance, B. J. (2018). EEGNet: a compact
  convolutional neural network for EEG-based brain-computer interfaces. *Journal of Neural Engineering*, 15(5), 056013.
- Schirrmeister, R. T., Springenberg, J. T., Fiederer, L. D. J., Glasstetter, M., Eggensperger, K., Tangermann, M.,
  Hutter, F., Burgard, W., Ball, T. (2017). Deep learning with convolutional neural networks for EEG decoding and
  visualization. *Human Brain Mapping*.
- Tangermann, M., MÃ¼ller, K.-R., Aertsen, A., Birbaumer, N., Braun, C., Brunner, C., et al. (2012). Review of the BCI
  Competition IV. *Frontiers in Neuroscience*, 6, 55.
- Ramoser, H., MÃ¼ller-Gerking, J., Pfurtscheller, G. (2000). Optimal spatial filtering of single trial EEG during
  imagined hand movement. *IEEE Transactions on Rehabilitation Engineering*, 8, 441-446.
- Jayaram, V., Barachant, A. (2018). MOABB: trustworthy algorithm benchmarking for BCIs. *Journal of Neural
  Engineering*, 15, 066011.
- Gramfort, A., Luessi, M., Larson, E., Engemann, D. A., Strohmeier, D., Brodbeck, C., et al. (2013). MEG and EEG data
  analysis with MNE-Python. *Frontiers in Neuroscience*, 7, 267.
- Shrikumar, A., Greenside, P., Shcherbina, A., Kundaje, A. (2016). Not just a black box: learning important features
  through propagating activation differences. arXiv:1605.01713.

## Third-party software and licenses

This project uses the open-source packages below. Versions are those pinned in `requirements.txt`. The licence column was
read from each installed package's metadata (`METADATA` in its `dist-info` folder), not from memory; the licence texts
are in the licence files that ship with each package. This is a record of what the metadata says, not legal advice. The
full list of all pinned packages, with the same fields, is in `docs/ATTRIBUTION_AUDIT.md`. The repository itself has no
`LICENSE` file yet, so no licence is stated for the project's own code.

| Package | Version | Licence (from package metadata) | Used here for |
|---|---|---|---|
| braindecode | `2.0.0` | BSD-3-Clause | the `EEGNet` model class |
| moabb | `1.7.2` | BSD-3-Clause | dataset download, band-pass filtering and epoching (`BNCI2014_001`, `MotorImagery`) |
| mne | `1.13.2` | BSD-3-Clause | `mne.decoding.CSP`, the standard montage and `plot_topomap` |
| torch | `2.15.0` | Apache-2.0 AND Apache-2.0 WITH LLVM-exception AND BSD-2-Clause AND BSD-3-Clause AND BSL-1.0 AND ISC AND MIT AND Zlib | tensors, `nn` modules, Adam, cross-entropy, autograd, checkpoints |
| numpy | `2.5.5` | BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0 | arrays, random number generators |
| pandas | `3.1.1` | BSD-3-Clause | reading and writing the result CSVs |
| scikit-learn | `1.9.1` | BSD-3-Clause | LDA, pipelines, stratified splits, accuracy and kappa |
| scipy | `1.18.1` | no licence name in the package metadata; see the licence file shipped with the package | `scipy.stats.wilcoxon` |
| matplotlib | `3.11.2` | no licence name in the package metadata; see the licence file shipped with the package | all figures |
| pytest | `9.2.0` | MIT | the leakage tests |

braindecode and MOABB ask to be cited as software as well; their citation details are in the package metadata and are not
yet in the reference list above.

## Citations to be verified by the author

Nothing here was checked against Google Scholar. See `docs/ATTRIBUTION_AUDIT.md` for the full table.

- **Shrikumar et al. (2016), arXiv:1605.01713.** The id, title, authors and date match the arXiv listing. Whether the paper
  discusses gradient x input as stated in the sentence above is not confirmed (the listing's title and abstract are about
  DeepLIFT). UNVERIFIED.
- **Ramoser et al. (2000).** Cited for CSP and for spatial filters on EEG during imagined hand movement. The abstract read
  supports the second use; whether this is the paper to cite for MNE's CSP implementation is not confirmed (MNE's CSP
  documentation cites other papers). The issue number was removed. UNVERIFIED.
- **Schirrmeister et al. (2017).** Volume, issue and page numbers were removed because they could not be confirmed. The
  braindecode metadata gives the DOI 10.1002/hbm.23730. UNVERIFIED (volume, issue, pages).
- **Jayaram and Barachant (2018).** The issue number was removed because it could not be confirmed. UNVERIFIED (issue).
- **Lawhern et al. (2018), Tangermann et al. (2012), Gramfort et al. (2013).** Title, venue and volume matched the journal
  listings that were read; the author lists are shortened ("et al.") in the README for the last two. Still to be checked by
  you.
- **braindecode and MOABB as software.** Both packages ask to be cited as software. Their citation identifiers are listed
  in `docs/ATTRIBUTION_AUDIT.md` under "to verify and add if the author wants to cite braindecode and MOABB as software"
  and are not in the reference list above.
- **Background sentences without a reference.** The background sentences in this README are worded as general description
  and make no specific claim. Some sentences in `docs/` (mainly `docs/viva_notes.md`) are marked as needing a citation;
  they are listed in `docs/ATTRIBUTION_AUDIT.md`, section 3.

**Development note.** Conditions A, B, C, C_frozen, D and D_long use seeds 0, 1 and 2 in the reported results (the
Condition A file also holds seeds 3 and 4, which the analysis ignores); the CSP+LDA baseline is one run per subject. Two
problems were found and fixed during development. The first Condition A runs were at chance level because braindecode
2.0.0 builds EEGNet with BatchNorm momentum 0.01<!--v:bn_old-->; it is set to 0.1<!--v:bn_new--> in `src/models.py`. Early stopping on
validation loss sometimes chose a very early epoch, so the criterion was changed to validation accuracy, and the first
Condition A results are kept in `results/condition_A_v1_loss_es.csv`. Both decisions were made after seeing Condition A
results on session E (see `docs/limitations.md`). Numbers in this README and in `docs/` that come from the result files carry a tag and are
checked against those files by `scripts/verify_numbers.py`; configuration values and figures that exist only in console output
are not checked and are listed by that script as unchecked.
