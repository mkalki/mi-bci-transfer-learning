# Limitations and honest caveats

Numbers in this file that come from the result files carry an invisible tag (`<!--v:...-->`). The script
`scripts/verify_numbers.py` recomputes each tagged number from the CSVs and reports PASS or FAIL. Unless stated
otherwise, accuracy means test accuracy on the target subject's session E, averaged over seeds within each
subject and then over the 9 subjects (seeds 0-2).

## Scope of the evidence

- **Only 9 subjects, one dataset.** BCI Competition IV dataset 2a. Nothing here shows that the findings carry over to
  other subjects, other recording setups or other paradigms.
- **Offline evaluation.** All results come from recorded data analysed afterwards. There was no online, closed-loop
  use, so no claim is made about real-time performance or user experience.
- **Three seeds (0-2), not five.** The plan was five seeds. The seeds were reduced to three for time (Condition B
  alone takes several hours on a CPU), and B, C, C_frozen, D and D_long were run with seeds 0, 1 and 2 only. The
  Condition A file holds seeds 3 and 4 as well (45<!--v:rows:condition_A--> rows); the analysis ignores them so that all
  conditions use the same seeds. With three seeds, the seed-to-seed spread is only roughly estimated.
- **A seed is not a new sample of subjects.** Seeds change initial weights, the validation split and the k-trial
  subset. The 9 subjects remain the only independent units, which is why the tests run across subjects.

## Statistics

- **Wilcoxon signed-rank tests with n=9 have low power.** With 9 subjects and no zero differences the smallest
  attainable two-sided p-value is 0.0039<!--v:minp:9-->. A result of that size means all 9 subjects moved in the same
  direction; it says nothing about the size of the effect beyond these 9 people.
- **Two comparisons were named after seeing the data.** C vs D_long and C vs B at k=32 were chosen as the main
  comparisons after the first summary table had been seen. They are not pre-registered. For the two of them the
  Bonferroni-adjusted p-value is 0.0078<!--v:bonf:C_source:D_long:32:2-->. Every other test in `results/stats.csv` (other k,
  C vs D, C vs C_frozen, C source vs target normalization) is exploratory, and the uncorrected p-values in that
  file must not be read as confirmed effects. The tests are also not independent of each other, because the same C
  and D runs enter several comparisons.
- **No difference between the normalization options was observed.** At k=32 the mean difference between C with source and
  with target normalization is -0.0005<!--v:diff:C_source:C_target:32--> (p = 1.0<!--v:p:C_source:C_target:32-->). With n=9 subjects this does not show
  that the two options are equivalent.

## How the model and the training procedure were chosen

- **EEGNet trails CSP+LDA.** In Condition A the mean EEGNet accuracy (0.5256<!--v:acc:A-->) is below CSP+LDA
  (0.5883<!--v:acc:csp-->); the difference is -0.0628<!--v:diff:A:csp-->. For the seeds-0-2 analysis, EEGNet is below CSP+LDA for
  7<!--v:ntrail:A:csp:012--> of 9 subjects. If all five seeds in the Condition A file are used, it is 8<!--v:ntrail:A:csp:01234--> of
  9. On subject 9 the two methods are essentially tied: EEGNet's seed 0-2 mean minus CSP+LDA is 0.0012<!--v:sdiff:A:csp:9-->, far smaller than EEGNet's own seed-to-seed standard deviation on that subject (0.0140<!--v:sstd:A:9-->). A gap that small has no meaningful sign, which is why the count changes with the number of seeds averaged. It is not evidence that EEGNet is better on that subject, and EEGNet is not shown to be better than the classical method on 230 training trials.
- **Subjects 2, 5 and 6 have the lowest accuracy in most conditions.** They are the three lowest subjects in A, B, D, D_long
  (at k=32) and CSP+LDA. In C at k=32 two of them are among the three lowest (subject 4, at 0.3900<!--v:subj:C_source:4:32-->, is third).
  Condition A gives them 0.2917<!--v:subj:A:2-->, 0.2581<!--v:subj:A:5--> and 0.3391<!--v:subj:A:6-->, Condition B gives 0.2894<!--v:subj:B:2-->,
  0.2812<!--v:subj:B:5--> and 0.2442<!--v:subj:B:6-->, and C at k=32 gives 0.2975<!--v:subj:C_source:2:32--> to 0.3970<!--v:subj:C_source:6:32-->. CSP+LDA also
  does poorly on them (0.3958<!--v:subj:csp:2-->, 0.3785<!--v:subj:csp:5-->, 0.3889<!--v:subj:csp:6-->), so it is not only an EEGNet problem.
  Chance is one in four: accuracy is near chance only in some of these cases, for example B on subject 6. The cause was
  not investigated.
- **BatchNorm momentum bug (found and fixed).** The first Condition A results were at chance level. A standalone
  diagnostic (`scripts/diagnose_a.py`) first ran CSP+LDA on subject 1 to show that data, labels and normalization were
  fine, then trained EEGNet without early stopping. The EEGNet model predicted a single class for dozens of epochs in
  evaluation mode. The cause is that braindecode 2.0.0 builds EEGNet with BatchNorm momentum 0.01<!--v:bn_old-->, so the
  running statistics used at test time lag far behind the weights. Setting the momentum to 0.1<!--v:bn_new--> (done in
  `src/models.py`, parameter `bn_momentum`) fixed it. In a standalone diagnostic run whose console output was not saved, the author reported about 70% test
  accuracy on subject 1 after the fix; no file holds that figure, so it cannot be checked by script. The saved
  references are CSP+LDA on subject 1, 0.7049<!--v:subj:csp:1--> (`results/baseline_csp_lda.csv`), and the Condition A
  mean for subject 1 over seeds 0-2, 0.6956<!--v:subj:A:1-->.
- **Early stopping criterion was changed.** The first full Condition A run stopped on validation loss; several runs
  chose a very early best epoch (seen in the console log, not stored because that file has no `best_epoch` column).
  The criterion was changed to validation accuracy, ties broken by lower validation loss, patience 30, no stopping
  before epoch 30. The first results are kept unchanged in `results/condition_A_v1_loss_es.csv`. Over the five seeds
  the overall mean moved from 0.518<!--v:accall:condition_A_v1_loss_es:01234--> to 0.527<!--v:accall:condition_A:01234-->. In the new
  results, 2<!--v:ble:condition_A:2:012--> runs among seeds 0-2 (3<!--v:ble:condition_A:2:01234--> among all five seeds) still have a best
  epoch of 2 or earlier. Conditions A and B use different patience values (30 and 20), as specified.
- **Condition B: the validation split does not measure transfer.** The 10% validation set comes from the same 8
  source subjects as the training data, so validation accuracy on it says little about accuracy on a new subject.
  In the console logs, subjects with near-chance test accuracy still reached clearly higher validation accuracy.
  Validation accuracy is not saved in `condition_B.csv`, so this observation is not checkable from the CSVs.
  Early stopping on this split cannot see how well the model transfers.
- **Condition B has a 100-epoch cap.** 5<!--v:bge:condition_B:95--> of the 27<!--v:rows:condition_B--> runs chose a best epoch of 95 or
  later, so they may have stopped improving only because of the cap. A longer budget was not tested.
- **In the one run inspected, D was under-trained at 30 epochs; D_long was added as a control.** The only run whose
  training loss was inspected is subject 3, seed 0, k=32 (console output of a smoke test, not saved in a CSV): D's final
  training loss after 30 epochs was 0.7955, against 1.39<!--v:ln:4--> for a uniform guess over four classes, so D was
  under-trained at 30 epochs in that run. No other run was inspected, so this is not shown for any other run or for D in
  general. D_long (the same model and data, 100 epochs) was added as a control for this possibility. It is higher than D
  by 0.0440<!--v:diff:D_long:D:32--> at k=32 but still well below C (difference 0.1215<!--v:diff:C_source:D_long:32-->).
  Longer training than 100 epochs and tuning D's learning rate were not tried, so the C-versus-D gap is not an upper
  bound on what training from scratch can do. C and D also differ in learning rate (1e-4 against 1e-3) and in
  initialization, so the comparison measures the whole recipe and not pretraining alone. With source normalization, C
  and D also differ in how the input is scaled.
- **Fixed-epoch fine-tuning without validation.** C and D train for a fixed 30 epochs with no validation split (k is too
  small) and use the final weights. The numbers of epochs and learning rates were not tuned.

## Decisions made after seeing session E results

The test set (session E) should not influence design choices. These decisions were made after looking at session E
accuracies, and they could have been influenced by them:

- the BatchNorm fix (diagnosed with a subject 1 test-accuracy comparison against CSP+LDA);
- the change of the early-stopping criterion after the first Condition A run (v1 results kept);
- the CSP+LDA baseline and D_long, added after seeing the lowest-accuracy subjects and weak D results (D_long's 100 epochs
  were fixed in advance, not tuned);
- the choice of which two comparisons count as main.

No hyperparameter was tuned on session E, and session E was used for training, normalization and epoch selection
nowhere. The effect of these decisions on the final numbers is not known.

## Leakage checks and reproducibility

- The checks hash trial arrays and test the split code. The Condition A checks test a **mirror** of the split in
  `run_condition_a.py` (`build_condition_a_split`), not that script's own code.
- Condition B checkpoints do not store a list of the source subjects. The check that a checkpoint was trained without
  the target subject compares the stored normalization statistics with statistics recomputed from the pool that excludes
  the target. It cannot inspect the weights.
- Reruns of the B, C and D_long models on a CPU reproduced the CSV accuracies to within 1e-6 (checked while saving
  predictions). Behaviour on a GPU was not tested. Exact package versions are in `requirements.txt`.

## Explainability

- **Approximate and method-dependent.** Gradient x input is one of several attribution methods and different methods can
  rank channels differently. It was not compared with others. It does not prove which signals the brain uses or that
  those channels cause the classification.
- **Attribution for Condition B is uninformative for subject 6; for other low-accuracy subjects it is not established.**
  The attribution uses correctly classified trials, which for a model at chance level are mostly lucky guesses. For
  subject 6, zeroing the top-5 channels raised B's accuracy in 3<!--v:eneg:B:6--> of 3 runs, which supports this for subject 6
  only. For subjects 2, 5 and 7 it raised accuracy in 0<!--v:eneg:B:2--> of 3, 0<!--v:eneg:B:5--> of 3 and 0<!--v:eneg:B:7--> of 3 runs, so that pattern was not seen
  there, but this check does not show that B's attribution is informative on those subjects.
- **Ablation check is weak for B.** Zeroing the top-5 channels reduced B's accuracy by 0.1355<!--v:edrop:B:top--> on average, against
  0.1226<!--v:edrop:B:rand--> for random channels, with the top-5 drop larger in 15<!--v:elarger:B--> of 27 runs. For C it was
  0.2135<!--v:edrop:C:top--> against 0.1732<!--v:edrop:C:rand-->, larger in 24<!--v:elarger:C--> of 27. The top channels are neighbours, so
  zeroing them removes a whole scalp region, and zeroing is itself an unusual input for the network.
- **No B versus C difference was found.** The sensorimotor share of the importance is 0.558<!--v:eshare:B--> for B and
  0.558<!--v:eshare:C--> for C (difference 0.0006<!--v:ediff-->, p = 1.0<!--v:ep-->). This is exploratory, based on 9 subjects, and
  absence of a difference here does not show the models use the same features.