# Future scope

Everything in this file is possible future work. None of it has been done, tested or claimed. The wording
"would", "could" and "should be tried" is deliberate. A number that comes from the result files carries an invisible
tag (`<!--v:...-->`) and is checked by `scripts/verify_numbers.py`. The current limits of the project are in
`docs/limitations.md`; the design that exists today is in `docs/method_summary.md`.

This list was written from the project's own limitations and from the "what would you do with more time" answer in
`docs/viva_notes.md`. It is not taken from any other plan. Techniques named here (filter-bank CSP, covariance-based alignment, domain-adaptation losses, integrated gradients, occlusion, DeepLIFT) are suggestions only and carry no citation yet [CITATION NEEDED].

## 1. Stronger statistics

- Run the planned five seeds for Conditions B, C, D and D_long (three were run, for time). More seeds make the
  seed-to-seed spread better estimated but add no subjects.
- Use more subjects and more datasets. With 9 subjects the Wilcoxon test cannot give a p-value below
  0.0039<!--v:minp:9-->, so only large and consistent effects can be detected. The same analysis on other motor imagery
  datasets would show whether the findings carry over.
- Name the main comparisons before running anything (pre-registration) and report effect sizes with bootstrap
  confidence intervals over subjects.

## 2. Fairer and stronger baselines

- Tune the from-scratch model with validation data only: more epochs than D_long, other learning rates, other
  regularization. D_long (100 epochs) is 0.1215<!--v:diff:C_source:D_long:32--> below C at k=32 on average, and it is not
  known how much of that gap a better-tuned from-scratch model would close.
- Tune and extend the classical baseline. CSP+LDA averages 0.5883<!--v:acc:csp--> over the 9 subjects, above
  within-subject EEGNet (0.5256<!--v:acc:A-->), and it was run with one fixed setting. Candidates are the number of CSP
  components, regularization, filter-bank CSP, and covariance-based methods with alignment that can also use other
  subjects' data.
- Try other compact networks (for example a shallow convolutional network) with the same protocol.

## 3. Better use of other subjects' data

- Choose or weight the source subjects, for example by similarity to the target, instead of using all 8 equally.
- Align the data of different subjects before training (for example covariance-based alignment), and try
  domain-adaptation losses during pretraining.
- Design a validation scheme for pretraining that holds out a whole source subject. The current 10% validation
  split comes from the same 8 subjects as the training data and is not a measure of transfer to a new person.
- Give Condition B a longer budget: 5<!--v:bge:condition_B:95--> of the 27<!--v:rows:condition_B--> runs picked a best epoch
  of 95 or later under the 100-epoch cap.
- Study the adaptation step itself: which layers to fine-tune (freezing the temporal block gave slightly lower accuracy than fine-tuning all layers, on average at all four values of k),
  the learning rate, the number of epochs, and early stopping inside the k trials by cross-validation. C at k=64
  averages 0.5207<!--v:acc:C_source:64-->, still below CSP+LDA, so there is room to study.

## 4. The subjects with the lowest accuracy

- Subjects 2, 5 and 6 have the lowest EEGNet accuracy in most conditions and also the lowest CSP+LDA accuracy. Their signal quality, the strength of
  the sensorimotor rhythms, and whether another frequency band or time window helps should be examined. Any such
  choice must be made on training data only, never on session E.

## 5. Online use

- All results are offline. A future study could feed trials one at a time, adapt as they arrive, and report accuracy
  against the number of calibration trials and against time, including latency.
- Evaluate across more than two sessions, to see how fast a model goes out of date between days.

## 6. Explainability

- Compare gradient x input with other attribution methods (integrated gradients, occlusion, DeepLIFT) and check whether
  they agree on the channel ranking.
- Make the ablation check stricter: remove spatially spread channels as well as neighbours, and use matched random
  sets. In the current check, zeroing the top-5 channels hurt B only slightly more than random channels
  (0.1355<!--v:edrop:B:top--> against 0.1226<!--v:edrop:B:rand--> mean accuracy drop).
- Restrict the analysis to subjects for whom the model is clearly above chance, and add more subjects. The
  sensorimotor share differs between B and C by only 0.0006<!--v:ediff-->, which with 9 subjects says little about
  whether the two models use different features.
- Compare attribution maps with CSP spatial patterns, and add attribution over frequency.

## 7. Engineering and reproducibility

- Save validation accuracy and loss curves, and per-trial predictions, for every run.
- Store the list of source subjects inside every Condition B checkpoint, so that the leakage check can read it
  instead of inferring it.
- Make `scripts/run_condition_a.py` call the shared split function that the leakage checks test, so that the check
  covers the code that actually runs and not a mirror of it.
- Test whether GPU runs reproduce the CPU results.