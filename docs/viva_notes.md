# Viva notes: 25 likely questions with short answers

Numbers marked with an invisible tag (`<!--v:...-->`) are checked against the CSV files by
`scripts/verify_numbers.py`. All results are test accuracy on the target subject's session E, averaged over seeds 0-2
within each subject and then over the 9 subjects. The full table is in `README.md`; caveats are in
`docs/limitations.md`.

**1. What is motor imagery?**
The person imagines a movement (here left hand, right hand, both feet, tongue) without moving. Imagined movement
is reported to change the EEG recorded over central (sensorimotor) areas; Ramoser et al. (2000) describe this for imagined
left- and right-hand movement. The mu and beta rhythms are commonly named as the frequency bands that carry this
information [CITATION NEEDED]. A classifier can learn to tell imagined movements apart from such EEG changes; how well it
does so on this dataset is what the results show.

**2. What data did you use?**
BCI Competition IV dataset 2a, loaded through MOABB (`BNCI2014_001`): 9 subjects, 22 EEG channels (the 3 EOG channels
are dropped), 250 Hz, two sessions recorded on different days, 288 trials per session with 72 per class. Session T is
for training and session E is for the final test. These facts are in the MOABB description of the dataset (`BNCI2014_001`) and in Tangermann et al. (2012); `scripts/inspect_data.py` checks the counts on the downloaded data.

**3. Why do subjects differ so much?**
Differences in head shape, electrode placement, signal quality and how well a person produces the imagery are commonly
given as reasons [CITATION NEEDED]. This project did not test those reasons. It only measures that accuracy differs between
subjects: in Condition B it ranges from 0.2442<!--v:subj:B:6--> (subject 6) to 0.6782<!--v:subj:B:3--> (subject 3).

**4. Why EEGNet?**
Lawhern et al. (2018) introduced EEGNet and describe it as a compact convolutional network, with few parameters, that is meant
to work across different brain-computer interface paradigms even when data are limited. The layers in braindecode's implementation are a
temporal convolution, a depthwise spatial convolution across the 22 channels and a separable convolution (see the
braindecode source). EEGNet is the model specified for this project (`AGENTS.md`); it is small enough to train on a CPU, and
a tested implementation is available in braindecode. No other network was compared.

**5. Why band-pass 4-38 Hz?**
The band 4-38 Hz is fixed by the project specification (`AGENTS.md`) and was not tuned. Frequencies in this range are
commonly used for motor imagery because the sensorimotor rhythms lie there [CITATION NEEDED], and a band-pass filter limits
slow drifts below the band and high-frequency noise above it (general signal-processing background [CITATION NEEDED]). The
same filter is used in every condition.

**6. Why the 0.5-2.5 s window after the cue?**
The window is fixed by the project specification (`AGENTS.md`) and was not tuned: 501 samples at 250 Hz, starting 0.5 s after
the cue. Skipping the first moments after the cue is commonly explained by the delay before imagery starts [CITATION NEEDED];
this was not tested here. In the MOABB description of the dataset the cue appears at t = 2 s and stays for 1.25 s, and the
subjects imagine the movement until t = 6 s, so the window lies inside the imagery period. The window is the same in every
condition, so conditions are comparable.

**7. Why normalize, and why only with training data?**
Z-scoring per channel is a common preprocessing step for neural networks [CITATION NEEDED]; this project did not compare it with training on unscaled data. If the mean and standard deviation were computed with test data, test
information would enter the model. So the statistics are fitted on training data only and then applied to validation and
test data. Which data defines the statistics depends on the condition (see `docs/method_summary.md`).

**8. What is leakage?**
Any path by which information about the test data reaches training: test trials in the training set, normalization
or early stopping using test data, or tuning on the test score. It can make results look better than they are.

**9. How did you check for leakage?**
`tests/` and `scripts/sanity_checks.py` hash every trial array and check: no trial of the target subject in Condition B's
training or validation set; fine-tuning trials come only from the target's session T and do not overlap the test trials;
normalization statistics equal statistics fitted on the training part only; the checkpoint's stored statistics equal those
recomputed from a pool that excludes the target; the same seed gives the same split and different seeds give different
ones. A self-test injects a leak and must catch it. Limits: the weights cannot be inspected, and the Condition A check
uses a mirror of its split (see `docs/limitations.md`).

**10. Why test on session E?**
The MOABB description of the dataset says the two sessions were recorded on different days, so a test on session E includes
whatever changes between days (this was not measured here). Session E is used once for the final evaluation of the reported
models and not for training, normalization or epoch selection; but see `docs/limitations.md` for design choices made after
seeing session E results.

**11. What are conditions A, B, C and D, and how do they compare?**
A trains within-subject: average accuracy 0.5256<!--v:acc:A-->. B trains on the other 8 subjects and tests on the new one
without adaptation: 0.4306<!--v:acc:B-->. C starts from B and fine-tunes on k target trials: 0.4968<!--v:acc:C_source:32--> at
k=32. D trains from scratch on the same k trials: 0.3313<!--v:acc:D:32--> at k=32. At k=32, C is higher than B for 9<!--v:npos:C_source:B:32--> of 9 subjects and higher than D for
9<!--v:npos:C_source:D:32--> of 9 subjects. C and D also differ in initialization and in learning rate (1e-4 against 1e-3), so
this compares training recipes, not pretraining alone.

**12. What does Condition B show?**
How far a model trained only on other people gets on a new person with no calibration. It averages 0.4306<!--v:acc:B-->, which
is above chance level (one in four) but below within-subject training, and it varies widely between subjects. These statements are about the means over subjects and are not true for every
subject: B is above A on subject 5 (0.2812<!--v:subj:B:5--> against 0.2581<!--v:subj:A:5-->), and B on subject 6 is at chance level
(0.2442<!--v:subj:B:6-->).

**13. What do C, D and D_long show?**
At k=32, C is 0.1215<!--v:diff:C_source:D_long:32--> above D_long (0.4968<!--v:acc:C_source:32--> against 0.3753<!--v:acc:D_long:32-->). C is higher
for 9<!--v:npos:C_source:D_long:32--> of 9 subjects, which gives the smallest possible p-value with 9 subjects, 0.0039<!--v:p:C_source:D_long:32-->.
At k=8, D is 0.2828<!--v:acc:D:8-->, close to chance, while C is 0.4772<!--v:acc:C_source:8-->. C is higher than D by 0.1944<!--v:diff:C_source:D:8--> at k=8. C and D_long differ in
initialization (pretrained against random weights) and in learning rate (1e-4 against 1e-3), and D_long was not tuned, so
this compares training recipes, not pretraining in isolation.

**14. Why D_long?**
With only 30 epochs D may simply be under-trained, which would exaggerate C's advantage. D_long trains the same model on the
same trials for 100 epochs. It is 0.0440<!--v:diff:D_long:D:32--> above D at k=32, against a C-minus-D gap of 0.1655<!--v:diff:C_source:D:32--> at k=32. That
suggests under-training may explain part of the gap, but this is an inference and not a tested result: D_long may itself
still be under-trained, so the share of the gap due to under-training is not known. Longer training and learning-rate tuning
for D were not tried.

**15. What do C_frozen and the source/target normalization show?**
C_frozen keeps the first temporal convolution and its batch norm fixed. It is slightly lower than C on average at all four
values of k. The mean difference C minus C_frozen (source normalization) is 0.0057<!--v:diff:C_source:C_frozen_source:8--> at k=8
(p = 0.25<!--v:p:C_source:C_frozen_source:8-->; C higher for 5<!--v:npos:C_source:C_frozen_source:8--> of 9 subjects), 0.0039<!--v:diff:C_source:C_frozen_source:16--> at k=16
(p = 0.094<!--v:p:C_source:C_frozen_source:16-->; 8<!--v:npos:C_source:C_frozen_source:16--> of 9), 0.0063<!--v:diff:C_source:C_frozen_source:32--> at k=32
(p = 0.0195<!--v:p:C_source:C_frozen_source:32-->; 7<!--v:npos:C_source:C_frozen_source:32--> of 9) and 0.0078<!--v:diff:C_source:C_frozen_source:64--> at k=64
(p = 0.0039<!--v:p:C_source:C_frozen_source:64-->; 9<!--v:npos:C_source:C_frozen_source:64--> of 9). The p-values are uncorrected and exploratory. So freezing was not
better than fine-tuning all layers in any of these comparisons, and the difference is small. Normalizing C's input with the
checkpoint's source statistics or with statistics refit on the k trials differs by -0.0005<!--v:diff:C_source:C_target:32--> at k=32
(p = 1.0<!--v:p:C_source:C_target:32-->): no difference was observed. With 9 subjects this does not show that the two options are
equivalent.

**16. Why CSP+LDA?**
CSP was described for single-trial EEG during imagined hand movement by Ramoser et al. (2000), and CSP followed by LDA is
commonly used as a classical baseline [CITATION NEEDED]. This project uses MNE-Python's CSP for four classes. It has few
settings (here 8 CSP components, fixed and not tuned) and acts as a
sanity anchor: it showed that the data, labels and sessions were fine when EEGNet first gave chance-level results. It
averages 0.5883<!--v:acc:csp-->, above EEGNet's within-subject 0.5256<!--v:acc:A-->, so EEGNet with 230 training trials is not better
than the classical method here.

**17. What was the BatchNorm bug?**
braindecode 2.0.0 builds EEGNet with BatchNorm momentum 0.01<!--v:bn_old-->. The running statistics used at test time then lag far
behind the weights, and the model predicted one class for dozens of epochs, giving chance-level accuracy. A standalone
diagnostic (`scripts/diagnose_a.py`) ruled out data problems with CSP+LDA and exposed the one-class behaviour. Setting the
momentum to 0.1<!--v:bn_new--> fixed it (`bn_momentum` in `src/models.py`).

**18. Why did you change the early stopping rule?**
After the BatchNorm fix, stopping on validation loss still chose a very early best epoch in several runs. I switched to
validation accuracy (ties by lower loss), patience 30, no stopping before epoch 30, and kept the old results in
`condition_A_v1_loss_es.csv`. Over five seeds the overall mean went from 0.518<!--v:accall:condition_A_v1_loss_es:01234--> to
0.527<!--v:accall:condition_A:01234-->. The decision was made after seeing session E results, which `docs/limitations.md` states.

**19. Why only three seeds, and why Wilcoxon?**
Five seeds were planned; three were run because Condition B takes several hours on a CPU. The unit of replication is the
subject (9 of them), so I used a paired Wilcoxon signed-rank test across subjects. With 9 subjects its smallest possible
p-value is 0.0039<!--v:minp:9-->, and it has low power.

**20. Which results are confirmatory?**
None are pre-registered. I singled out C vs D_long and C vs B at k=32 as the main comparisons, but only after seeing the first
summary. For those two the Bonferroni-adjusted p-value is 0.0078<!--v:bonf:C_source:D_long:32:2-->. All other tests are exploratory and
the uncorrected p-values should not be read as confirmed effects.

**21. Is there negative transfer?**
At k=32, C is below the zero-shot model B for 0<!--v:nneg:C_source:B:32--> of 9 subjects, so at k=32 adapting did not hurt any
subject relative to B (other values of k were not examined per subject). C is below the within-subject model A for
6<!--v:nneg:C_source:A:32--> of 9 subjects. The other three, where C is above A (3<!--v:npos:C_source:A:32--> of 9), are subjects 2, 5 and 6, the subjects
where A has its lowest accuracies (0.2917<!--v:subj:A:2-->, 0.2581<!--v:subj:A:5--> and 0.3391<!--v:subj:A:6-->). See `results/negative_transfer_k32.csv`.

**22. Why do subjects 2, 5 and 6 have the lowest accuracy?**
I do not know; this was not investigated. These three subjects have the lowest accuracy in most conditions (the three
lowest in A, B, D, D_long at k=32 and CSP+LDA), and accuracy is near chance (one in four) only in some cases, for example B on
subject 6 (0.2442<!--v:subj:B:6-->). EEGNet in Condition A gives 0.2917<!--v:subj:A:2-->, 0.2581<!--v:subj:A:5--> and
0.3391<!--v:subj:A:6-->, and CSP+LDA is also low (0.3958<!--v:subj:csp:2-->, 0.3785<!--v:subj:csp:5-->, 0.3889<!--v:subj:csp:6-->). One possible explanation, not tested here, is a weak or noisy
motor-imagery signal in these recordings.

**23. What did the explainability analysis show?**
This is an exploratory analysis (gradient x input on correctly classified session E trials). The summary numbers show a
modest concentration of importance on central and central-parietal channels in both B and C, led by CPz (0.081<!--v:eimp:B:CPz--> for B
and 0.079<!--v:eimp:C:CPz--> for C; the 22 channels sum to 1, so a uniform spread would give 0.045, which is 1/22), followed by C3, CP3 and
Cz. The share of importance on the sensorimotor group is 0.558<!--v:eshare:B--> for B and 0.558<!--v:eshare:C--> for C (0.5 if uniform), a
difference of 0.0006<!--v:ediff--> (p = 1.0<!--v:ep-->). Zeroing the top-5 channels hurt C more than random channels in
24<!--v:elarger:C--> of 27 runs, but B in only 15<!--v:elarger:B--> of 27. These are summary numbers only, not a visual reading of the maps. They
show no measured difference between B and C in this share, which with 9 subjects does not show that the two models use the
same features.

**24. What does the explainability result not mean?**
It does not show causality, that the brain uses these channels, or that B and C use identical features. Gradient x input is
approximate and method-dependent. B's attribution looks uninformative for subject 6: removing the top channels raised
accuracy in 3<!--v:eneg:B:6--> of 3 runs there. For subjects 2, 5 and 7 it did so in 0<!--v:eneg:B:2--> of 3, 0<!--v:eneg:B:5--> of 3 and 0<!--v:eneg:B:7--> of 3 runs, so that
specific pattern was not seen, but this check does not show that B's attribution is informative on those subjects either.
The top channels are neighbours, and there are 9 subjects in one dataset.

**25. What would you do with more time?**
Run all five seeds and more datasets; save validation accuracy and per-trial predictions for every run; tune EEGNet and the
from-scratch baseline with validation data only (including training D for longer); try alignment methods and other
pretraining sets; test other attribution methods such as integrated gradients and occlusion; use a larger cohort so that
statistical tests have more power; and pre-register the main comparisons before running.