# Summary table (seeds [0, 1, 2], n=9 subjects)

Test accuracy on target session E. Each subject's accuracy is first averaged over seeds; mean and std are then taken across subjects (std excludes seed-to-seed spread, shown as mean_seed_std). For A and B, k is not defined and train_trials is the median training-set size.

| condition | k | train_trials | n_subjects | mean_accuracy | std_accuracy | mean_seed_std | mean_kappa |
|---|---|---|---|---|---|---|---|
| A (within-subject) | - | 230 | 9 | 0.5256 | 0.2073 | 0.0366 | 0.3675 |
| B (zero-shot LOSO) | - | 4147 | 9 | 0.4306 | 0.1743 | 0.0185 | 0.2407 |
| C (source norm) | 8 | 8 | 9 | 0.4772 | 0.1473 | 0.0251 | 0.3030 |
| C (source norm) | 16 | 16 | 9 | 0.4889 | 0.1621 | 0.0310 | 0.3186 |
| C (source norm) | 32 | 32 | 9 | 0.4968 | 0.1656 | 0.0248 | 0.3290 |
| C (source norm) | 64 | 64 | 9 | 0.5207 | 0.1672 | 0.0163 | 0.3609 |
| C (target norm) | 8 | 8 | 9 | 0.4757 | 0.1436 | 0.0251 | 0.3009 |
| C (target norm) | 16 | 16 | 9 | 0.4911 | 0.1624 | 0.0305 | 0.3215 |
| C (target norm) | 32 | 32 | 9 | 0.4973 | 0.1610 | 0.0243 | 0.3297 |
| C (target norm) | 64 | 64 | 9 | 0.5228 | 0.1668 | 0.0147 | 0.3637 |
| C_frozen (source norm) | 8 | 8 | 9 | 0.4716 | 0.1461 | 0.0251 | 0.2954 |
| C_frozen (source norm) | 16 | 16 | 9 | 0.4851 | 0.1598 | 0.0278 | 0.3134 |
| C_frozen (source norm) | 32 | 32 | 9 | 0.4905 | 0.1620 | 0.0273 | 0.3206 |
| C_frozen (source norm) | 64 | 64 | 9 | 0.5129 | 0.1647 | 0.0173 | 0.3505 |
| C_frozen (target norm) | 8 | 8 | 9 | 0.4706 | 0.1420 | 0.0263 | 0.2941 |
| C_frozen (target norm) | 16 | 16 | 9 | 0.4869 | 0.1594 | 0.0295 | 0.3158 |
| C_frozen (target norm) | 32 | 32 | 9 | 0.4913 | 0.1575 | 0.0249 | 0.3217 |
| C_frozen (target norm) | 64 | 64 | 9 | 0.5150 | 0.1641 | 0.0167 | 0.3534 |
| D (from scratch) | 8 | 8 | 9 | 0.2828 | 0.0336 | 0.0277 | 0.0437 |
| D (from scratch) | 16 | 16 | 9 | 0.2840 | 0.0438 | 0.0336 | 0.0453 |
| D (from scratch) | 32 | 32 | 9 | 0.3313 | 0.0634 | 0.0522 | 0.1084 |
| D (from scratch) | 64 | 64 | 9 | 0.3760 | 0.1198 | 0.0383 | 0.1680 |
| D_long (from scratch, longer) | 8 | 8 | 9 | 0.3085 | 0.0575 | 0.0381 | 0.0780 |
| D_long (from scratch, longer) | 16 | 16 | 9 | 0.3216 | 0.0701 | 0.0407 | 0.0955 |
| D_long (from scratch, longer) | 32 | 32 | 9 | 0.3753 | 0.0955 | 0.0553 | 0.1670 |
| D_long (from scratch, longer) | 64 | 64 | 9 | 0.4135 | 0.1269 | 0.0414 | 0.2179 |
| CSP+LDA (reference) | - | - | 9 | 0.5883 | 0.1648 | - | 0.4511 |

## Per-subject accuracy at k=32

A, B and CSP+LDA do not depend on k. ± is the std across seeds.

| subject | A (within-subject) | B (zero-shot LOSO) | C (source norm) | C (target norm) | C_frozen (source norm) | C_frozen (target norm) | D (from scratch) | D_long (from scratch, longer) | CSP+LDA |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 0.6956 ± 0.0157 | 0.5891 ± 0.0053 | 0.6308 ± 0.0040 | 0.6354 ± 0.0092 | 0.6238 ± 0.0072 | 0.6285 ± 0.0211 | 0.3889 ± 0.1188 | 0.5035 ± 0.0853 | 0.7049 |
| 2 | 0.2917 ± 0.0789 | 0.2894 ± 0.0164 | 0.2975 ± 0.0261 | 0.3160 ± 0.0276 | 0.2928 ± 0.0283 | 0.3137 ± 0.0200 | 0.2662 ± 0.0295 | 0.2789 ± 0.0145 | 0.3958 |
| 3 | 0.7581 ± 0.0382 | 0.6782 ± 0.0072 | 0.7431 ± 0.0125 | 0.7361 ± 0.0092 | 0.7326 ± 0.0139 | 0.7269 ± 0.0072 | 0.3565 ± 0.0387 | 0.4410 ± 0.0297 | 0.7361 |
| 4 | 0.4537 ± 0.0157 | 0.3206 ± 0.0209 | 0.3900 ± 0.0221 | 0.3900 ± 0.0191 | 0.3912 ± 0.0171 | 0.3889 ± 0.0184 | 0.3391 ± 0.0251 | 0.3484 ± 0.0429 | 0.5486 |
| 5 | 0.2581 ± 0.0087 | 0.2812 ± 0.0174 | 0.3287 ± 0.0100 | 0.3380 ± 0.0212 | 0.3310 ± 0.0106 | 0.3345 ± 0.0191 | 0.2650 ± 0.0679 | 0.2616 ± 0.0556 | 0.3785 |
| 6 | 0.3391 ± 0.0087 | 0.2442 ± 0.0191 | 0.3970 ± 0.0315 | 0.3958 ± 0.0361 | 0.3854 ± 0.0409 | 0.3877 ± 0.0351 | 0.2697 ± 0.0299 | 0.2812 ± 0.0250 | 0.3889 |
| 7 | 0.4595 ± 0.1385 | 0.3044 ± 0.0112 | 0.4120 ± 0.0506 | 0.3970 ± 0.0522 | 0.4086 ± 0.0473 | 0.3981 ± 0.0515 | 0.3009 ± 0.0289 | 0.3553 ± 0.0506 | 0.6250 |
| 8 | 0.7199 ± 0.0106 | 0.6319 ± 0.0455 | 0.6887 ± 0.0197 | 0.6782 ± 0.0122 | 0.6771 ± 0.0228 | 0.6667 ± 0.0180 | 0.3426 ± 0.0715 | 0.3912 ± 0.1065 | 0.7639 |
| 9 | 0.7546 ± 0.0140 | 0.5359 ± 0.0231 | 0.5833 ± 0.0467 | 0.5891 ± 0.0323 | 0.5718 ± 0.0578 | 0.5764 ± 0.0331 | 0.4525 ± 0.0591 | 0.5162 ± 0.0874 | 0.7535 |
| mean over subjects | 0.5256 | 0.4306 | 0.4968 | 0.4973 | 0.4905 | 0.4913 | 0.3313 | 0.3753 | 0.5883 |

## Negative transfer at k=32 (C = source norm)

| subject | A | B | C | C_seedstd | D | C_minus_B | C_minus_A | C_minus_D | flags |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 0.6956 | 0.5891 | 0.6308 | 0.0040 | 0.3889 | 0.0417 | -0.0648 | 0.2419 | C<A (below within-subject) |
| 2 | 0.2917 | 0.2894 | 0.2975 | 0.0261 | 0.2662 | 0.0081 | 0.0058 | 0.0312 | none |
| 3 | 0.7581 | 0.6782 | 0.7431 | 0.0125 | 0.3565 | 0.0648 | -0.0150 | 0.3866 | C<A (below within-subject) |
| 4 | 0.4537 | 0.3206 | 0.3900 | 0.0221 | 0.3391 | 0.0694 | -0.0637 | 0.0509 | C<A (below within-subject) |
| 5 | 0.2581 | 0.2812 | 0.3287 | 0.0100 | 0.2650 | 0.0475 | 0.0706 | 0.0637 | none |
| 6 | 0.3391 | 0.2442 | 0.3970 | 0.0315 | 0.2697 | 0.1528 | 0.0579 | 0.1273 | none |
| 7 | 0.4595 | 0.3044 | 0.4120 | 0.0506 | 0.3009 | 0.1076 | -0.0475 | 0.1111 | C<A (below within-subject) |
| 8 | 0.7199 | 0.6319 | 0.6887 | 0.0197 | 0.3426 | 0.0567 | -0.0312 | 0.3461 | C<A (below within-subject) |
| 9 | 0.7546 | 0.5359 | 0.5833 | 0.0467 | 0.4525 | 0.0475 | -0.1713 | 0.1308 | C<A (below within-subject) |

## Statistics

Wilcoxon signed-rank, two-sided, paired across n=9 subjects. With 9 pairs and no zero differences the smallest attainable exact two-sided p-value is 2/2^9 = 0.003906. Power is low: only large, consistent differences can reach small p-values. stats.csv holds 20 tests with computed p-values; p_value is UNCORRECTED, and p_bonferroni multiplies by 20 (family = all rows in stats.csv). The Bonferroni threshold 0.05/20 = 0.002500 is BELOW the smallest attainable p, so no test in this family can pass a Bonferroni correction. About 1.0 of 20 uncorrected tests would fall below 0.05 by chance if every null were true. The comparisons are not independent (shared C and D data across k), so treat all p-values as descriptive.

MAIN COMPARISONS (both at k=32): C_source vs D_long and C_source vs B. Every other test in stats.csv (other k, C vs D, C vs C_frozen, C_source vs C_target) is EXPLORATORY. These two were named after the first summary output had been seen, so this marks emphasis and is not a pre-registration. For the two main tests, p_bonferroni_main_family multiplies p by 2 (threshold 0.05/2 = 0.0250; the smallest attainable p with n=9 is 0.0039, so a corrected result is possible). The exploratory rows make no multiplicity claim beyond the p_bonferroni column (family of 20 tests).

| k | comparison | role | n | mean_diff | p_value | p_bonferroni | min_possible_p_exact |
|---|---|---|---|---|---|---|---|
| 8 | C_source vs D | exploratory | 9 | 0.1944 | 0.0039 | 0.0781 | 0.0039 |
| 8 | C_source vs D_long | exploratory | 9 | 0.1687 | 0.0039 | 0.0781 | 0.0039 |
| 8 | C_source vs B | exploratory | 9 | 0.0467 | 0.0078 | 0.1562 | 0.0039 |
| 8 | C_source vs C_target | exploratory | 9 | 0.0015 | 0.6523 | 1.0000 | 0.0039 |
| 8 | C_source vs C_frozen_source | exploratory | 9 | 0.0057 | 0.2500 | 1.0000 | 0.0039 |
| 16 | C_source vs D | exploratory | 9 | 0.2050 | 0.0039 | 0.0781 | 0.0039 |
| 16 | C_source vs D_long | exploratory | 9 | 0.1673 | 0.0039 | 0.0781 | 0.0039 |
| 16 | C_source vs B | exploratory | 9 | 0.0584 | 0.0039 | 0.0781 | 0.0039 |
| 16 | C_source vs C_target | exploratory | 9 | -0.0022 | 0.6406 | 1.0000 | 0.0078 |
| 16 | C_source vs C_frozen_source | exploratory | 9 | 0.0039 | 0.0938 | 1.0000 | 0.0039 |
| 32 | C_source vs D | exploratory | 9 | 0.1655 | 0.0039 | 0.0781 | 0.0039 |
| 32 | C_source vs D_long | main | 9 | 0.1215 | 0.0039 | 0.0781 | 0.0039 |
| 32 | C_source vs B | main | 9 | 0.0662 | 0.0039 | 0.0781 | 0.0039 |
| 32 | C_source vs C_target | exploratory | 9 | -0.0005 | 1.0000 | 1.0000 | 0.0078 |
| 32 | C_source vs C_frozen_source | exploratory | 9 | 0.0063 | 0.0195 | 0.3906 | 0.0039 |
| 64 | C_source vs D | exploratory | 9 | 0.1447 | 0.0039 | 0.0781 | 0.0039 |
| 64 | C_source vs D_long | exploratory | 9 | 0.1073 | 0.0039 | 0.0781 | 0.0039 |
| 64 | C_source vs B | exploratory | 9 | 0.0901 | 0.0039 | 0.0781 | 0.0039 |
| 64 | C_source vs C_target | exploratory | 9 | -0.0021 | 0.1406 | 1.0000 | 0.0078 |
| 64 | C_source vs C_frozen_source | exploratory | 9 | 0.0078 | 0.0039 | 0.0781 | 0.0039 |

## Integrity

INTEGRITY: rows used/expected: A 27/27, B 27/27, C_source 108/108, C_target 108/108, C_frozen_source 108/108, C_frozen_target 108/108, D 108/108, D_long 108/108; missing combinations: 0; rows ignored by the seed filter: {'A': 18}
