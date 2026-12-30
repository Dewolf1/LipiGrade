# IndicRead Benchmark Evaluation Report

Total audited passages: **2474** (`test` split: **617**). All languages are **`unvalidated`** against human ratings.

## Corpus & Full-Passage Word Count Confound

| Language | Code | Passages (Docs) | Tiers Present | Full T1–4 `rho(word_count, tier)` | Test T1–4 `rho(word_count, tier)` | Unwindowed T1–4 Tag |
| --- | --- | ---: | --- | ---: | ---: | --- |
| Bengali | `bn` | 174 (91) | 1, 2, 3, 5 | 0.440 | 0.409 | length-confounded |
| Gujarati | `gu` | 181 (84) | 1, 2, 3, 4, 5 | 0.637 | 0.735 | length-confounded |
| Hindi | `hi` | 406 (178) | 1, 2, 3, 4, 5 | 0.490 | 0.502 | length-confounded |
| Kannada | `kn` | 332 (160) | 1, 2, 3, 4, 5 | 0.526 | 0.598 | length-confounded |
| Malayalam | `ml` | 125 (83) | 1, 2, 3, 5 | 0.119 | insufficient data | length-confounded |
| Marathi | `mr` | 381 (173) | 1, 2, 3, 4, 5 | 0.649 | 0.640 | length-confounded |
| Odia | `or` | 196 (93) | 1, 2, 3, 4, 5 | 0.437 | 0.378 | length-confounded |
| Punjabi | `pa` | 149 (85) | 1, 2, 3, 5 | 0.120 | insufficient data | length-confounded |
| Tamil | `ta` | 188 (94) | 1, 2, 3, 4, 5 | 0.714 | 0.751 | length-confounded |
| Telugu | `te` | 342 (165) | 1, 2, 3, 4, 5 | 0.581 | 0.652 | length-confounded |

## Primary Table: Length-Controlled Fixed-Window Evaluation (Tiers 1–4 Only, ~60w)

| Language | Windows (Docs) | Scorer | Spearman rho (95% CI) | Concordance |
| --- | ---: | --- | --- | ---: |
| **Bengali (`bn`)** | 31 (11) | `word_count_only` | -0.053 [-0.373, 0.290] | 0.475 |
|  |  | `mean_sentence_length` | 0.626 [0.358, 0.808] | 0.838 |
|  |  | `structural_formula` | 0.730 [0.505, 0.872] | 0.903 |
|  |  | `sinha_structural` | 0.663 [0.354, 0.861] | 0.863 |
|  |  | `indicread_calibrated` | 0.672 [0.415, 0.868] | 0.867 |
| **Gujarati (`gu`)** | 37 (10) | `word_count_only` | -0.012 [-0.361, 0.314] | 0.498 |
|  |  | `mean_sentence_length` | 0.696 [0.497, 0.827] | 0.820 |
|  |  | `structural_formula` | 0.697 [0.441, 0.851] | 0.831 |
|  |  | `sinha_structural` | 0.743 [0.504, 0.872] | 0.862 |
|  |  | `indicread_calibrated` | 0.565 [0.297, 0.783] | 0.766 |
| **Hindi (`hi`)** | 116 (34) | `word_count_only` | 0.046 [-0.153, 0.222] | 0.520 |
|  |  | `mean_sentence_length` | 0.538 [0.410, 0.647] | 0.736 |
|  |  | `structural_formula` | 0.580 [0.476, 0.670] | 0.754 |
|  |  | `sinha_structural` | 0.618 [0.516, 0.703] | 0.769 |
|  |  | `indicread_calibrated` | 0.643 [0.536, 0.726] | 0.784 |
| **Kannada (`kn`)** | 96 (28) | `word_count_only` | 0.007 [-0.214, 0.231] | 0.502 |
|  |  | `mean_sentence_length` | 0.325 [0.133, 0.488] | 0.644 |
|  |  | `structural_formula` | 0.460 [0.296, 0.601] | 0.705 |
|  |  | `sinha_structural` | 0.461 [0.294, 0.606] | 0.707 |
|  |  | `indicread_calibrated` | 0.528 [0.375, 0.649] | 0.739 |
| **Malayalam (`ml`)** | 13 (6) | `all` | insufficient data | — |
| **Marathi (`mr`)** | 118 (31) | `word_count_only` | -0.027 [-0.227, 0.148] | 0.487 |
|  |  | `mean_sentence_length` | 0.272 [0.096, 0.451] | 0.618 |
|  |  | `structural_formula` | 0.297 [0.090, 0.497] | 0.638 |
|  |  | `sinha_structural` | 0.311 [0.101, 0.487] | 0.644 |
|  |  | `indicread_calibrated` | 0.350 [0.148, 0.528] | 0.659 |
| **Odia (`or`)** | 48 (13) | `word_count_only` | 0.002 [-0.301, 0.284] | 0.501 |
|  |  | `mean_sentence_length` | 0.265 [-0.076, 0.542] | 0.612 |
|  |  | `structural_formula` | 0.340 [-0.048, 0.637] | 0.656 |
|  |  | `sinha_structural` | 0.288 [-0.033, 0.546] | 0.631 |
|  |  | `indicread_calibrated` | 0.292 [-0.021, 0.543] | 0.630 |
| **Punjabi (`pa`)** | 19 (8) | `all` | insufficient data | — |
| **Tamil (`ta`)** | 42 (12) | `word_count_only` | -0.202 [-0.484, 0.124] | 0.403 |
|  |  | `mean_sentence_length` | 0.139 [-0.145, 0.413] | 0.563 |
|  |  | `structural_formula` | 0.339 [0.049, 0.557] | 0.657 |
|  |  | `sinha_structural` | 0.359 [0.059, 0.583] | 0.675 |
|  |  | `indicread_calibrated` | 0.294 [-0.003, 0.507] | 0.633 |
| **Telugu (`te`)** | 95 (28) | `word_count_only` | 0.029 [-0.193, 0.258] | 0.511 |
|  |  | `mean_sentence_length` | 0.420 [0.240, 0.575] | 0.683 |
|  |  | `structural_formula` | 0.563 [0.400, 0.672] | 0.752 |
|  |  | `sinha_structural` | 0.568 [0.394, 0.686] | 0.763 |
|  |  | `indicread_calibrated` | 0.642 [0.531, 0.741] | 0.794 |

## Secondary (Unwindowed) Test Split: All Tiers & Tiers 1–4 Only (length-confounded)

| Language | N (Docs) | Scorer | All Tiers rho (95% CI) | T1–4 Only (length-confounded) rho (95% CI) | QWK |
| --- | ---: | --- | --- | --- | ---: |
| **Bengali (`bn`)** | 42 (23) | `indicread_calibrated` | 0.893 [0.795, 0.931] | 0.629 [0.302, 0.849] | 0.918 |
|  |  | `hindi_readability_hgl` | not applicable | not applicable | — |
|  |  | `sinha_structural` | 0.877 [0.757, 0.928] | 0.553 [0.130, 0.837] | — |
|  |  | `structural_formula` | 0.878 [0.768, 0.929] | 0.618 [0.238, 0.857] | — |
| **Gujarati (`gu`)** | 45 (21) | `indicread_calibrated` | 0.932 [0.877, 0.950] | 0.838 [0.659, 0.908] | 0.863 |
|  |  | `hindi_readability_hgl` | not applicable | not applicable | — |
|  |  | `sinha_structural` | 0.930 [0.873, 0.956] | 0.890 [0.788, 0.942] | — |
|  |  | `structural_formula` | 0.863 [0.716, 0.939] | 0.872 [0.756, 0.929] | — |
| **Hindi (`hi`)** | 102 (45) | `indicread_calibrated` | 0.816 [0.711, 0.880] | 0.667 [0.515, 0.768] | 0.853 |
|  |  | `hindi_readability_hgl` | 0.790 [0.683, 0.856] | 0.618 [0.462, 0.733] | — |
|  |  | `sinha_structural` | 0.786 [0.678, 0.848] | 0.613 [0.451, 0.723] | — |
|  |  | `structural_formula` | 0.782 [0.686, 0.840] | 0.613 [0.443, 0.732] | — |
| **Kannada (`kn`)** | 89 (40) | `indicread_calibrated` | 0.760 [0.619, 0.855] | 0.467 [0.248, 0.643] | 0.820 |
|  |  | `hindi_readability_hgl` | not applicable | not applicable | — |
|  |  | `sinha_structural` | 0.736 [0.592, 0.832] | 0.443 [0.218, 0.618] | — |
|  |  | `structural_formula` | 0.741 [0.590, 0.833] | 0.449 [0.237, 0.634] | — |
| **Malayalam (`ml`)** | 32 (21) | `indicread_calibrated` | 0.779 [0.607, 0.874] | insufficient data | 0.695 |
|  |  | `hindi_readability_hgl` | not applicable | not applicable | — |
|  |  | `sinha_structural` | 0.811 [0.674, 0.879] | insufficient data | — |
|  |  | `structural_formula` | 0.784 [0.632, 0.867] | insufficient data | — |
| **Marathi (`mr`)** | 94 (42) | `indicread_calibrated` | 0.794 [0.679, 0.874] | 0.580 [0.388, 0.735] | 0.805 |
|  |  | `hindi_readability_hgl` | not applicable | not applicable | — |
|  |  | `sinha_structural` | 0.793 [0.675, 0.873] | 0.575 [0.398, 0.736] | — |
|  |  | `structural_formula` | 0.776 [0.655, 0.862] | 0.554 [0.356, 0.727] | — |
| **Odia (`or`)** | 48 (23) | `indicread_calibrated` | 0.811 [0.662, 0.890] | 0.356 [-0.019, 0.674] | 0.823 |
|  |  | `hindi_readability_hgl` | not applicable | not applicable | — |
|  |  | `sinha_structural` | 0.668 [0.390, 0.873] | 0.347 [-0.011, 0.650] | — |
|  |  | `structural_formula` | 0.669 [0.390, 0.881] | 0.463 [0.120, 0.747] | — |
| **Punjabi (`pa`)** | 35 (20) | `indicread_calibrated` | 0.805 [0.671, 0.853] | insufficient data | 0.851 |
|  |  | `hindi_readability_hgl` | not applicable | not applicable | — |
|  |  | `sinha_structural` | 0.831 [0.722, 0.877] | insufficient data | — |
|  |  | `structural_formula` | 0.807 [0.679, 0.855] | insufficient data | — |
| **Tamil (`ta`)** | 48 (25) | `indicread_calibrated` | 0.819 [0.679, 0.881] | 0.444 [0.111, 0.666] | 0.741 |
|  |  | `hindi_readability_hgl` | not applicable | not applicable | — |
|  |  | `sinha_structural` | 0.738 [0.579, 0.831] | 0.331 [-0.071, 0.659] | — |
|  |  | `structural_formula` | 0.761 [0.614, 0.849] | 0.335 [-0.038, 0.614] | — |
| **Telugu (`te`)** | 82 (41) | `indicread_calibrated` | 0.779 [0.654, 0.865] | 0.593 [0.403, 0.747] | 0.736 |
|  |  | `hindi_readability_hgl` | not applicable | not applicable | — |
|  |  | `sinha_structural` | 0.685 [0.523, 0.798] | 0.472 [0.258, 0.652] | — |
|  |  | `structural_formula` | 0.701 [0.554, 0.804] | 0.496 [0.290, 0.657] | — |
