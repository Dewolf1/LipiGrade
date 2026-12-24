# IndicRead Benchmark Evaluation Report

Total audited passages: **2474** (`test` split: **617**).

## Corpus Breakdown

| Language | Code | Passages | Docs | Tiers Present |
| --- | --- | ---: | ---: | --- |
| Bengali | `bn` | 174 | 91 | 1, 2, 3, 5 |
| Gujarati | `gu` | 181 | 84 | 1, 2, 3, 4, 5 |
| Hindi | `hi` | 406 | 178 | 1, 2, 3, 4, 5 |
| Kannada | `kn` | 332 | 160 | 1, 2, 3, 4, 5 |
| Malayalam | `ml` | 125 | 83 | 1, 2, 3, 5 |
| Marathi | `mr` | 381 | 173 | 1, 2, 3, 4, 5 |
| Odia | `or` | 196 | 93 | 1, 2, 3, 4, 5 |
| Punjabi | `pa` | 149 | 85 | 1, 2, 3, 5 |
| Tamil | `ta` | 188 | 94 | 1, 2, 3, 4, 5 |
| Telugu | `te` | 342 | 165 | 1, 2, 3, 4, 5 |

## Held-Out Test Split Performance

| Language | N (Docs) | Scorer | Spearman rho (95% CI) | Concordance | MAE | QWK |
| --- | ---: | --- | --- | ---: | ---: | ---: |
| **Bengali (`bn`)** | 42 (23) | `indicread_calibrated` | 0.893 [0.795, 0.931] | 0.955 | 0.365 | 0.918 |
|  |  | `hindi_readability_hgl` | 0.902 [0.782, 0.968] | 0.932 | — | — |
|  |  | `sinha_structural` | 0.877 [0.757, 0.928] | 0.942 | — | — |
|  |  | `length_only` | 0.878 [0.768, 0.929] | 0.943 | — | — |
| **Gujarati (`gu`)** | 45 (21) | `indicread_calibrated` | 0.932 [0.877, 0.950] | 0.968 | 0.434 | 0.863 |
|  |  | `hindi_readability_hgl` | 0.966 [0.931, 0.984] | 0.986 | — | — |
|  |  | `sinha_structural` | 0.930 [0.873, 0.956] | 0.977 | — | — |
|  |  | `length_only` | 0.863 [0.716, 0.939] | 0.936 | — | — |
| **Hindi (`hi`)** | 102 (45) | `indicread_calibrated` | 0.816 [0.711, 0.880] | 0.886 | 0.470 | 0.853 |
|  |  | `hindi_readability_hgl` | 0.790 [0.683, 0.856] | 0.873 | — | — |
|  |  | `sinha_structural` | 0.786 [0.678, 0.848] | 0.869 | — | — |
|  |  | `length_only` | 0.782 [0.686, 0.840] | 0.865 | — | — |
| **Kannada (`kn`)** | 89 (40) | `indicread_calibrated` | 0.760 [0.619, 0.855] | 0.856 | 0.576 | 0.820 |
|  |  | `hindi_readability_hgl` | 0.159 [0.000, 0.285] | 0.513 | — | — |
|  |  | `sinha_structural` | 0.736 [0.592, 0.832] | 0.842 | — | — |
|  |  | `length_only` | 0.741 [0.590, 0.833] | 0.844 | — | — |
| **Malayalam (`ml`)** | 32 (21) | `indicread_calibrated` | 0.779 [0.607, 0.874] | 0.892 | 0.803 | 0.695 |
|  |  | `hindi_readability_hgl` | 0.276 [0.000, 0.538] | 0.542 | — | — |
|  |  | `sinha_structural` | 0.811 [0.674, 0.879] | 0.923 | — | — |
|  |  | `length_only` | 0.784 [0.632, 0.867] | 0.906 | — | — |
| **Marathi (`mr`)** | 94 (42) | `indicread_calibrated` | 0.794 [0.679, 0.874] | 0.878 | 0.548 | 0.805 |
|  |  | `hindi_readability_hgl` | 0.683 [0.554, 0.787] | 0.795 | — | — |
|  |  | `sinha_structural` | 0.793 [0.675, 0.873] | 0.878 | — | — |
|  |  | `length_only` | 0.777 [0.655, 0.862] | 0.869 | — | — |
| **Odia (`or`)** | 48 (23) | `indicread_calibrated` | 0.811 [0.662, 0.890] | 0.878 | 0.532 | 0.823 |
|  |  | `hindi_readability_hgl` | 0.761 [0.547, 0.908] | 0.854 | — | — |
|  |  | `sinha_structural` | 0.668 [0.390, 0.873] | 0.827 | — | — |
|  |  | `length_only` | 0.669 [0.390, 0.881] | 0.837 | — | — |
| **Punjabi (`pa`)** | 35 (20) | `indicread_calibrated` | 0.805 [0.671, 0.853] | 0.889 | 0.619 | 0.851 |
|  |  | `hindi_readability_hgl` | 0.863 [0.778, 0.908] | 0.947 | — | — |
|  |  | `sinha_structural` | 0.831 [0.722, 0.877] | 0.915 | — | — |
|  |  | `length_only` | 0.807 [0.679, 0.855] | 0.892 | — | — |
| **Tamil (`ta`)** | 48 (25) | `indicread_calibrated` | 0.819 [0.679, 0.881] | 0.878 | 0.628 | 0.741 |
|  |  | `hindi_readability_hgl` | 0.000 [0.000, 0.000] | 0.500 | — | — |
|  |  | `sinha_structural` | 0.738 [0.579, 0.831] | 0.832 | — | — |
|  |  | `length_only` | 0.761 [0.614, 0.849] | 0.844 | — | — |
| **Telugu (`te`)** | 82 (41) | `indicread_calibrated` | 0.779 [0.654, 0.865] | 0.866 | 0.634 | 0.736 |
|  |  | `hindi_readability_hgl` | 0.444 [0.261, 0.591] | 0.621 | — | — |
|  |  | `sinha_structural` | 0.685 [0.523, 0.798] | 0.818 | — | — |
|  |  | `length_only` | 0.701 [0.554, 0.804] | 0.826 | — | — |
