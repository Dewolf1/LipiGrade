# IndicRead Empirical Findings (`v0.1.0`)

All metrics below are computed deterministically from the frozen split corpus distribution (`data/storyweaver.jsonl` + `data/wikipedia.jsonl`: `2,474` passages; `test = 617`; `src/indicread/models/default_weights.json` unchanged from `v0.1-dev`) and saved in [data/validity_report.json](data/validity_report.json). **All 10 languages are `unvalidated` against human reading judgments (`0` completed human ratings).**

---

## Finding 1 — Genre Confound (`Tier 5` Wikipedia vs. `Tiers 1–4` StoryWeaver)

Pooling Wikipedia articles (`Tier 5`, `encyclopedic_informational`) with Pratham Books StoryWeaver stories (`Tiers 1–4`, `children_fiction`) inflates rank correlation across every language. A trivial binary domain indicator (`genre_only`: `5.0` for encyclopedic text, `2.0` otherwise) achieves `0.687–0.964` Spearman $\rho$ on the `test` split and `0.638–0.982` under parallel-grouped Leave-One-Language-Out (`LOLO`), often matching or beating the calibrated model. Within `Tiers 1–4` alone, domain shift vanishes (`genre_only = n/a`) and correlations drop substantially across languages (e.g., `or`: `0.811 -> 0.356`, `ta`: `0.819 -> 0.444`, `kn`: `0.760 -> 0.467`).

| Language | Test `N` (All / T1–4) | `genre_only` All Tiers $\rho$ [95% CI] | `indicread_calibrated` All Tiers $\rho$ [95% CI] | `indicread_calibrated` T1–4 Only (`length-confounded`) $\rho$ [95% CI] | LOLO All Tiers `genre_only` $\rho$ [95% CI] | LOLO All Tiers `calibrated` $\rho$ [95% CI] |
| --- | ---: | --- | --- | --- | --- | --- |
| `bn` | 42 / 25 | 0.904 [0.796, 0.965] | 0.893 [0.795, 0.931] | 0.629 [0.302, 0.849] | 0.828 [0.666, 0.911] | 0.839 [0.677, 0.913] |
| `gu` | 45 / 27 | 0.890 [0.774, 0.949] | 0.932 [0.877, 0.950] | 0.838 [0.659, 0.908] | 0.813 [0.691, 0.894] | 0.704 [0.502, 0.816] |
| `hi` | 102 / 84 | 0.687 [0.566, 0.776] | 0.816 [0.711, 0.880] | 0.667 [0.515, 0.768] | 0.638 [0.487, 0.747] | 0.726 [0.597, 0.833] |
| `kn` | 89 / 68 | 0.764 [0.657, 0.844] | 0.760 [0.619, 0.855] | 0.467 [0.248, 0.643] | 0.761 [0.643, 0.842] | 0.701 [0.538, 0.809] |
| `ml` | 32 / 13 | 0.964 [0.907, 0.993] | 0.779 [0.607, 0.874] | `insufficient data` | 0.982 [0.932, 1.000] | 0.832 [0.623, 0.945] |
| `mr` | 94 / 74 | 0.738 [0.606, 0.816] | 0.794 [0.679, 0.874] | 0.581 [0.388, 0.735] | 0.647 [0.522, 0.743] | 0.640 [0.491, 0.757] |
| `or` | 48 / 31 | 0.866 [0.756, 0.937] | 0.811 [0.662, 0.890] | 0.356 [-0.019, 0.674] | 0.867 [0.738, 0.933] | 0.792 [0.623, 0.894] |
| `pa` | 35 / 17 | 0.947 [0.872, 0.986] | 0.805 [0.671, 0.853] | `insufficient data` | 0.857 [0.729, 0.934] | 0.770 [0.573, 0.879] |
| `ta` | 48 / 30 | 0.875 [0.763, 0.942] | 0.819 [0.679, 0.881] | 0.444 [0.111, 0.666] | 0.873 [0.755, 0.941] | 0.673 [0.435, 0.836] |
| `te` | 82 / 64 | 0.747 [0.617, 0.834] | 0.779 [0.654, 0.865] | 0.593 [0.403, 0.747] | 0.640 [0.496, 0.738] | 0.674 [0.535, 0.770] |

**Limitations:**
- `Tier 5` contains only one register (`encyclopedic_informational`) from Wikipedia lead sections, while `Tiers 1–4` come exclusively from one platform (`data/storyweaver.jsonl`). Topic, register, and readability cannot be disentangled across the Tier 4/5 boundary.
- `ml` and `pa` lack `Tier 4` completely and have tiny `Tier 3` counts (`N = 4` and `N = 3` in `data/storyweaver.jsonl`), leaving zero-shot LOLO and `test` T1–4 with `insufficient data`.

---

## Finding 2 — Length Confound (`rho(word_count, tier)` on Full Passages)

Within StoryWeaver `Tiers 1–4` (`data/storyweaver.jsonl`), passage total word count (`word_count_only`) correlates strongly with editorial tier in all 8 languages that span Tiers 1–3/4 (`0.437–0.714` on all splits; `0.378–0.751` on `test`). Across all tiers (`1–5`), Wikipedia lead excerpts were capped around intermediate word lengths, making full-passage `word_count` look flat or negative (`-0.248` to `0.223`) and masking the length confound inside `Tiers 1–4`. Controlling linearly for average sentence length (`ASL`), average word length (`AWL`), and `log(1 + word_count)` on unwindowed `test` T1–4 yields low residual correlation across all 8 qualifying languages (`-0.106` to `0.327`).

What this partial correlation **does and does not show**: `Partial (ctrl ASL, AWL, log word count)` shows that once surface sentence/word length and log passage word count are linearly partialled out of both `predicted_score` and `difficulty_tier`, the remaining akshara/conjunct/matra weights in `indicread_calibrated` add little incremental linear rank association (`-0.106` to `0.327`); it does **not** show that `ASL` and `AWL` lack readability signal (since they absorb much of the structural correlation tracked by `structural_formula`), nor does it test nonlinear effects or human reading difficulty ratings.

| Language | Full T1–4 `N` (Docs) | Full T1–4 `rho(wc, tier)` [95% CI] | Full All-Tiers `rho(wc, tier)` [95% CI] | Test T1–4 `rho(wc, tier)` [95% CI] (`length-confounded`) | Test T1–4 `calibrated` Partial (ctrl ASL, AWL, log word count) |
| --- | ---: | --- | --- | --- | ---: |
| `bn` | 99 (42) | 0.440 [0.241, 0.586] | -0.088 [-0.236, 0.048] | 0.409 [-0.040, 0.774] | 0.315 |
| `gu` | 106 (40) | 0.637 [0.502, 0.753] | -0.098 [-0.258, 0.064] | 0.735 [0.502, 0.880] | 0.327 |
| `hi` | 331 (134) | 0.490 [0.393, 0.582] | 0.176 [0.075, 0.278] | 0.502 [0.308, 0.660] | 0.254 |
| `kn` | 257 (110) | 0.526 [0.403, 0.615] | 0.064 [-0.043, 0.191] | 0.598 [0.353, 0.760] | 0.075 |
| `ml` | 50 (27) | 0.119 [-0.189, 0.410] | -0.248 [-0.425, -0.038] | `insufficient data` (`N=13`) | — |
| `mr` | 306 (128) | 0.649 [0.574, 0.714] | 0.179 [0.061, 0.298] | 0.640 [0.411, 0.789] | 0.016 |
| `or` | 126 (51) | 0.437 [0.252, 0.571] | -0.216 [-0.348, -0.074] | 0.378 [-0.079, 0.743] | 0.157 |
| `pa` | 74 (35) | 0.120 [-0.130, 0.378] | -0.066 [-0.232, 0.097] | `insufficient data` (`N=17`) | — |
| `ta` | 113 (47) | 0.714 [0.611, 0.791] | -0.113 [-0.272, 0.029] | 0.751 [0.590, 0.844] | -0.106 |
| `te` | 267 (116) | 0.581 [0.477, 0.668] | 0.097 [-0.016, 0.210] | 0.652 [0.480, 0.767] | 0.225 |

**Limitations:**
- StoryWeaver editorial levels reflect whole-book target bands where higher levels naturally produce longer books; full-passage metrics conflate total word count with syntactic/lexical complexity.
- On `ml` (`T4=0, T3=4`) and `pa` (`T4=0, T3=3`), sparse tier range compresses `word_count` variance (`rho = 0.119`, `0.120`).

---

## Finding 3 — Primary Fixed-Window Evaluation: No Detectable Difference at This Sample Size

Slicing `test`-split StoryWeaver passages (`Tiers 1–4`) into disjoint sentence-aligned `~60`-word windows (`45–75`w nominal, median `59–60`w) removes passage length (`word_count_only` $\rho \in [-0.202, 0.046]$, every 95% CI spanning `0`). Across the 8 languages meeting minimum thresholds (`N >= 20` windows, `tiers >= 3`), ridge-calibrated `indicread` (`0.292–0.672`) shows **no detectable difference at this sample size** relative to `structural_formula` (`0.297–0.730`), `sinha_structural` (`0.288–0.743`), or `mean_sentence_length` (`0.139–0.696`): 95% bootstrap CIs overlap widely across every language, with `calibrated` point estimates higher in `hi`, `kn`, `mr`, `te` and lower in `bn`, `gu`, `or`, `ta`. Under parallel-grouped LOLO within `Tiers 1–4`, `calibrated` (`0.221–0.626`) likewise falls within overlapping CIs of unwindowed length baselines.

| Language | Windowed Docs (`Test Docs`) | Windows `N` | `word_count_only` [95% CI] | `mean_sentence_length` [95% CI] | `structural_formula` [95% CI] | `sinha_structural` [95% CI] | `indicread_calibrated` [95% CI] | LOLO T1–4 `calibrated` [95% CI] (`LOLO Docs`) |
| --- | ---: | ---: | --- | --- | --- | --- | --- | --- |
| `bn` | 11 (`11`) | 31 | -0.053 [-0.373, 0.290] | 0.626 [0.358, 0.808] | 0.730 [0.505, 0.872] | 0.663 [0.354, 0.861] | 0.672 [0.415, 0.868] | 0.549 [0.258, 0.750] (`15`) |
| `gu` | 10 (`10`) | 37 | -0.012 [-0.361, 0.314] | 0.696 [0.497, 0.827] | 0.697 [0.441, 0.851] | 0.743 [0.504, 0.872] | 0.565 [0.297, 0.783] | 0.221 [-0.049, 0.458] (`16`) |
| `hi` | 34 (`34`) | 116 | 0.046 [-0.153, 0.222] | 0.538 [0.410, 0.647] | 0.580 [0.476, 0.670] | 0.618 [0.516, 0.703] | 0.643 [0.536, 0.726] | 0.553 [0.372, 0.695] (`32`) |
| `kn` | 28 (`28`) | 96 | 0.007 [-0.214, 0.231] | 0.325 [0.133, 0.488] | 0.460 [0.296, 0.601] | 0.461 [0.294, 0.606] | 0.528 [0.375, 0.649] | 0.323 [0.121, 0.514] (`29`) |
| `ml` | 6 (`6`) | 13 | `insufficient data` | `insufficient data` | `insufficient data` | `insufficient data` | `insufficient data` | `insufficient data` (`7`w) |
| `mr` | 31 (`31`) | 118 | -0.027 [-0.227, 0.148] | 0.272 [0.096, 0.451] | 0.297 [0.090, 0.497] | 0.311 [0.101, 0.487] | 0.349 [0.148, 0.528] | 0.417 [0.239, 0.573] (`33`) |
| `or` | 13 (`13`) | 48 | 0.002 [-0.301, 0.284] | 0.265 [-0.076, 0.542] | 0.340 [-0.048, 0.637] | 0.288 [-0.033, 0.546] | 0.292 [-0.021, 0.543] | 0.626 [0.382, 0.804] (`12`) |
| `pa` | 8 (`8`) | 19 | `insufficient data` | `insufficient data` | `insufficient data` | `insufficient data` | `insufficient data` | `insufficient data` (`26`w, `2` tiers) |
| `ta` | 12 (`13`) | 42 | -0.202 [-0.484, 0.124] | 0.139 [-0.145, 0.413] | 0.339 [0.049, 0.557] | 0.359 [0.059, 0.583] | 0.294 [-0.003, 0.507] | 0.483 [0.155, 0.699] (`10`) |
| `te` | 28 (`29`) | 95 | 0.029 [-0.193, 0.258] | 0.420 [0.240, 0.575] | 0.563 [0.400, 0.672] | 0.568 [0.394, 0.686] | 0.642 [0.531, 0.741] | 0.461 [0.308, 0.596] (`30`) |

**Power Note & Limitations:**
- Effective sample size is constrained by **unique StoryWeaver documents per language** (`10–13` docs in `gu`, `bn`, `ta`, `or`; `28–34` docs in `kn`, `te`, `mr`, `hi`; and only `6` and `8` docs in `ml` and `pa`, triggering `insufficient data`), because multiple windows drawn from the same story share author style and tier. With `10–34` independent documents, `95%` bootstrap CIs span roughly `0.19–0.68` Spearman units, giving adequate statistical power only for large $\rho$ differences (`~0.25+`), not subtle differences between structural and akshara features.
- `indicread_calibrated` (`src/indicread/models/default_weights.json`) was trained on full unwindowed passages rather than fixed-length windows; weights were frozen at `v0.1-dev` to prevent test tuning.
- Without completed human ratings (`0` rated items), low correlations in `mr` (`0.349`), `or` (`0.292`), and `ta` (`0.294`) may also reflect coarse publisher level boundaries on short `~60`-word excerpts.
