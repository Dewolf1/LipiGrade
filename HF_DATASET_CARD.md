---
language:
- bn
- gu
- hi
- kn
- ml
- mr
- or
- pa
- ta
- te
license:
- cc-by-4.0
- cc-by-sa-4.0
license_name: split-per-file
license_details: "MIT applies to code only (src/, scripts/, tests/); data/storyweaver.jsonl and data/fresh_holdout_storyweaver.jsonl are CC BY 4.0; data/wikipedia.jsonl and data/fresh_holdout_wikipedia.jsonl are CC BY-SA 4.0."
configs:
- config_name: storyweaver
  license: cc-by-4.0
  data_files:
  - split: train
    path: data/storyweaver.jsonl
- config_name: wikipedia
  license: cc-by-sa-4.0
  data_files:
  - split: train
    path: data/wikipedia.jsonl
- config_name: holdout_storyweaver
  license: cc-by-4.0
  data_files:
  - split: test
    path: data/fresh_holdout_storyweaver.jsonl
- config_name: holdout_wikipedia
  license: cc-by-sa-4.0
  data_files:
  - split: test
    path: data/fresh_holdout_wikipedia.jsonl
multilinguality:
- multilingual
size_categories:
- 1K<n<10K
task_categories:
- text-classification
- text-scoring
tags:
- readability
- indic-languages
- unvalidated-proxies
- length-confound
pretty_name: IndicRead v0.1.0 (Draft Dataset Card)
---

# IndicRead (`v0.1.0` — Draft Dataset Card)

> **License Separation & Validation Disclosure:**
> - **`MIT` applies to code only (`src/`, `scripts/`, `tests/`, [LICENSE](LICENSE)).** Dataset files are distributed strictly split by upstream open license below.
> - **All 10 languages are `unvalidated` against human reading judgments (`0` completed human ratings).**
> - **Tiers `1`–`5` are difficulty proxies, not school class grades (`Class 1`–`12`):** Tiers `1–4` come from Pratham Books StoryWeaver editorial reading levels (`data/storyweaver.jsonl`, `CC BY 4.0`) and Tier `5` from Wikipedia lead sections (`data/wikipedia.jsonl`, `CC BY-SA 4.0`).
> - **Empirical caveats ([FINDINGS.md](FINDINGS.md)):** Pooling `Tier 5` with `Tiers 1–4` introduces a strong genre confound (`genre_only` $\rho = 0.687–0.964$); full-passage `Tiers 1–4` are length-confounded (`rho(word_count, tier) = 0.437–0.714`); on sentence-aligned `~60`-word fixed windows (`10–34` unique docs per qualifying language), ridge-calibrated `indicread` (`0.292–0.672`) shows **no detectable difference at this sample size** relative to `structural_formula` (`0.297–0.730`).
> - **Wikipedia attribution verified (`0` errors under `indicread audit --release`):** All `745/745` (`data/wikipedia.jsonl`) + `272/272` (`data/fresh_holdout_wikipedia.jsonl`) Wikipedia records carry verified `source_title`, `source_url`, pinned `revision_id`, `page_history_url`, and UTC `retrieved_at` ([data/wikipedia_attribution_audit.json](data/wikipedia_attribution_audit.json)).

## Per-File Distribution & License Table

| File | Config | License | Records | Splits | Attribution Completeness |
| --- | --- | --- | ---: | --- | --- |
| `data/storyweaver.jsonl` | `storyweaver` | `CC BY 4.0` | 1,729 | `train`, `dev`, `test` | Title, URL, author, attribution present (`1,729/1,729`) |
| `data/wikipedia.jsonl` | `wikipedia` | `CC BY-SA 4.0` | 745 | `train`, `dev`, `test` | Title, URL, `revision_id`, `page_history_url`, `retrieved_at` present (`745/745`; `726` matched + `19` re-extracted verbatim) |
| `data/fresh_holdout_storyweaver.jsonl` | `holdout_storyweaver` | `CC BY 4.0` | 40 | `test` | Title, URL, author, attribution present (`40/40`) |
| `data/fresh_holdout_wikipedia.jsonl` | `holdout_wikipedia` | `CC BY-SA 4.0` | 272 | `test` | Title, URL, `revision_id`, `page_history_url`, `retrieved_at` present (`272/272`; `267` matched + `5` re-extracted verbatim) |
| Software (`src/`, `scripts/`, `tests/`) | — | `MIT` *(code only)* | — | — | See [LICENSE](LICENSE) |

## Dataset Structure & Exclusions

- Combined main corpus (`data/storyweaver.jsonl` + `data/wikipedia.jsonl`): `2,474` passages (`train = 1,485`, `dev = 372`, `test = 617`) across 8 scripts (`hi`: 406, `mr`: 381, `te`: 342, `kn`: 332, `or`: 196, `ta`: 188, `gu`: 181, `bn`: 174, `pa`: 149, `ml`: 125).
- Combined fresh holdout (`data/fresh_holdout_storyweaver.jsonl` + `data/fresh_holdout_wikipedia.jsonl`): `312` disjoint passages (`0` doc overlap; spent/frozen).
- `annotations/`: unrated blind rating sheets, `30`-passage stratified overlap sheets, unreviewed per-script segmentation vectors (`51` words), and `RATING_PROTOCOL.md`.
- **DIKSHA (`REJECTED`):** Excluded after a 60-item `gu`/`kn` pilot found `0/60` clean Unicode extraction and `20/29` conflicting restrictive copyright headers inside API-`CC BY 4.0` `kn` PDFs.

## Primary Benchmark Results (Fixed `~60`-Word Windows, Tiers `1–4`)

| Language | Windows (Docs) | `word_count_only` | `mean_sentence_length` | `structural_formula` | `sinha_structural` | `indicread_calibrated` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `bn` | 31 (11) | -0.053 | 0.626 | 0.730 | 0.663 | 0.672 |
| `gu` | 37 (10) | -0.012 | 0.696 | 0.697 | 0.743 | 0.565 |
| `hi` | 116 (34) | 0.046 | 0.538 | 0.580 | 0.618 | 0.643 |
| `kn` | 96 (28) | 0.007 | 0.325 | 0.460 | 0.461 | 0.528 |
| `ml` | 13 (6) | `insufficient data` | — | — | — | — |
| `mr` | 118 (31) | -0.027 | 0.272 | 0.297 | 0.311 | 0.349 |
| `or` | 48 (13) | 0.002 | 0.265 | 0.340 | 0.288 | 0.292 |
| `pa` | 19 (8) | `insufficient data` | — | — | — | — |
| `ta` | 42 (12) | -0.202 | 0.139 | 0.339 | 0.359 | 0.294 |
| `te` | 95 (28) | 0.029 | 0.420 | 0.563 | 0.568 | 0.642 |
