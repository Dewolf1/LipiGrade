# IndicRead Data Card (`DATA_CARD.md`)

> **Resource Framing, Licensing & Limitations (`v0.1.0`):**
> - **All 10 languages (`bn`, `gu`, `hi`, `kn`, `ml`, `mr`, `or`, `pa`, `ta`, `te`) carry `0` completed human ratings and are `unvalidated`.**
> - **MIT applies to code only (`src/`, `scripts/`, `tests/`).** Corpus text files are split strictly by license:
>   - `data/storyweaver.jsonl` (`1,729` records) & `data/fresh_holdout_storyweaver.jsonl` (`40` records): **`CC BY 4.0`**
>   - `data/wikipedia.jsonl` (`745` records) & `data/fresh_holdout_wikipedia.jsonl` (`272` records): **`CC BY-SA 4.0`**
> - Tiers `1`–`4` (StoryWeaver editorial levels) and Tier `5` (Wikipedia encyclopedic prose) are **coarse difficulty proxies**, **not** school grades (`Class 1`–`12`) or psychometric ground truth.
> - **Length confound:** Full-passage word count (`word_count_only`) correlates with Tiers `1–4` at `rho = 0.437–0.714` (`all` splits) and `0.378–0.751` (`test`). Unwindowed Tiers `1–4` cells are marked **`length-confounded`**.
> - **Length-controlled fiction finding:** On disjoint sentence-aligned `~60`-word windows within StoryWeaver Tiers `1–4` (only `6–34` unique documents per language), ridge-calibrated `indicread` shows **no detectable difference at this sample size** relative to `structural_formula`, `sinha_structural`, or `mean_sentence_length` ([FINDINGS.md](FINDINGS.md)).

---

## 1. Split Distribution & Counts (Frozen `v0.1.0`)

| File | License | Scope | Records | Splits |
| --- | --- | --- | ---: | --- |
| `data/storyweaver.jsonl` | `CC BY 4.0` | StoryWeaver Tiers `1–4` (`pb-source`) | 1,729 | `train`, `dev`, `test` |
| `data/wikipedia.jsonl` | `CC BY-SA 4.0` | Wikipedia Tier `5` | 745 | `train`, `dev`, `test` |
| `data/fresh_holdout_storyweaver.jsonl` | `CC BY 4.0` | Disjoint StoryWeaver holdout (spent) | 40 | `test` |
| `data/fresh_holdout_wikipedia.jsonl` | `CC BY-SA 4.0` | Disjoint Wikipedia holdout (spent) | 272 | `test` |

| Language | Script | Status | `storyweaver.jsonl` (T1 / T2 / T3 / T4) | `wikipedia.jsonl` (T5) | Full T1–4 `rho(wc, tier)` [95% CI] | Test T1–4 `rho(wc, tier)` [95% CI] | Primary Fixed-Window T1–4 | Holdout (`SW` / `WP`, Spent) |
| --- | --- | --- | ---: | ---: | --- | --- | --- | ---: |
| Hindi (`hi`) | Devanagari | `unvalidated` | 331 (68 / 155 / 87 / 21) | 75 | 0.490 [0.393, 0.582] | 0.502 [0.308, 0.660] | 116w (`34` docs) | 13 / 30 |
| Marathi (`mr`) | Devanagari | `unvalidated` | 306 (62 / 144 / 76 / 24) | 75 | 0.649 [0.574, 0.714] | 0.640 [0.411, 0.789] | 118w (`31` docs) | 0 / 30 |
| Telugu (`te`) | Telugu | `unvalidated` | 267 (54 / 121 / 62 / 30) | 75 | 0.581 [0.477, 0.668] | 0.652 [0.480, 0.767] | 95w (`28` docs) | 10 / 25 |
| Kannada (`kn`) | Kannada | `unvalidated` | 257 (53 / 123 / 66 / 15) | 75 | 0.526 [0.403, 0.615] | 0.598 [0.353, 0.760] | 96w (`28` docs) | 0 / 30 |
| Odia (`or`) | Odia | `unvalidated` | 126 (23 / 73 / 24 / 6) | 70 | 0.437 [0.252, 0.571] | 0.378 [-0.079, 0.743] | 48w (`13` docs) | 5 / 16 |
| Tamil (`ta`) | Tamil | `unvalidated` | 113 (15 / 48 / 41 / 9) | 75 | 0.714 [0.611, 0.791] | 0.751 [0.590, 0.844] | 42w (`12` docs) | 3 / 30 |
| Gujarati (`gu`) | Gujarati | `unvalidated` | 106 (16 / 42 / 36 / 12) | 75 | 0.637 [0.502, 0.753] | 0.735 [0.502, 0.880] | 37w (`10` docs) | 8 / 21 |
| Bengali (`bn`) | Bengali | `unvalidated` | 99 (19 / 59 / 21 / 0) | 75 | 0.440 [0.241, 0.586] | 0.409 [-0.040, 0.774] | 31w (`11` docs) | 1 / 30 |
| Punjabi (`pa`) | Gurmukhi | `unvalidated` | 74 (22 / 49 / 3 / 0) | 75 | 0.120 [-0.130, 0.378] | `insufficient data` (`17`) | `insufficient data` (`19`w, `8` docs) | 0 / 30 |
| Malayalam (`ml`) | Malayalam | `unvalidated` | 50 (23 / 23 / 4 / 0) | 75 | 0.119 [-0.189, 0.410] | `insufficient data` (`13`) | `insufficient data` (`13`w, `6` docs) | 0 / 30 |
| **Total** | **8 scripts** | **`unvalidated`** | **1,729 (`CC BY 4.0`)** | **745 (`CC BY-SA 4.0`)** | `0.119–0.714` | `433` T1–4 (`ml`/`pa` excl.) | **583 valid + `ml`/`pa` excl.** | **40 / 272** |

---

## 2. Wikipedia Attribution Verification Audit (`1,017` Total Wikipedia Records)
Every Wikipedia (`CC BY-SA 4.0`) record was queried against MediaWiki API revisions via [scripts/verify_wikipedia_revisions.py](scripts/verify_wikipedia_revisions.py) and audited with `indicread audit --release` ([wikipedia_attribution_audit.json](data/wikipedia_attribution_audit.json)):
- **`data/wikipedia.jsonl` (`745` records):** `726` matched verbatim unchanged, `19` re-extracted verbatim from pinned revision, `0` dropped; `missing_title = 0`, `missing_url = 0`, `missing_revision_id = 0`, `missing_page_history_url = 0`, `missing_retrieved_at = 0`.
- **`data/fresh_holdout_wikipedia.jsonl` (`272` records):** `267` matched verbatim unchanged, `5` re-extracted verbatim from pinned revision, `0` dropped; `missing_title = 0`, `missing_url = 0`, `missing_revision_id = 0`, `missing_page_history_url = 0`, `missing_retrieved_at = 0`.

---

## 3. Baselines, Rejected Sources & Protocols
- **`word_count_only`:** `extract_features(...)["word_count"]`.
- **`mean_sentence_length`:** `avg_sentence_len_words`.
- **`structural_formula`:** `0.10 * avg_sentence_len_words + 0.45 * avg_word_len_chars` (`StructuralFormulaBaseline`).
- **`sinha_structural`:** `0.08 * asl + 0.35 * awl + 1.20 * conjunct_per_word + 2.00 * polysyllabic_word_ratio_3plus`.
- **`genre_only`:** `5.0` if `encyclopedic_informational` else `2.0` (`n/a (single domain)` within T1–4).
- **`hindi_readability_hgl`:** `hi` only; `not applicable` on non-Hindi languages.
- **DIKSHA (`diksha.gov.in`) `REJECTED`:** Zero ingestion paths (`LICENSES.md`); [scripts/eval_local_textbooks.py](scripts/eval_local_textbooks.py) is local-only.
- **StoryWeaver bulk export offline suite:** [scripts/ingest_storyweaver_export.py](scripts/ingest_storyweaver_export.py) + [tests/test_storyweaver_export.py](tests/test_storyweaver_export.py).
- **Human rating assets (unfilled):** [annotations/RATING_PROTOCOL.md](annotations/RATING_PROTOCOL.md), `annotations/blind_sheets/`, `annotations/overlap_sheets/`, [annotations/script_segmentation_vectors.csv](annotations/script_segmentation_vectors.csv), [scripts/score_human_agreement.py](scripts/score_human_agreement.py).
