# Licenses, Attribution & Copyright Exclusion Policy (`LICENSES.md`)

This file records the licensing separation, per-source copyright audit, and exclusion rules governing **IndicRead** code and split corpora.

## 1. Software vs. Corpus License Separation (`MIT` Applies to Code Only)
- **Software code (`src/`, `scripts/`, `tests/`):** licensed under the **MIT License** ([LICENSE](LICENSE)). **MIT applies strictly to code and documentation scripts, not dataset text.**
- **StoryWeaver distribution (`data/storyweaver.jsonl`, `data/fresh_holdout_storyweaver.jsonl`):** distributed separately under **`CC BY 4.0`**.
- **Wikipedia distribution (`data/wikipedia.jsonl`, `data/fresh_holdout_wikipedia.jsonl`):** distributed separately under **`CC BY-SA 4.0`** (so share-alike obligations remain isolated from `CC BY 4.0` StoryWeaver records and `MIT` code).

## 2. Corpus Open Licenses & Attribution Verification

### Included Split Distribution Files
| File | Source | License | Passages | Attribution Status |
| --- | --- | --- | ---: | --- |
| `data/storyweaver.jsonl` | Pratham Books StoryWeaver (`global-asp/pb-source` + StoryWeaver level metadata) | **`CC BY 4.0`** | 1,729 | Complete (`source_title`, `source_url`, `author`, `attribution`) |
| `data/wikipedia.jsonl` | Wikipedia (`{bn,gu,hi,kn,ml,mr,or,pa,ta,te}.wikipedia.org`) | **`CC BY-SA 4.0`** | 745 | **Complete (`745/745` verified with `source_title`, `source_url`, pinned `revision_id`, `page_history_url`, `retrieved_at`)** |
| `data/fresh_holdout_storyweaver.jsonl` | Pratham Books StoryWeaver (spent holdout) | **`CC BY 4.0`** | 40 | Complete (`source_title`, `source_url`, `author`, `attribution`) |
| `data/fresh_holdout_wikipedia.jsonl` | Wikipedia (spent holdout) | **`CC BY-SA 4.0`** | 272 | **Complete (`272/272` verified with `source_title`, `source_url`, pinned `revision_id`, `page_history_url`, `retrieved_at`)** |

### Wikipedia Attribution Verification Audit (`data/wikipedia_attribution_audit.json`)
Every Wikipedia record (`745` main + `272` holdout = `1,017`) was queried against live MediaWiki API revisions via [scripts/verify_wikipedia_revisions.py](scripts/verify_wikipedia_revisions.py), verified verbatim against the pinned revision extract, and stamped with `revision_id`, `page_history_url`, and UTC `retrieved_at`:
- **`data/wikipedia.jsonl` (`745`):** `726` matched verbatim unchanged, `19` re-extracted verbatim from pinned revision, **`0` dropped**, `missing_title = 0`, `missing_url = 0`, `missing_revision_id = 0`, `missing_page_history_url = 0`, `missing_retrieved_at = 0`.
- **`data/fresh_holdout_wikipedia.jsonl` (`272`):** `267` matched verbatim unchanged, `5` re-extracted verbatim from pinned revision, **`0` dropped**, `missing_title = 0`, `missing_url = 0`, `missing_revision_id = 0`, `missing_page_history_url = 0`, `missing_retrieved_at = 0`.
- `indicread audit --release` passes cleanly on both main and holdout splits with `0 errors, 0 warnings`.

## 3. `pb-source` Exhaustive License Check & Exclusion of Non-CC-BY Content
Audit across all **1,248** story files in `global-asp/pb-source` (17 language folders):
- **`[CC-BY]`:** `1,245` files (eligible)
- **`[Public Domain]`:** `3` files (`en/0004_chuskit-goes-to-school.md`, `kn/0004_chuskit-shalege-hoguthale.md`, `ta/0004_chuskit-pallikku-chelgiraal.md`) — **excluded** by the strict `CC-BY` filter
- **`CC-BY-NC` / `CC-BY-ND` / Missing:** `0` files

## 4. Rejected / Excluded Sources & Private Local Evaluator Only

### DIKSHA (`diksha.gov.in`) — **REJECTED FOR REDISTRIBUTION OR INGESTION**
Following a stratified `60`-PDF pilot audit across Classes 1–12 (`30` `gu` + `30` `kn` in `data/diksha_gu_kn_pilot.json`; no OCR, no bulk download), DIKSHA is **formally rejected** from IndicRead corpus ingestion and removed as an ingestion source:

| Pilot Lang | Sampled | API `license` | `unicode-text` | `legacy-font` | `scanned` | Target Unicode Success | License-Metadata vs. In-PDF Copyright Mismatches |
| --- | ---: | --- | ---: | ---: | ---: | ---: | --- |
| `gu` (Gujarat) | 30 | `30` `CC BY 4.0` | `0` (`0.0%`) | `1` (`3.3%`) | `29` (`96.7%`) | **`0 / 30` (`0.0%`)** | `29` unreadable scans (`unreadable_scanned`); `1` garbled legacy glyphs (`ÞäßIÞ...`) with no CC text (`0 / 30` confirmed `CC BY 4.0`) |
| `kn` (Karnataka / Telangana / AP) | 30 | `29` `CC BY 4.0`, `1` `CC BY-NC-ND 4.0` | `0` (`0.0%`) | `30` (`100.0%`) | `0` (`0.0%`) | **`0 / 30` (`0.0%`)** | **`20 / 29` (`69.0%`) contradictions** on API `CC BY 4.0` PDFs (`13` Telangana `© Government of Telangana ... All rights reserved / No part...` + `7` KTBS `© KTBS Not to be republished` split-glyph watermarks); remaining `9` lack any `CC BY` grant (`0 / 30` confirmed `CC BY`) |

### Other Copyrighted & Non-Commercial Sources Excluded
- **NCERT Textbooks & ePathshala PDFs** (copyright NCERT; `CC BY-NC-ND` on DIKSHA)
- **Maharashtra Balbharati**, **Tamil Nadu TNTBESC & State SCERTs**, **NIOS Self-Learning Materials**
- **Scraped Textbook Repos (`tafseer-nayeem/BengaliReadability`, `Bangla-TextBook`):** unverified Bangladesh NCTB textbook redistributions
- **African Storybook `asp-source` `CC-BY-NC` entries & `GlotStoryBook` / `nalibali`**

There is **no DIKSHA ingestion script** in this repository. Local evaluation of user-held textbooks uses only [scripts/eval_local_textbooks.py](scripts/eval_local_textbooks.py) without redistribution.

## 5. Bloom Library vs. StoryWeaver Deduplication Plan (Pre-Ingestion)
Implemented in [scripts/ingest_storyweaver_export.py](scripts/ingest_storyweaver_export.py) and tested offline in [tests/test_storyweaver_export.py](tests/test_storyweaver_export.py):
1. **Stage 1 (`stage_1_origin_pratham`):** Regex match (`pratham books`, `storyweaver.org.in`) across copyright/contribution metadata.
2. **Stage 2 (`stage_2_doc_id` / `stage_2_title_exact` / `stage_2_title_fuzzy`):** Exact `(lang, source_doc_id)`, normalized title equality, and title token Jaccard `>= 0.85`.
3. **Stage 3 (`stage_3_sha256`):** Normalized NFKC lowercase SHA-256 hash match.
4. **Stage 4 (`stage_4_near_dup_shingle`):** Same-language 5-word shingle Jaccard `>= 0.80`.
5. **Stage 5 (`parallel_group_id`):** Binds translations sharing root story ID or English title to shared `pb:<root>` identifier.
