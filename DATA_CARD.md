# IndicRead Benchmark Data Card (`data/benchmark.jsonl`)

## Overview
`data/benchmark.jsonl` is a validated, openly licensed multi-language readability corpus of **2,474 passages across 10 Indian languages and 8 Brahmi-derived scripts** (`hi`, `mr`, `te`, `kn`, `or`, `ta`, `gu`, `bn`, `pa`, `ml`), built to evaluate script-native readability metrics at scale rather than on small sentence-level samples.

| Language | Script | Total Passages | Tier 1 | Tier 2 | Tier 3 | Tier 4 | Tier 5 | Train / Dev / Test |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Hindi (`hi`) | Devanagari | 406 | 68 | 155 | 87 | 21 | 75 | 244 / 60 / 102 |
| Marathi (`mr`) | Devanagari | 381 | 62 | 144 | 76 | 24 | 75 | 230 / 57 / 94 |
| Telugu (`te`) | Telugu | 342 | 54 | 121 | 62 | 30 | 75 | 204 / 56 / 82 |
| Kannada (`kn`) | Kannada | 332 | 53 | 123 | 66 | 15 | 75 | 194 / 49 / 89 |
| Odia (`or`) | Odia | 196 | 23 | 73 | 24 | 6 | 70 | 121 / 27 / 48 |
| Tamil (`ta`) | Tamil | 188 | 15 | 48 | 41 | 9 | 75 | 108 / 32 / 48 |
| Gujarati (`gu`) | Gujarati | 181 | 16 | 42 | 36 | 12 | 75 | 109 / 27 / 45 |
| Bengali (`bn`) | Bengali | 174 | 19 | 59 | 21 | 0 | 75 | 106 / 26 / 42 |
| Punjabi (`pa`) | Gurmukhi | 149 | 22 | 49 | 3 | 0 | 75 | 91 / 23 / 35 |
| Malayalam (`ml`) | Malayalam | 125 | 23 | 23 | 4 | 0 | 75 | 78 / 15 / 32 |
| **Total** | **8 scripts** | **2,474** | **355** | **837** | **420** | **117** | **745** | **1,485 / 372 / 617** |

## Sources, Parallel Linkage & Open Licenses
Every record includes per-passage `license`, `author`, `source_url`, `attribution`, and optional `parallel_group_id`:
- **Tiers 1–4 (`1,729` passages, `CC BY 4.0`):** Extracted from Pratham Books StoryWeaver open Markdown stories (`global-asp/pb-source`), matched strictly in the target language by title/slug to StoryWeaver's official reading level (`1`–`4`) metadata. Shared multi-language stories carry `parallel_group_id = "pb:NNNN"`.
- **Tier 5 (`745` passages, `CC BY-SA 4.0`):** Clean informational paragraphs extracted from cross-lingually aligned Wikipedia articles (`{lang}.wikipedia.org`) across science, biology, civics/constitution, economics, history, geography, and technology. Aligned topics carry `parallel_group_id = "wp:<English_Title>"`.
- **Parallel cross-lingual subset:** `206` parallel groups (`133` StoryWeaver + `73` Wikipedia) appear across 3+ languages, enabling direct cross-lingual calibration consistency evaluation (`indicread cross-lingual`).

Copyrighted school textbooks (NCERT, ePathshala, Balbharati, Tamil Nadu Textbook Corp, state SCERTs) are **excluded** from `data/benchmark.jsonl`. See [LICENSING.md](LICENSING.md). For private non-redistributed validation against local textbook `.txt` files, see `scripts/eval_local_textbooks.py`.

## Important Caveats: Difficulty Labels Are Proxies
1. **Editorial reading levels vs. pure linguistic complexity:** StoryWeaver Levels 1–4 reflect overall story length, plot maturity, conceptual load, and illustration support—not strictly sentence length or conjunct density. Across several languages, Tier 3 and Tier 4 story passages overlap closely in mean sentence length.
2. **Domain shift in Tier 5:** Tier 5 passages come from encyclopedic informational prose rather than children's fiction. For transparency, `scripts/run_benchmark.py` reports both **Full (`1–5`)** and **Within-StoryWeaver (`1–4` only)** evaluations.
3. **Sparse Tier 3–4 in `bn`, `ml`, `pa`:** The open `global-asp/pb-source` archive for Bengali, Malayalam, and Punjabi covers Levels 1–3 only (with `4` Tier 3 passages in `ml` and `3` in `pa`), limiting within-StoryWeaver differentiation in `ml` and `pa`.
4. **Recommended human audit loop:** Use `indicread export-blind-sheet` and `indicread audit-human-sheet` to collect blind native-speaker ratings and measure human-vs-proxy alignment directly.

## Split Integrity (Zero Document Leakage)
Splits (`train` ~60%, `dev` ~15%, `test` ~25%) are assigned strictly by **`(language, source_doc_id)`** via `indicread.dataset.assign_grouped_splits` and verified by `indicread.dataset.audit_corpus`:
- Passages from the same storybook or Wikipedia article never appear in more than one split.
- Exact normalized text duplicates across splits are rejected (`audit_passed: true`, `0` errors, `0` warnings).

## Record Schema
Each line in `data/benchmark.jsonl` is a UTF-8 JSON object with:
- `id`: unique passage identifier
- `language`: `"hi" | "mr" | "bn" | "gu" | "pa" | "or" | "ta" | "te" | "kn" | "ml"`
- `script`: `"devanagari" | "bengali" | "gujarati" | "gurmukhi" | "odia" | "tamil" | "telugu" | "kannada" | "malayalam"`
- `text`: NFC-normalized passage string
- `difficulty_tier`: integer `1..5`
- `raw_source_level`: `"storyweaver_level_1..4"` or `"wikipedia_encyclopedic"`
- `label_basis`: `"pratham_reading_level"` or `"wikimedia_encyclopedic_prose"`
- `approx_grade_band`: transparent institutional proxy band description
- `domain`: `"children_fiction"` or `"encyclopedic_informational"`
- `source_name`, `source_doc_id`, `source_title`, `source_url`, `author`, `license`, `attribution`
- `parallel_group_id`: `"pb:NNNN"` or `"wp:<English_Title>"` (or `null`)
- `split`: `"train" | "dev" | "test"`
- `word_count`, `sentence_count`, `script_purity`
