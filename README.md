# LipiGrade (`indicread`)

**An open-licensed, license-separated readability benchmark resource, blind human-rating protocol, and baseline suite across 10 Indian languages (`hi`, `mr`, `bn`, `gu`, `pa`, `or`, `ta`, `te`, `kn`, `ml`) and 8 Brahmi-derived scripts (`https://github.com/Dewolf1/LipiGrade`).**

---

## 1. Split Distribution & Licensing
Code (`src/`, `scripts/`, `tests/`) is **MIT** licensed ([LICENSE](LICENSE)); dataset text files are split strictly by upstream open license:
- **[data/storyweaver.jsonl](data/storyweaver.jsonl)** (`1,729` passages; `100%` **`CC BY 4.0`**): Pratham Books StoryWeaver Tiers `1–4` (`train/dev/test`).
- **[data/wikipedia.jsonl](data/wikipedia.jsonl)** (`745` passages; `100%` **`CC BY-SA 4.0`**): Wikipedia encyclopedic Tier `5` (`train/dev/test`).
- **[data/fresh_holdout_storyweaver.jsonl](data/fresh_holdout_storyweaver.jsonl)** (`40` passages; `100%` **`CC BY 4.0`**) and **[data/fresh_holdout_wikipedia.jsonl](data/fresh_holdout_wikipedia.jsonl)** (`272` passages; `100%` **`CC BY-SA 4.0`**): Spent, disjoint holdout (`0` doc overlap with main benchmark; frozen, never tuned on).
- **`v0.1-dev` model weights preserved:** [default_weights.json](src/indicread/models/default_weights.json) is unchanged.
- **DIKSHA (`diksha.gov.in`) `REJECTED`:** `0/60` clean Unicode extraction (`gu`+`kn` pilot) and `20/29` explicit copyright mismatches on API-`CC BY 4.0` `kn` PDFs; zero DIKSHA ingestion paths exist ([LICENSES.md](LICENSES.md)).

---

## 2. Limitations

1. **Proxy labels (not school class grades):** Tiers `1–4` come from Pratham Books StoryWeaver editorial reading levels and Tier `5` comes from Wikipedia lead sections; they are coarse difficulty proxies rather than NCERT/CBSE/state-board grades (`Class 1–12`) or psychometric comprehension scores.
2. **Unvalidated languages (`0` human ratings):** All 10 languages currently have `0` filled human ratings in [annotations/blind_sheets/](annotations/blind_sheets) and [annotations/overlap_sheets/](annotations/overlap_sheets) and must be treated as **`unvalidated`**.
3. **Underpowered fixed-length windows:** After grouping by `(language, source_doc_id)` and isolating `test`, StoryWeaver `Tiers 1–4` yield only `6–34` unique documents per language (`ml=6` and `pa=8` report `insufficient data`; `gu=10`, `bn=11`, `ta=12`, `or=13`), resulting in wide CIs and **no detectable difference at this sample size** between `indicread_calibrated` and simple baselines ([FINDINGS.md](FINDINGS.md)).
4. **Passage-length and genre artifacts:** Within StoryWeaver `Tiers 1–4`, full-passage `word_count` tracks editorial tier strongly (`rho = 0.437–0.714`), so unwindowed T1–4 numbers are marked **`length-confounded`**, while pooling `Tier 5` Wikipedia alongside `Tiers 1–4` creates a domain confound (`genre_only = 0.687–0.964` on `test`).
5. **Unreviewed script segmenters:** Per-script akshara/syllable segmenter vectors ([script_segmentation_vectors.csv](annotations/script_segmentation_vectors.csv), `51` words) await native-speaker verification. (Wikipedia attribution metadata—`source_title`, `source_url`, pinned `revision_id`, `page_history_url`, and `retrieved_at`—is complete and verified across all `1,017` Wikipedia records via `indicread audit --release`; see [wikipedia_attribution_audit.json](data/wikipedia_attribution_audit.json).)

---

## 3. Human Rating Protocol & Baselines
- **Protocol & Agreement Tooling:** [annotations/RATING_PROTOCOL.md](annotations/RATING_PROTOCOL.md), `30`-passage stratified overlap sets (`R >= 2` raters), and [scripts/score_human_agreement.py](scripts/score_human_agreement.py) (`QWK`, `LWK`, Ordinal Krippendorff's $\alpha$, Spearman $\rho$).
- **Baselines (`data/validity_report.json`):** `word_count_only` (`word_count`), `mean_sentence_length` (`avg_sentence_len_words`), `structural_formula` (`0.10 * asl + 0.45 * awl`), `sinha_structural`, `genre_only`, `hindi_readability_hgl` (`not applicable` outside `hi`), and `indicread_calibrated`. See [FINDINGS.md](FINDINGS.md), [BENCHMARK_REPORT.md](BENCHMARK_REPORT.md), and [DATA_CARD.md](DATA_CARD.md).

---

## 4. Quickstart & Clean-Venv Install

```bash
python3 -m pip wheel --no-build-isolation --no-deps . -w dist
python3 -m venv /tmp/indicread_clean_venv
/tmp/indicread_clean_venv/bin/pip install dist/indicread-0.1.0-py3-none-any.whl
indicread audit --release --corpus data/storyweaver.jsonl data/wikipedia.jsonl
indicread score --lang hi --text "संविधान की प्रस्तावना में भारत को एक संप्रभु गणराज्य घोषित किया गया है।"
```

Offline validation tooling for future official StoryWeaver bulk exports lives in [scripts/ingest_storyweaver_export.py](scripts/ingest_storyweaver_export.py) ([tests/test_storyweaver_export.py](tests/test_storyweaver_export.py)).
