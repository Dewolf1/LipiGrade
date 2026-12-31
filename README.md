# LipiGrade (`indicread`)

[![Code License: MIT](https://img.shields.io/badge/Code-MIT-blue.svg)](LICENSE)
[![StoryWeaver Data: CC BY 4.0](https://img.shields.io/badge/StoryWeaver_Data-CC_BY_4.0-brightgreen.svg)](LICENSES.md)
[![Wikipedia Data: CC BY-SA 4.0](https://img.shields.io/badge/Wikipedia_Data-CC_BY--SA_4.0-orange.svg)](LICENSES.md)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](pyproject.toml)
[![Validation Status: Unvalidated Proxies](https://img.shields.io/badge/human_validation-unvalidated_(0_ratings)-yellow.svg)](annotations/RATING_PROTOCOL.md)

**An open-licensed, license-separated readability benchmark resource, blind human-rating protocol, and script-native structural baseline suite across 10 Indian languages and 8 Brahmi-derived scripts.**

- **Languages (10):** Bengali (`bn`), Gujarati (`gu`), Hindi (`hi`), Kannada (`kn`), Malayalam (`ml`), Marathi (`mr`), Odia (`or`), Punjabi (`pa`), Tamil (`ta`), Telugu (`te`).
- **Scripts (8):** Bengali, Devanagari, Gujarati, Gurmukhi, Kannada, Malayalam, Odia, Tamil, Telugu *(Devanagari shared by `hi` & `mr`)*.
- **Repository:** https://github.com/Dewolf1/LipiGrade (Python CLI/package: `indicread`)

> **AI Origin:** This project was made by AI, and the project idea was suggested by AI. The benchmark resource, scorer, evaluation suite, and documentation were built with AI, alongside open-source community contributions.

---

## Key Empirical Findings (`v0.1` Baseline)

Most existing Indic readability baselines rely on tiny unvalidated sentence samples, mix incompatible textbook copyrights, or confuse **text genre** and **passage length** with linguistic difficulty. Full reproducible numbers live in [FINDINGS.md](FINDINGS.md) and [BENCHMARK_REPORT.md](BENCHMARK_REPORT.md):

1. **Genre Confound (`Tier 5` Wikipedia vs. `Tiers 1–4` StoryWeaver):** Evaluating Wikipedia (`Tier 5`) alongside children's fiction (`Tiers 1–4`) lets a trivial domain indicator (`genre_only`: `5.0` encyclopedic vs. `2.0` fiction) reach Spearman $\rho = 0.687–0.964$ on `test`. Within `Tiers 1–4` alone, domain shift disappears (`genre_only = n/a`).
2. **Length Confound (`word_count` on Full Passages):** Within StoryWeaver `Tiers 1–4`, full-passage word count strongly correlates with editorial level (`rho = 0.437–0.714` on all splits; `0.378–0.751` on `test`). Unwindowed `Tiers 1–4` metrics are marked **`length-confounded`**.
3. **Fixed-Length Windows (~60 Words, Primary Evaluation):** On disjoint sentence-aligned `~60`-word windows within `Tiers 1–4`, `word_count_only` drops near zero ($\rho \in [-0.202, 0.046]$) and ridge-calibrated `indicread` shows **no detectable difference at this sample size** (`6–34` unique documents per language) relative to `structural_formula` (`0.10 * ASL + 0.45 * AWL`), `sinha_structural`, or `mean_sentence_length`.

| Language | Windows (Docs) | `word_count_only` [95% CI] | `mean_sentence_length` [95% CI] | `structural_formula` [95% CI] | `sinha_structural` [95% CI] | `indicread_calibrated` [95% CI] |
| --- | ---: | --- | --- | --- | --- | --- |
| `bn` | 31 (11) | -0.053 [-0.373, 0.290] | 0.626 [0.358, 0.808] | 0.730 [0.505, 0.872] | 0.663 [0.354, 0.861] | 0.672 [0.415, 0.868] |
| `gu` | 37 (10) | -0.012 [-0.361, 0.314] | 0.696 [0.497, 0.827] | 0.697 [0.441, 0.851] | 0.743 [0.504, 0.872] | 0.565 [0.297, 0.783] |
| `hi` | 116 (34) | 0.046 [-0.153, 0.222] | 0.538 [0.410, 0.647] | 0.580 [0.476, 0.670] | 0.618 [0.516, 0.703] | 0.643 [0.536, 0.726] |
| `kn` | 96 (28) | 0.007 [-0.214, 0.231] | 0.325 [0.133, 0.488] | 0.460 [0.296, 0.601] | 0.461 [0.294, 0.606] | 0.528 [0.375, 0.649] |
| `ml` | 13 (6) | `insufficient data` | `insufficient data` | `insufficient data` | `insufficient data` | `insufficient data` |
| `mr` | 118 (31) | -0.027 [-0.227, 0.148] | 0.272 [0.096, 0.451] | 0.297 [0.090, 0.497] | 0.311 [0.101, 0.487] | 0.349 [0.148, 0.528] |
| `or` | 48 (13) | 0.002 [-0.301, 0.284] | 0.265 [-0.076, 0.542] | 0.340 [-0.048, 0.637] | 0.288 [-0.033, 0.546] | 0.292 [-0.021, 0.543] |
| `pa` | 19 (8) | `insufficient data` | `insufficient data` | `insufficient data` | `insufficient data` | `insufficient data` |
| `ta` | 42 (12) | -0.202 [-0.484, 0.124] | 0.139 [-0.145, 0.413] | 0.339 [0.049, 0.557] | 0.359 [0.059, 0.583] | 0.294 [-0.003, 0.507] |
| `te` | 95 (28) | 0.029 [-0.193, 0.258] | 0.420 [0.240, 0.575] | 0.563 [0.400, 0.672] | 0.568 [0.394, 0.686] | 0.642 [0.531, 0.741] |

---

## Split Corpus & License Separation

Code (`src/`, `scripts/`, `tests/`) is licensed under **MIT** ([LICENSE](LICENSE)). Dataset files are strictly separated by upstream license—**MIT applies to code only**:

| Dataset File | License | Passages | Splits / Scope | Attribution Audit |
| --- | --- | ---: | --- | --- |
| [data/storyweaver.jsonl](data/storyweaver.jsonl) | `CC BY 4.0` | 1,729 | `train`, `dev`, `test` (Tiers 1–4) | Complete (`source_title`, `source_url`, `author`, `attribution`) |
| [data/wikipedia.jsonl](data/wikipedia.jsonl) | `CC BY-SA 4.0` | 745 | `train`, `dev`, `test` (Tier 5) | Pinned (`revision_id`, `page_history_url`, `retrieved_at` verified `745/745`) |
| [data/fresh_holdout_storyweaver.jsonl](data/fresh_holdout_storyweaver.jsonl) | `CC BY 4.0` | 40 | Spent single-use holdout (0 doc overlap) | Complete |
| [data/fresh_holdout_wikipedia.jsonl](data/fresh_holdout_wikipedia.jsonl) | `CC BY-SA 4.0` | 272 | Spent single-use holdout (0 doc overlap) | Pinned (`272/272` verified) |

- **DIKSHA (`diksha.gov.in`) Formally Rejected:** Stratified `gu`+`kn` 60-PDF pilot ([data/diksha_gu_kn_pilot.json](data/diksha_gu_kn_pilot.json)) yielded `0/60` target Unicode extraction and `20/29` explicit restrictive copyright contradictions on API-`CC BY 4.0` `kn` PDFs. Zero DIKSHA ingestion paths exist ([LICENSES.md](LICENSES.md)).

---

## Installation & Quickstart

### Install locally from source or built wheel

```bash
git clone https://github.com/Dewolf1/LipiGrade.git
cd LipiGrade

# Editable install (development & contributing)
python3 -m venv .venv
source .venv/bin/activate
pip install -e .

# Or build & install wheel in a clean environment
python3 -m pip wheel --no-build-isolation --no-deps . -w dist
pip install dist/indicread-0.1.0-py3-none-any.whl
```

### CLI & Python Usage

```bash
# 1. Score a passage with sentence-level and complex-word explanations
indicread score --lang hi --explain --text "संविधान की प्रस्तावना में भारत को एक संप्रभु गणराज्य घोषित किया गया है।"

# 2. Extract script-native orthographic/syllabic features (JSON)
indicread features --lang ta --text "அம்மா பள்ளிக்கு சென்றார். நான் மகிழ்ச்சியாக இருந்தேன்."

# 3. Compare two passages side by side
indicread compare --lang hi \
  --text-a "बिल्ली घर आई। उसने दूध पिया।" \
  --text-b "संवैधानिक लोकतंत्र में संस्थागत उत्तरदायित्व अत्यंत आवश्यक है।"

# 4. Run strict release audit on the split corpora (0 errors, 0 warnings)
indicread audit --release --corpus data/storyweaver.jsonl data/wikipedia.jsonl

# 5. Batch-score JSONL or line-delimited text
indicread batch --lang mr --input input.txt --out scored.jsonl

# 6. Fit experimental window-matched weights (preserves the bundled model)
indicread train --fixed-windows --out experimental_weights.json

# 7. Evaluate the primary length-controlled setting
indicread eval --tiers-1-to-4 --fixed-windows --json-out results.json
```

By default, `eval` uses full passages across all tiers. The two filters work
independently. With `--fixed-windows`, N counts windows, not source documents.
The output includes `word_count_only` and `mean_sentence_length`. Languages
with fewer than 20 samples or fewer than three tiers after filtering report
`insufficient data` instead of metrics in both the table and JSON.

```python
from indicread import IndicReadScorer, extract_features

scorer = IndicReadScorer.load()
result = scorer.score("रानी रोज़ सुबह स्कूल जाती थी और किताबें पढ़ती थी।", language="hi")
print(result.predicted_tier, result.predicted_score, result.ease_score)
print(extract_features("વિદ્યાર્થીઓ પુસ્તકાલયમાં વાંચે છે.", language="gu"))
```

### Human Rating Protocol & Agreement Scoring

Blank stratified rating worksheets and `30`-passage overlap sets live under `annotations/` alongside [annotations/RATING_PROTOCOL.md](annotations/RATING_PROTOCOL.md):

```bash
PYTHONPATH=src python3 scripts/score_human_agreement.py \
  --corpus data/storyweaver.jsonl data/wikipedia.jsonl \
  --sheets annotations/blind_sheets/blind_hi.csv
```

Offline bulk-export validation and 5-stage Bloom vs. StoryWeaver deduplication live in [scripts/ingest_storyweaver_export.py](scripts/ingest_storyweaver_export.py) ([tests/test_storyweaver_export.py](tests/test_storyweaver_export.py)).

---

## Limitations

1. **Proxy labels (not school class grades):** Tiers `1–4` come from Pratham Books StoryWeaver editorial reading levels and Tier `5` comes from Wikipedia lead sections; they are coarse difficulty proxies rather than NCERT/CBSE/state-board grades (`Class 1–12`) or psychometric comprehension scores.
2. **Unvalidated languages (`0` human ratings):** All 10 languages currently have `0` filled human ratings in [annotations/blind_sheets/](annotations/blind_sheets) and [annotations/overlap_sheets/](annotations/overlap_sheets) and must be treated as **`unvalidated`**.
3. **Underpowered fixed-length windows:** After grouping by `(language, source_doc_id)` and isolating `test`, StoryWeaver `Tiers 1–4` yield only `6–34` unique documents per language (`ml=6` and `pa=8` report `insufficient data`; `gu=10`, `bn=11`, `ta=12`, `or=13`), resulting in wide CIs and **no detectable difference at this sample size** between `indicread_calibrated` and simple baselines ([FINDINGS.md](FINDINGS.md)).
4. **Passage-length and genre artifacts:** Within StoryWeaver `Tiers 1–4`, full-passage `word_count` tracks editorial tier strongly (`rho = 0.437–0.714`), so unwindowed T1–4 numbers are marked **`length-confounded`**, while pooling `Tier 5` Wikipedia alongside `Tiers 1–4` creates a domain confound (`genre_only = 0.687–0.964` on `test`).
5. **Unreviewed script segmenters:** Per-script akshara/syllable segmenter vectors ([script_segmentation_vectors.csv](annotations/script_segmentation_vectors.csv), `51` words) await native-speaker verification across all 8 scripts. (Wikipedia attribution metadata—`source_title`, `source_url`, pinned `revision_id`, `page_history_url`, and `retrieved_at`—is complete and verified across all `1,017` Wikipedia records via `indicread audit --release`; see [wikipedia_attribution_audit.json](data/wikipedia_attribution_audit.json).)

---

## Contributing & Open Issues

Contributions are especially welcome across script linguistics, CLI tooling, statistical CI robustness, and native-speaker validation:

- Browse open [`good first issue`](https://github.com/Dewolf1/LipiGrade/issues?q=is%3Aissue+is%3Aopen+label%3A%22good+first+issue%22), [`bug`](https://github.com/Dewolf1/LipiGrade/issues?q=is%3Aissue+is%3Aopen+label%3Abug), [`enhancement`](https://github.com/Dewolf1/LipiGrade/issues?q=is%3Aissue+is%3Aopen+label%3Aenhancement), and [`help wanted`](https://github.com/Dewolf1/LipiGrade/issues?q=is%3Aissue+is%3Aopen+label%3A%22help+wanted%22) issues.
- **Native speakers & linguists:** Audit [annotations/script_segmentation_vectors.csv](annotations/script_segmentation_vectors.csv) or volunteer for blind `1–5` difficulty annotation under [annotations/RATING_PROTOCOL.md](annotations/RATING_PROTOCOL.md).
- **Before opening a PR:**
  1. Run unit tests: `PYTHONPATH=src python3 -m unittest discover -s tests -v`
  2. Run strict release audit: `PYTHONPATH=src python3 -m indicread.cli audit --release`
  3. Never commit copyrighted textbook files (`class_*/`), caches (`.cache/`), or un-anonymized human rater files.

---

## Documentation & Citation

- [FINDINGS.md](FINDINGS.md) — Empirical confound tables, partial correlations, fixed-window results, and power analysis
- [DATA_CARD.md](DATA_CARD.md) — Split corpus counts, baseline definitions, and attribution audit
- [LICENSES.md](LICENSES.md) — License separation rules, DIKSHA rejection pilot evidence, and 5-stage dedupe plan
- [BENCHMARK_REPORT.md](BENCHMARK_REPORT.md) & [BENCHMARK_DASHBOARD.html](BENCHMARK_DASHBOARD.html) — Auto-generated evaluation summaries
- [CITATION.cff](CITATION.cff) — Machine-readable citation metadata (`Mohd Adeeb` / `IndicRead Contributors`)
