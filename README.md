# IndicRead

**A validated multi-language readability benchmark and script-aware scorer for 10 Indian languages across 8 Brahmi-derived scripts (`hi`, `mr`, `bn`, `gu`, `pa`, `or`, `ta`, `te`, `kn`, `ml`).**

IndicRead addresses two gaps in Indian-language readability tooling:
1. **Scale & pan-Indian coverage:** Existing Hindi heuristics rely on a 49-sentence validation sample and lack calibrated equivalents across Indo-Aryan and Dravidian scripts. IndicRead ships a **2,474-passage** document-grouped benchmark corpus (`data/benchmark.jsonl`, including `206` multi-language parallel groups) with zero train/dev/test source leakage.
2. **Licensing clarity:** Indian school textbooks (NCERT, ePathshala, Balbharati, state SCERTs) are copyright-restricted (`CC BY-NC-ND` or all rights reserved) and cannot be freely redistributed. Every passage in `data/benchmark.jsonl` is strictly **`CC BY 4.0`** (Pratham Books StoryWeaver via `global-asp/pb-source`) or **`CC BY-SA 4.0`** (Wikipedia encyclopedic prose), with per-passage attribution and an explicit copyright audit in [LICENSING.md](LICENSING.md).

> **Note on grade/level proxies:** StoryWeaver reading levels (1–4) and Wikipedia encyclopedic articles (Tier 5) are *proxies* for reading difficulty, not ground-truth psychometric comprehension scores. IndicRead reports both **Full (`1–5`)** and **Within-StoryWeaver (`1–4` only)** evaluations alongside blind native-speaker audit tools (`export-blind-sheet` / `audit-human-sheet`) and sentence/word diagnostics (`--explain`).

---

## Held-Out Test Split Results (`test`, N = 617 across 299 documents)

Evaluated using `python3 scripts/run_benchmark.py` (document-grouped 60/15/25 splits; per-language ridge models + `family` / `universal` cross-lingual fallbacks trained strictly on `train` with grouped CV + `dev` regularization tuning). See [BENCHMARK_REPORT.md](BENCHMARK_REPORT.md), [BENCHMARK_DASHBOARD.html](BENCHMARK_DASHBOARD.html), and [calibration_report.json](data/calibration_report.json):

| Language | N (Docs) | `indicread` $\rho$ (QWK / MAE) | `hindi_readability_hgl` $\rho$ | `sinha` $\rho$ | `length_only` $\rho$ | Within `T1–4` $\rho$ | LOLO Zero-Shot $\rho$ |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| **Gujarati (`gu`)** | 45 (21) | **0.932** (`0.863` / `0.434`) | 0.966 | 0.930 | 0.863 | 0.838 | 0.900 |
| **Bengali (`bn`)** | 42 (23) | **0.893** (`0.918` / `0.365`) | 0.902 | 0.877 | 0.878 | 0.629 | 0.895 |
| **Tamil (`ta`)** | 48 (25) | **0.819** (`0.741` / `0.628`) | 0.000 | 0.738 | 0.761 | 0.444 | 0.707 |
| **Hindi (`hi`)** | 102 (45) | **0.816** (`0.853` / `0.470`) | 0.790 | 0.786 | 0.782 | 0.667 | 0.802 |
| **Odia (`or`)** | 48 (23) | **0.811** (`0.823` / `0.532`) | 0.761 | 0.668 | 0.669 | 0.356 | 0.703 |
| **Punjabi (`pa`)** | 35 (20) | **0.805** (`0.851` / `0.619`) | 0.863 | 0.831 | 0.807 | -0.144 *(N=17)* | 0.789 |
| **Marathi (`mr`)** | 94 (42) | **0.794** (`0.805` / `0.548`) | 0.683 | 0.793 | 0.777 | 0.580 | 0.773 |
| **Malayalam (`ml`)** | 32 (21) | **0.779** (`0.695` / `0.803`) | 0.276 | 0.811 | 0.784 | -0.009 *(N=13)* | 0.868 |
| **Telugu (`te`)** | 82 (41) | **0.779** (`0.736` / `0.634`) | 0.444 | 0.685 | 0.701 | 0.593 | 0.737 |
| **Kannada (`kn`)** | 89 (40) | **0.760** (`0.820` / `0.576`) | 0.159 | 0.736 | 0.741 | 0.467 | 0.748 |

### Key Empirical Findings
1. **Hindi formulas collapse on Dravidian scripts:** Hardcoded Hindi constants (`hindi_readability_hgl`) saturate on longer agglutinative words (`ta`: `0.000`, `kn`: `0.159`, `ml`: `0.276`, `te`: `0.444`). Script-native *akshara*/*pulli*/*chillu* parsing plus per-language ridge calibration brings all 4 Dravidian languages to $\rho \in [0.760, 0.819]$ and QWK $\in [0.695, 0.820]$.
2. **Cross-lingual consistency on parallel documents:** Across `206` parallel stories/articles (`133` StoryWeaver + `73` Wikipedia) spanning 3+ languages, `indicread` achieves a mean cross-language score standard deviation of **`0.307`** (`0.278` on StoryWeaver, `0.360` on Wikipedia) and a mean pairwise cross-lingual rank correlation of **`0.806`** across 45 language pairs.
3. **Transparent within-domain evaluation:** Evaluating strictly inside StoryWeaver children's fiction (`Tiers 1–4`, excluding Wikipedia Tier 5) confirms genuine within-domain ordering in well-populated languages (`gu`: `0.838`, `hi`: `0.667`, `bn`: `0.629`, `te`: `0.593`, `mr`: `0.580`), while honestly exposing small-sample limits in `ml` (`N=13`) and `pa` (`N=17`).
4. **Strong zero-shot cross-lingual transfer (LOLO):** Holding out an entire language during training retains $\rho \in [0.703, 0.900]$ via learned `family` and `universal` fallback models.

---

## Quickstart

### Install locally
```bash
pip install -e .
```
Or run directly from the repository with `PYTHONPATH=src`.

### Score, Explain & Compare
```bash
# Score with sentence-by-sentence breakdown & hardest words
PYTHONPATH=src python3 -m indicread.cli score --lang ml --explain \
  --text "കുട്ടികൾ സ്കൂളിൽ പോയി. ജനാധിപത്യ ഭരണഘടനാ സംവിധാനത്തിൽ സ്ഥാപനപരമായ സുതാര്യത അത്യന്താപേക്ഷിതമാണ്."

# Side-by-side readability comparison between two passages
PYTHONPATH=src python3 -m indicread.cli compare --lang hi \
  --text-a "राम घर गया। उसने आम खाया।" \
  --text-b "संवैधानिक लोकतंत्र में संस्थागत उत्तरदायित्व एवं प्रशासनिक पारदर्शिता अत्यंत आवश्यक है।"

# Batch-score a JSONL or UTF-8 line-delimited text file
PYTHONPATH=src python3 -m indicread.cli batch --lang ta --input texts.jsonl --out scored.jsonl
```

### Python API
```python
from indicread import IndicReadScorer, extract_features

scorer = IndicReadScorer.load()
explained = scorer.explain("বসন্ত হলো শীত আর গ্রীষ্মের মধ্যের ঋতু।", language="bn")
print(explained.overall.predicted_tier, explained.overall.ease_score)
print(explained.sentences, explained.hardest_words)

feats = extract_features("मी शाळेत गेलो.", language="mr")
```

### Audit, Evaluate, Dashboard & Local Textbooks
```bash
# Audit corpus licensing, script purity, and split leakage
PYTHONPATH=src python3 -m indicread.cli audit --corpus data/benchmark.jsonl

# Cross-lingual parallel consistency audit
PYTHONPATH=src python3 -m indicread.cli cross-lingual --corpus data/benchmark.jsonl

# Generate Markdown report & standalone interactive HTML dashboard
PYTHONPATH=src python3 -m indicread.cli report --corpus data/benchmark.jsonl --out BENCHMARK_REPORT.md
PYTHONPATH=src python3 -m indicread.cli dashboard --corpus data/benchmark.jsonl --out BENCHMARK_DASHBOARD.html

# Inspect largest proxy-vs-prediction disagreements or export blind human review CSV
PYTHONPATH=src python3 -m indicread.cli inspect-errors --lang mr --limit 10
PYTHONPATH=src python3 -m indicread.cli export-blind-sheet --lang hi --limit 40 --out review_hi.csv
PYTHONPATH=src python3 -m indicread.cli audit-human-sheet --sheet review_hi.csv

# Private non-redistributed validation against local class-labeled .txt textbooks (e.g. NCERT)
python3 scripts/eval_local_textbooks.py --dir /path/to/local/textbooks_txt --lang hi
```

### Rebuild Corpus & Run Tests
```bash
python3 scripts/build_corpus.py
python3 scripts/run_benchmark.py
PYTHONPATH=src python3 -m unittest discover -s tests -v
```

---

## Repository Layout
- `src/indicread/scripts.py` — Unicode *akshara*, syllable, conjunct, *pulli*/*halant*, and Malayalam *chillu* analyzers (`hi`, `mr`, `bn`, `gu`, `pa`, `or`, `ta`, `te`, `kn`, `ml`)
- `src/indicread/features.py` — Script-native syntactic, lexical (`unique_word_len_chars`, `MATTR-20`), and orthographic features
- `src/indicread/baselines.py` — Reference implementations of `hindi-readability` (HRS/HGL/HCI), Sinha structural features, and length-only ablation
- `src/indicread/scorer.py` — Ridge-calibrated per-language + family/universal fallback scorers, feature attributions, and `explain()`
- `src/indicread/dataset.py` — Benchmark schema (`parallel_group_id`), anti-leakage document-grouped splitter, and corpus audit
- `src/indicread/eval.py` — Spearman $\rho$, Pearson $r$, pairwise concordance, QWK, bootstrap CIs, disagreement & cross-lingual parallel evaluators
- `src/indicread/dashboard.py` — Zero-dependency standalone HTML benchmark explorer generator
- `src/indicread/cli.py` — CLI (`score [--explain]`, `compare`, `batch`, `features`, `audit`, `train`, `eval`, `cross-lingual`, `report`, `dashboard`, `inspect-errors`, `export-blind-sheet`, `audit-human-sheet`)
- `scripts/eval_local_textbooks.py` — Private non-redistributive local textbook validation utility
- `data/benchmark.jsonl` — Audited 2,474-passage benchmark dataset (`CC BY 4.0` + `CC BY-SA 4.0`)
- `BENCHMARK_DASHBOARD.html`, `BENCHMARK_REPORT.md`, `DATA_CARD.md`, & `LICENSING.md`
