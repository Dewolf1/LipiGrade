# Copyright & Licensing Audit for Indian Readability Corpora

Before redistributing any grade-labeled or educational Indian-language corpus, every source must be audited separately. "Free to download for students" does **not** mean "openly redistributable as an NLP dataset."

## 1. Sources Excluded from Redistribution

| Source | Typical License / Legal Status | Why Excluded from `data/benchmark.jsonl` |
| --- | --- | --- |
| **NCERT Textbooks** (including ePathshala PDFs) | Copyright NCERT; hosted on DIKSHA under `CC BY-NC-ND` / institutional copyright restrictions | Prohibits unauthorized republication, commercial use, and derivative dataset redistribution without written permission from Publication Division, NCERT. |
| **Maharashtra Balbharati** | State Board Copyright + commercial licensing policy | Prohibits third-party reproduction or derivative content packaging without registration/licensing clearance. |
| **Tamil Nadu Textbook & Educational Services Corp (TNTBESC) / State SCERTs** | State Copyright / educational access | Free for student/teacher reading, but not released under a permissive `CC BY` or `CC BY-SA` redistribution license. |
| **NIOS (Open Schooling)** | Institutional / Government Copyright | Freely readable for open learners, but restricts unauthorized repackaging and redistribution. |

### Private Local Evaluation Option
Researchers who hold independent permission or download official NCERT/state textbook PDFs locally for private non-redistributed validation can score local files with `indicread score --file ...` or build a private JSONL evaluated with `indicread eval`, without committing or redistributing copyrighted textbook text.

---

## 2. Openly Licensed Sources Included in `data/benchmark.jsonl`

Every passage redistributed in `data/benchmark.jsonl` is restricted to one of the permissive/share-alike licenses enforced by `indicread.dataset.ALLOWED_LICENSES`, and carries per-record `license`, `author`, `source_url`, and `attribution` fields:

1. **Pratham Books StoryWeaver (`global-asp/pb-source` + StoryWeaver Reading Levels 1–4)**
   - **License:** `CC BY 4.0` (Creative Commons Attribution 4.0 International)
   - **Filtering rule:** `scripts/build_corpus.py` parses each file's license header and explicitly rejects any entry tagged `CC-BY-NC` or `CC-BY-ND` or lacking `CC-BY`.
   - **Why used:** Provides clean native-authored and professionally translated children's passages in Hindi, Bengali, Tamil, and Marathi with explicit literacy progression labels (Levels 1–4).

2. **Wikipedia (`{hi,bn,ta,mr}.wikipedia.org`)**
   - **License:** `CC BY-SA 4.0` (Creative Commons Attribution-ShareAlike 4.0 International)
   - **Why used:** Bridges the upper-grade / adult formal-prose gap (Tier 5: secondary/academic informational register across science, civics, economics, history, and technology) where `CC BY` leveled children's storybooks stop.

3. **Additional Open-Licensed Candidates for Future Expansion**
   - **NROER (National Repository of Open Educational Resources, NCERT):** Repository multimedia/OER assets carry `CC BY-SA` (distinct from standard NCERT textbooks).
   - **Wikisource / Wikibooks (`{hi,bn,ta,mr}.wikisource.org`, `wikibooks.org`):** Public Domain works and `CC BY-SA 4.0` community texts.
   - **Note on `data/benchmark.jsonl` ShareAlike compatibility:** Because `data/benchmark.jsonl` bundles `CC BY 4.0` passages alongside `CC BY-SA 4.0` Wikipedia passages, any redistribution of the combined bundle must honor the attribution terms of `CC BY 4.0` records and the `CC BY-SA 4.0` share-alike obligation on the Wikipedia subset (or filter strictly on `license == "CC BY 4.0"` if a `CC BY`-only subset is needed).

