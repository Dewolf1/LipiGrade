# IndicRead Blind Human Rating Protocol (`annotations/RATING_PROTOCOL.md`)

## 1. Objective & Blinding Rules
Native or fluent adult readers rate short Indian-language text excerpts on an ordinal **1–5 reading-difficulty scale** independently of upstream editorial tags or source metadata.

Strict blinding constraints enforced across all exported rating sheets (`annotations/blind_sheets/blind_<lang>.csv` and `annotations/overlap_sheets/overlap_<lang>.csv`):
1. **Fixed-length excerpts:** Every stimulus is a contiguous, sentence-aligned excerpt targeting **`60` words** (`45–75` words where available), preventing raw passage length (`word_count`) from acting as a shortcut cue.
2. **Metadata hidden:** `difficulty_tier`, `raw_source_level`, `domain` (`children_fiction` vs. `encyclopedic_informational`), `source_name`, `source_title`, `source_url`, and all model predictions are **stripped** from rater spreadsheets.
3. **Zero pre-filled ratings:** `human_tier_1_to_5` and `confidence_1_to_3` are intentionally empty. Only native/fluent human annotators may populate them.

---

## 2. Sampling & 30-Passage Overlap Design
- **Per-language sheet (`blind_<lang>.csv`):** Stratified up to `150` blind fixed-length excerpts per language (`~30` shared overlap items + up to `120` unique items across tiers/domains, row-shuffled with `seed=42`).
- **30-passage agreement overlap (`is_overlap_30 = true`, also mirrored in `overlap_<lang>.csv`):** Exactly **`30` stratified excerpts per language** (`>= 2` independent raters per passage) are assigned to every rater in that language so inter-rater reliability can be quantified rigorously.
- Any language with `N < 20` rated passages, fewer than 3 tiers represented, or without completed `R >= 2` human overlap annotations is explicitly reported as **`unvalidated`**.

---

## 3. Ordinal 1–5 Scale & Anchor Examples

Raters judge **"How hard is this excerpt for a learner or reader to decode and comprehend smoothly?"** using **both** lexical/conceptual familiarity and script-structural density (sentence length, clause embedding, conjuncts/consonant clusters, morphology):

| Rating | Label | Linguistic & Structural Anchor Criteria | Anchor Example (Hindi / Devanagari Gloss) |
| :---: | --- | --- | --- |
| **1** | **Very Easy (Emergent)** | Everyday spoken concrete nouns/verbs; very short simple 1-clause sentences (`<= 7` words/sent); minimal or no consonant conjuncts (`संयुक्ताक्षर`); high repetition; familiar home/animal/play scenes. | *मीना घर आई। उसने पानी पिया। बिल्ली मेज़ के नीचे सो रही थी। बाहर धूप निकली थी।* ("Meena came home. She drank water. The cat was sleeping under the table. It was sunny outside.") |
| **2** | **Easy (Early Independent)** | Short narrative sentences (`7–12` words/sent); common compound verbs and inflections; occasional simple conjuncts (`स्कूल`, `अच्छा`, `बच्चा`); straightforward sequential plot or everyday explanation. | *रवि सुबह जल्दी उठा और स्कूल जाने की तैयारी करने लगा। रास्ते में उसे अपनी सहेली मिली जो नया बस्ता लेकर चल रही थी। दोनों हँसते हुए कक्षा में पहुँचे।* ("Ravi woke up early and got ready for school. On the way he met his friend carrying a new bag. Both reached class laughing.") |
| **3** | **Moderate (Developing Reader)** | Medium sentences (`11–16` words/sent) with basic subordination (`क्योंकि`, `जबकि`, `यदि`); mix of colloquial and standard register; moderate Sanskrit/Tatsama or literary vocabulary (`अभ्यास`, `प्रकृति`, `विज्ञान`); multiple narrative or causal steps. | *गाँव के पुस्तकालय में हर रविवार बच्चे कहानियाँ और विज्ञान की किताबें पढ़ने आते हैं। शिक्षकों का मानना है कि नियमित अभ्यास से उनकी समझ और शब्दावली दोनों मज़बूत होती हैं।* ("Children visit the village library every Sunday to read stories and science books. Teachers believe regular practice strengthens both comprehension and vocabulary.") |
| **4** | **Challenging (Proficient / Formal)** | Long multi-clause sentences (`15–22` words/sent); abstract concepts, passive/nominalized constructions, denser conjunct clusters and heavy morphology (`सशक्तिकरण`, `पर्यावरणीय`, `संतुलन`); formal journalistic or adolescent prose. | *ग्रामीण क्षेत्रों में जल संरक्षण के पारंपरिक तरीकों को आधुनिक सिंचाई प्रणाली के साथ जोड़ने से कृषि उत्पादन अधिक टिकाऊ बन सकता है, जिससे सूखे के प्रभाव को काफ़ी हद तक कम किया जा सकता है।* ("Combining traditional water-conservation methods with modern irrigation can make agriculture more sustainable, substantially reducing drought impact.") |
| **5** | **Advanced (Dense Encyclopedic / Academic)** | Long syntactically embedded sentences (`> 20` words/sent); dense abstract/technical Tatsama or Persian/Arabic/Dravidian classical terminology, multi-consonant ligatures (`संवैधानिक`, `पारिस्थितिकी`, `प्रौद्योगिकी`), compressed informational prose. | *संवैधानिक संस्थाओं की कार्यात्मक स्वायत्तता और राजकोषीय उत्तरदायित्व के मध्य संतुलन किसी भी लोकतांत्रिक शासन व्यवस्था की दीर्घकालिक स्थिरता एवं नीतिगत पारदर्शिता के लिए अनिवार्य माना जाता है।* ("Balance between institutional autonomy and fiscal accountability is considered essential for long-term stability and policy transparency in any democratic governance system.") |

### Rater Columns
- `human_tier_1_to_5`: Integer `1`, `2`, `3`, `4`, or `5` (required; leave blank if unreadable/corrupted).
- `confidence_1_to_3`: `1` (uncertain / borderline between adjacent tiers), `2` (fairly confident), `3` (confident).
- `notes`: Optional brief reason (e.g., unfamiliar dialect loanword, OCR/segmentation glitch, ambiguity between 2 and 3).

---

## 4. Computing Agreement & Scorer Validation
After collecting completed CSVs from `>= 2` independent raters (or combined columns `rater_1`, `rater_2`, ...), run:

```bash
PYTHONPATH=src python3 scripts/score_human_agreement.py \
  --corpus data/benchmark.jsonl \
  --sheets annotations/rater1_hi.csv annotations/rater2_hi.csv
```

The script reports (without modifying frozen model weights):
1. **Inter-rater reliability on the 30-passage overlap set (and all double-rated items):**
   - **Ordinal Krippendorff's alpha ($\alpha_{\text{ord}}$)** supporting `>= 2` raters and missing ratings.
   - **Pairwise Quadratic Weighted Kappa (QWK)** and **Linear Weighted Kappa (LWK)**.
   - Exact and within-1-tier (`+/- 1`) agreement rates.
2. **Rater-vs-Scorer & Rater-vs-Proxy alignment (All Tiers and Tiers 1–4 only, with 95% CIs where `N >= 20` and `>= 3` human tiers):**
   - Mean Human Rating vs. `indicread` calibrated prediction (**Spearman $\rho$**, QWK, MAE).
   - Mean Human Rating vs. `structural_formula`, `word_count_only`, `mean_sentence_length`, and `sinha_structural` baselines (**Spearman $\rho$**).
   - Mean Human Rating vs. upstream corpus `difficulty_tier` proxy (**Spearman $\rho$**, QWK).

