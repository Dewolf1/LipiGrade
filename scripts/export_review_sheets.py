"""Export blank stratified fixed-length blind human-rating sheets, 30-passage overlap
agreement sets, and per-script segmentation verification vectors.

All difficulty tiers, domains, and source metadata are hidden from raters, and no
human ratings are pre-filled.
"""

from __future__ import annotations

import csv
from pathlib import Path
import random
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from indicread.dataset import load_corpus
from indicread.scripts import (
    LANGUAGE_NAMES,
    SUPPORTED_LANGUAGES,
    analyze_word,
    normalize_text,
    tokenize_words,
)

_SENT_KEEP_RE = re.compile(r"[^।\u0964\u0965.!?\n]+(?:[।\u0964\u0965.!?]+|$)")


def split_sentences_preserve(text: str) -> list[str]:
    """Split text into sentences while retaining trailing sentence delimiters."""
    norm = normalize_text(text)
    out: list[str] = []
    for match in _SENT_KEEP_RE.finditer(norm):
        sent = match.group(0).strip()
        if sent and any(ch.isalpha() for ch in sent):
            out.append(sent)
    return out


def extract_fixed_window(
    text: str,
    language: str,
    target_words: int = 60,
    min_words: int = 40,
    max_words: int = 80,
) -> tuple[str | None, int]:
    """Extract the contiguous sentence-aligned excerpt closest to `target_words`."""
    spec = SUPPORTED_LANGUAGES[language]
    sents = split_sentences_preserve(text)
    if not sents:
        return None, 0
    wcs = [len(tokenize_words(s, spec)) for s in sents]
    best: tuple[str, int] | None = None
    best_diff = 10**9
    for i in range(len(sents)):
        cw = 0
        for j in range(i, len(sents)):
            cw += wcs[j]
            if min_words <= cw <= max_words:
                diff = abs(cw - target_words)
                if diff < best_diff:
                    best_diff = diff
                    best = (" ".join(sents[i : j + 1]), cw)
            elif cw > max_words:
                break
    return best if best is not None else (None, 0)


SEGMENTATION_VECTORS: dict[str, list[tuple[str, str]]] = {
    "hi": [
        ("कमल", "3 simple CV aksharas, 0 conjuncts"),
        ("प्रस्तावना", "4 aksharas, 2 ligature conjuncts (प्र, स्त)"),
        ("संविधान", "4 aksharas, anusvara modifier + matras"),
        ("महत्वपूर्ण", "5 aksharas, 2 conjuncts (त्व, र्ण)"),
        ("क़िताब", "3 aksharas, nukta consonant क़"),
        ("ऋतु", "2 aksharas, vocalic ऋ vowel"),
    ],
    "mr": [
        ("सूर्‍य", "2 aksharas, 1 conjunct (ZWJ eyelash-ra)"),
        ("शाळेत", "3 aksharas, retroflex ळ + matra"),
        ("रांगोळ्या", "3 aksharas, 1 conjunct (ळ्या)"),
        ("पृथ्वी", "2 aksharas, 1 conjunct (थ्वी) + vocalic matra"),
        ("स्वतः", "2 aksharas, 1 conjunct (स्व) + visarga"),
    ],
    "bn": [
        ("কলম", "3 simple aksharas, 0 conjuncts"),
        ("বিজ্ঞান", "3 aksharas, 1 conjunct (জ্ঞা)"),
        ("হঠাৎ", "3 aksharas, standalone Khanda Ta (ৎ) coda"),
        ("স্বাধীনতা", "4 aksharas, 1 conjunct (স্বা)"),
        ("চাঁদ", "2 aksharas, chandrabindu modifier"),
    ],
    "gu": [
        ("કમળ", "3 simple aksharas, 0 conjuncts"),
        ("પુસ્તક", "3 aksharas, 1 conjunct (સ્ત)"),
        ("સ્વતંત્રતા", "4 aksharas, 2 conjuncts (સ્વ, ત્ર)"),
        ("શ્રમ", "2 aksharas, 1 conjunct (શ્ર)"),
        ("ઋતુ", "2 aksharas, vocalic ઋ"),
    ],
    "pa": [
        ("ਕਮਲ", "3 simple aksharas, 0 conjuncts"),
        ("ਪ੍ਰਗਤੀ", "3 aksharas, 1 subjoined pairin conjunct (ਪ੍ਰ)"),
        ("ਬੱਚਾ", "2 aksharas, Addak (ੱ) gemination modifier"),
        ("ਪੰਜਾਬੀ", "3 aksharas, Tippi (ੰ) nasal modifier"),
        ("ਸ੍ਵੈ", "1 akshara, 1 conjunct (ਸ੍ਵੈ)"),
    ],
    "or": [
        ("କମଳ", "3 simple aksharas, 0 conjuncts"),
        ("ବିଦ୍ୟାଳୟ", "4 aksharas, 1 conjunct (ଦ୍ୟା)"),
        ("ସ୍ୱାଧୀନତା", "4 aksharas, 1 conjunct (ସ୍ୱା)"),
        ("ଓଡ଼ିଆ", "3 aksharas, flapped ଡ଼ି"),
        ("ପ୍ରକୃତି", "3 aksharas, 1 conjunct (ପ୍ର) + vocalic matra"),
    ],
    "ta": [
        ("மரம்", "3 Tamil ezhuththu, 1 word-final pulli coda (ம்), 0 ligatures"),
        ("அம்மா", "3 Tamil ezhuththu, 1 pulli mei (ம்), 2 prosodic syllables"),
        ("தமிழ்", "3 Tamil ezhuththu, 1 word-final pulli coda (ழ்)"),
        ("பள்ளிக்கு", "5 Tamil ezhuththu, 2 pulli mei codas (ள், க்)"),
        ("நன்றி", "3 Tamil ezhuththu, 1 pulli mei (ன்)"),
    ],
    "te": [
        ("కమలం", "3 aksharas, anusvara modifier"),
        ("పుస్తకాలు", "4 aksharas, 1 conjunct (స్త)"),
        ("విద్యార్థులు", "4 aksharas, 2 conjuncts (ద్యా, ర్థు)"),
        ("రాష్ట్రం", "2 aksharas, 2-link conjunct (ష్ట్ర)"),
        ("అమ్మ", "2 aksharas, geminate conjunct (మ్మ)"),
    ],
    "kn": [
        ("ಕಮಲ", "3 simple aksharas, 0 conjuncts"),
        ("ಶಾಲೆಗೆ", "3 aksharas, 0 conjuncts"),
        ("ವಿದ್ಯಾರ್ಥಿ", "3 aksharas, 2 conjuncts (ದ್ಯಾ, ರ್ಥಿ)"),
        ("ಸ್ವಾತಂತ್ರ್ಯ", "3 aksharas, multi-consonant conjuncts (ಸ್ವಾ, ತ್ರ್ಯ)"),
        ("ಹಣ್ಣು", "2 aksharas, geminate conjunct (ಣ್ಣು)"),
    ],
    "ml": [
        ("മരം", "3 aksharas, anusvara"),
        ("കുട്ടികൾ", "4 aksharas, 1 conjunct (ട്ടി) + chillu coda (ൾ)"),
        ("വിദ്യാലയം", "4 aksharas, 1 conjunct (ദ്യാ)"),
        ("അത്യന്താപേക്ഷിതമാണ്", "7 aksharas, 3 conjuncts"),
        ("വീട്", "2 aksharas, samvruthokaram word-final virama coda"),
    ],
}


def _stratified_sample(items_with_win: list[tuple], limit: int, seed: int) -> list[tuple]:
    rng = random.Random(seed)
    by_tier: dict[int, list[tuple]] = {}
    for item in items_with_win:
        rec = item[0]
        by_tier.setdefault(rec.difficulty_tier, []).append(item)
    for bucket in by_tier.values():
        rng.shuffle(bucket)
        bucket.sort(key=lambda x: 0 if x[0].split == "test" else (1 if x[0].split == "dev" else 2))

    sampled: list[tuple] = []
    idx = 0
    while len(sampled) < min(limit, len(items_with_win)):
        added = False
        for tier in sorted(by_tier):
            if idx < len(by_tier[tier]):
                sampled.append(by_tier[tier][idx])
                added = True
                if len(sampled) >= min(limit, len(items_with_win)):
                    break
        if not added:
            break
        idx += 1
    rng.shuffle(sampled)
    return sampled


def export_blind_sheets(
    limit_per_lang: int = 150, overlap_count: int = 30, seed: int = 42
) -> tuple[list[Path], list[Path]]:
    blind_dir = ROOT / "annotations" / "blind_sheets"
    overlap_dir = ROOT / "annotations" / "overlap_sheets"
    blind_dir.mkdir(parents=True, exist_ok=True)
    overlap_dir.mkdir(parents=True, exist_ok=True)

    # Note: sample strictly from benchmark.jsonl so fresh_holdout remains untouched
    records = load_corpus(ROOT / "data" / "benchmark.jsonl")

    blind_paths: list[Path] = []
    overlap_paths: list[Path] = []
    for lang in sorted(SUPPORTED_LANGUAGES):
        candidates: list[tuple] = []
        for rec in records:
            if rec.language != lang:
                continue
            wtxt, wc = extract_fixed_window(rec.text, lang)
            if wtxt is not None:
                candidates.append((rec, wtxt, wc))

        sampled = _stratified_sample(candidates, limit=limit_per_lang, seed=seed)
        # Select stratified 30-passage agreement overlap subset from sampled pool
        overlap_picked = _stratified_sample(sampled, limit=min(overlap_count, len(sampled)), seed=seed + 100)
        overlap_ids = {item[0].id for item in overlap_picked}

        out_blind = blind_dir / f"blind_{lang}.csv"
        with out_blind.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.writer(fh)
            writer.writerow([
                "id",
                "language",
                "excerpt_word_count",
                "is_overlap_30",
                "text",
                "rater_id",
                "human_tier_1_to_5",
                "confidence_1_to_3",
                "notes",
            ])
            for rec, wtxt, wc in sampled:
                writer.writerow([
                    rec.id,
                    rec.language,
                    wc,
                    "true" if rec.id in overlap_ids else "false",
                    wtxt,
                    "",
                    "",
                    "",
                    "",
                ])
        blind_paths.append(out_blind)

        out_overlap = overlap_dir / f"overlap_{lang}.csv"
        with out_overlap.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.writer(fh)
            writer.writerow([
                "id",
                "language",
                "excerpt_word_count",
                "is_overlap_30",
                "text",
                "rater_1",
                "rater_2",
                "rater_3",
                "notes",
            ])
            for rec, wtxt, wc in overlap_picked:
                writer.writerow([
                    rec.id,
                    rec.language,
                    wc,
                    "true",
                    wtxt,
                    "",
                    "",
                    "",
                    "",
                ])
        overlap_paths.append(out_overlap)

    return blind_paths, overlap_paths


def export_segmentation_vectors() -> Path:
    out_path = ROOT / "annotations" / "script_segmentation_vectors.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow([
            "language",
            "language_name",
            "script",
            "word",
            "akshara_count",
            "syllable_count",
            "conjunct_count",
            "coda_virama_count",
            "matra_count",
            "linguistic_note",
            "native_reviewer_ok",
            "reviewer_notes",
        ])
        for lang, pairs in SEGMENTATION_VECTORS.items():
            spec = SUPPORTED_LANGUAGES[lang]
            for word, note in pairs:
                ws = analyze_word(word, spec)
                writer.writerow([
                    lang,
                    LANGUAGE_NAMES[lang],
                    spec.name,
                    ws.word,
                    ws.akshara_count,
                    ws.syllable_count,
                    ws.conjunct_count,
                    ws.coda_virama_count,
                    ws.matra_count,
                    note,
                    "",
                    "",
                ])
    return out_path


def main() -> int:
    blind_paths, overlap_paths = export_blind_sheets(limit_per_lang=150, overlap_count=30, seed=42)
    vec_path = export_segmentation_vectors()
    print(f"Exported {len(blind_paths)} fixed-length blind sheets to annotations/blind_sheets/ (unrated)")
    print(f"Exported {len(overlap_paths)} 30-passage overlap sheets to annotations/overlap_sheets/ (unrated)")
    print(f"Exported script segmentation test vectors to {vec_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
