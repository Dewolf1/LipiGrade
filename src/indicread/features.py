"""Script-native and cross-lingual linguistic complexity feature extraction."""

from __future__ import annotations

import math

import numpy as np

from indicread.scripts import TextAnalysis, analyze_text

# Non-redundant calibrated model features (all raw features remain in extract_features).
MODEL_FEATURE_NAMES: tuple[str, ...] = (
    "log_avg_sentence_len",
    "p90_sentence_len_words",
    "clause_punct_per_sentence",
    "avg_word_len_syllables",
    "avg_word_len_chars",
    "unique_word_len_chars",
    "conjunct_per_100_aksharas",
    "conjunct_word_ratio",
    "coda_virama_per_word",
    "matra_per_akshara",
    "heavy_matra_ratio",
    "polysyllabic_word_ratio_3plus",
    "long_word_ratio_chars",
    "mattr_20",
)

FEATURE_DESCRIPTIONS: dict[str, str] = {
    "avg_sentence_len_words": "Average words per sentence (syntactic span)",
    "log_avg_sentence_len": "Log(1 + average words per sentence) for skewed long clauses",
    "p90_sentence_len_words": "90th-percentile sentence length in words",
    "clause_punct_per_sentence": "Intra-sentence clause punctuation marks per sentence",
    "avg_word_len_aksharas": "Average orthographic aksharas per word",
    "avg_word_len_syllables": "Average vowel-headed prosodic syllables per word",
    "avg_word_len_chars": "Average target-script Unicode characters per word",
    "unique_word_len_chars": "Mean character length across unique word types",
    "conjunct_per_word": "Average virama-linked consonant conjuncts per word",
    "conjunct_per_100_aksharas": "Conjunct transitions per 100 aksharas (tatsam / cluster load)",
    "conjunct_word_ratio": "Fraction of words containing at least one conjunct",
    "coda_virama_per_word": "Average dead-consonant / pulli codas per word",
    "matra_per_akshara": "Dependent vowel signs per akshara",
    "heavy_matra_ratio": "Share of matras that are long/heavy vowels",
    "heavy_syllable_ratio": "Share of syllables carrying long vowel, conjunct, coda, or modifier",
    "polysyllabic_word_ratio_3plus": "Fraction of words with >= 3 prosodic syllables",
    "polysyllabic_word_ratio_4plus": "Fraction of words with >= 4 prosodic syllables",
    "long_word_ratio_chars": "Fraction of words with >= 8 target-script characters",
    "mattr_20": "Moving-average type-token ratio (20-word window, lexical diversity)",
}


def compute_mattr(tokens: list[str], window: int = 20) -> float:
    """Compute Moving-Average Type-Token Ratio for length-invariant lexical diversity."""
    n = len(tokens)
    if n == 0:
        return 0.0
    if n <= window:
        return len(set(tokens)) / n
    total = 0.0
    num_windows = n - window + 1
    for idx in range(num_windows):
        total += len(set(tokens[idx : idx + window])) / window
    return total / num_windows


def features_from_analysis(analysis: TextAnalysis) -> dict[str, float]:
    """Convert a TextAnalysis object into numeric readability features."""
    wc = analysis.word_count
    sc = analysis.sentence_count
    ac = analysis.akshara_count
    syc = analysis.syllable_count
    mc = analysis.matra_count

    zero_keys = (
        "avg_sentence_len_words",
        "avg_word_len_aksharas",
        "avg_word_len_syllables",
        "avg_word_len_chars",
        "conjunct_per_word",
        "conjunct_per_100_aksharas",
        "coda_virama_per_word",
        "matra_per_akshara",
        "heavy_matra_ratio",
        "heavy_syllable_ratio",
        "polysyllabic_word_ratio_3plus",
        "polysyllabic_word_ratio_4plus",
        "long_word_ratio_chars",
        "type_token_ratio",
        "mattr_20",
        *MODEL_FEATURE_NAMES,
    )

    if wc == 0:
        return {
            "word_count": 0.0,
            "sentence_count": float(sc),
            "script_purity": float(analysis.script_purity),
            **{name: 0.0 for name in dict.fromkeys(zero_keys)},
        }

    words = analysis.words
    word_strings = [w.word for w in words]
    total_word_chars = sum(w.char_count for w in words)
    poly_3 = sum(1 for w in words if w.syllable_count >= 3)
    poly_4 = sum(1 for w in words if w.syllable_count >= 4)
    long_chars = sum(1 for w in words if w.char_count >= 8)
    conj_words = sum(1 for w in words if w.conjunct_count > 0)

    unique_chars_by_word: dict[str, int] = {}
    for w in words:
        unique_chars_by_word[w.word] = w.char_count
    unique_len_mean = (
        sum(unique_chars_by_word.values()) / len(unique_chars_by_word)
        if unique_chars_by_word
        else 0.0
    )

    asl = wc / max(sc, 1)
    sent_counts = [c for c in analysis.sentence_word_counts if c > 0] or [wc]
    p90_sent = float(np.percentile(sent_counts, 90))

    return {
        "word_count": float(wc),
        "sentence_count": float(sc),
        "script_purity": float(analysis.script_purity),
        "avg_sentence_len_words": asl,
        "log_avg_sentence_len": math.log1p(asl),
        "p90_sentence_len_words": p90_sent,
        "clause_punct_per_sentence": analysis.clause_punct_count / max(sc, 1),
        "avg_word_len_aksharas": ac / wc,
        "avg_word_len_syllables": syc / wc,
        "avg_word_len_chars": total_word_chars / wc,
        "unique_word_len_chars": unique_len_mean,
        "conjunct_per_word": analysis.conjunct_count / wc,
        "conjunct_per_100_aksharas": (100.0 * analysis.conjunct_count / ac) if ac > 0 else 0.0,
        "conjunct_word_ratio": conj_words / wc,
        "coda_virama_per_word": analysis.coda_virama_count / wc,
        "matra_per_akshara": (mc / ac) if ac > 0 else 0.0,
        "heavy_matra_ratio": (analysis.heavy_matra_count / mc) if mc > 0 else 0.0,
        "heavy_syllable_ratio": (analysis.heavy_syllable_count / syc) if syc > 0 else 0.0,
        "polysyllabic_word_ratio_3plus": poly_3 / wc,
        "polysyllabic_word_ratio_4plus": poly_4 / wc,
        "long_word_ratio_chars": long_chars / wc,
        "type_token_ratio": len(unique_chars_by_word) / wc,
        "mattr_20": compute_mattr(word_strings, window=20),
    }


def extract_features(text: str, language: str = "hi") -> dict[str, float]:
    """Extract all readability features directly from raw text and language code."""
    return features_from_analysis(analyze_text(text, language=language))
