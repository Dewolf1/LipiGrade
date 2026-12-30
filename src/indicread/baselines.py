"""Reference implementations of published Indic readability baselines for benchmarking."""

from __future__ import annotations

from dataclasses import dataclass

from indicread.features import extract_features
from indicread.scripts import analyze_text


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


@dataclass(frozen=True)
class BaselineScore:
    """Standardized output container for baseline readability scorers."""

    name: str
    difficulty_score: float  # Higher = harder (aligned with corpus difficulty_tier)
    ease_score: float        # Higher = easier (0-100 style)
    grade_estimate: float
    details: dict[str, float]


class HindiReadabilityBaseline:
    """Reference implementation of the published `hindi-readability` formulas (HRS, HGL, HCI).

    Reference formulas:
      HRS = 206.0 - 60.0*ASW - 1.8*AWS - 70.0*CD - 8.0*MC
      HGL = 10.083 - 0.1088*HRS
      HCI = 0.40*syl_score + 0.20*sent_score + 0.25*conjunct_score + 0.15*matra_score

    Note: In the original formulation, CD relies on virama (U+094D) conjunct density for
    Devanagari. Evaluating it across languages/tiers shows where fixed 49-sentence coefficients
    and virama-heavy assumptions break down.
    """

    name = "hindi_readability_hrs"

    def score(self, text: str, language: str = "hi") -> BaselineScore:
        analysis = analyze_text(text, language=language)
        wc = analysis.word_count
        sc = max(analysis.sentence_count, 1)
        if wc == 0:
            return BaselineScore(
                name=self.name,
                difficulty_score=0.0,
                ease_score=100.0,
                grade_estimate=1.0,
                details={"hrs": 100.0, "hgl": 1.0, "hci": 0.0},
            )

        asw = analysis.syllable_count / wc
        aws = wc / sc
        # In hindi-readability, conjunct density counts virama-linked consonants per word.
        cd = analysis.conjunct_count / wc
        mc = (analysis.heavy_matra_count / analysis.matra_count) if analysis.matra_count > 0 else 0.0

        raw_hrs = 206.0 - (60.0 * asw) - (1.8 * aws) - (70.0 * cd) - (8.0 * mc)
        hrs = _clamp(raw_hrs, 0.0, 100.0)
        hgl = max(1.0, 10.083 - (0.1088 * hrs))

        syl_score = _clamp((asw - 1.0) / 3.0, 0.0, 1.0)
        sent_score = _clamp(aws / 30.0, 0.0, 1.0)
        conj_score = _clamp(cd / 0.8, 0.0, 1.0)
        matra_score = _clamp(mc, 0.0, 1.0)
        hci = (0.40 * syl_score) + (0.20 * sent_score) + (0.25 * conj_score) + (0.15 * matra_score)

        return BaselineScore(
            name=self.name,
            difficulty_score=hgl,
            ease_score=hrs,
            grade_estimate=hgl,
            details={
                "hrs": hrs,
                "raw_hrs": raw_hrs,
                "hgl": hgl,
                "hci": hci,
                "asw": asw,
                "aws": aws,
                "cd": cd,
                "mc": mc,
            },
        )


class SinhaBaseline:
    """Structural feature baseline inspired by Sinha et al. (COLING 2012) for Hindi/Bangla.

    Combines average word length (chars), average sentence length (words), jukta-akshara
    (conjunct) density, and polysyllabic word ratio into a simple structural index.
    """

    name = "sinha_structural"

    def score(self, text: str, language: str = "hi") -> BaselineScore:
        feats = extract_features(text, language=language)
        asl = feats["avg_sentence_len_words"]
        awl = feats["avg_word_len_chars"]
        pjw = feats["conjunct_per_word"]
        psw = feats["polysyllabic_word_ratio_3plus"]

        # Interpretable dimensionless composite aligned with difficulty (higher = harder)
        difficulty = (0.08 * asl) + (0.35 * awl) + (1.20 * pjw) + (2.00 * psw)
        ease = _clamp(100.0 - difficulty * 12.0, 0.0, 100.0)
        return BaselineScore(
            name=self.name,
            difficulty_score=difficulty,
            ease_score=ease,
            grade_estimate=difficulty,
            details={
                "asl": asl,
                "awl": awl,
                "pjw": pjw,
                "psw": psw,
            },
        )


class StructuralFormulaBaseline:
    """Fixed linear baseline combining average sentence length and average word character length.

    Computes:
      difficulty = 0.10 * avg_sentence_len_words + 0.45 * avg_word_len_chars
    (Notice: uses sentence length and word length, not total passage word count.)
    """

    name = "structural_formula"

    def score(self, text: str, language: str = "hi") -> BaselineScore:
        feats = extract_features(text, language=language)
        asl = feats["avg_sentence_len_words"]
        awl = feats["avg_word_len_chars"]
        difficulty = (0.10 * asl) + (0.45 * awl)
        ease = _clamp(100.0 - difficulty * 12.0, 0.0, 100.0)
        return BaselineScore(
            name=self.name,
            difficulty_score=difficulty,
            ease_score=ease,
            grade_estimate=difficulty,
            details={"asl": asl, "awl": awl},
        )

