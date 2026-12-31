import unittest

from indicread.baselines import HindiReadabilityBaseline, SinhaBaseline, StructuralFormulaBaseline


class TestBaselines(unittest.TestCase):
    def test_hindi_baseline_name_matches_difficulty_metric(self):
        baseline = HindiReadabilityBaseline()
        self.assertEqual(baseline.name, "hindi_readability_hgl")
        for text in ("बिल्ली दूध पीती है।", ""):
            with self.subTest(text=text):
                result = baseline.score(text, language="hi")
                self.assertEqual(result.name, baseline.name)
                self.assertIn("hrs", result.details)
                self.assertIn("hgl", result.details)

    def test_hindi_readability_formula_ordering(self):
        easy = "बिल्ली दूध पीती है। कुत्ता दौड़ता है।"
        hard = "प्रशासनिक पारदर्शिता एवं संवैधानिक उत्तरदायित्व लोकतांत्रिक व्यवस्था के आधारस्तंभ हैं।"
        b = HindiReadabilityBaseline()
        r_easy = b.score(easy, language="hi")
        r_hard = b.score(hard, language="hi")
        self.assertGreater(r_easy.ease_score, r_hard.ease_score)
        self.assertGreater(r_hard.difficulty_score, r_easy.difficulty_score)
        self.assertGreater(r_hard.details["hci"], r_easy.details["hci"])

    def test_sinha_and_structural_formula_baselines_across_languages(self):
        ta_easy = "பூனை பால் குடித்தது. நாய் ஓடியது."
        ta_hard = "பொருளாதார மேம்பாட்டிற்கான கட்டமைப்பு சீர்திருத்தங்கள் அறிவியல் தொழில்நுட்ப வளர்ச்சியைச் சார்ந்துள்ளன."
        for cls in (SinhaBaseline, StructuralFormulaBaseline):
            scorer = cls()
            s1 = scorer.score(ta_easy, language="ta")
            s2 = scorer.score(ta_hard, language="ta")
            self.assertGreater(s2.difficulty_score, s1.difficulty_score)


if __name__ == "__main__":
    unittest.main()

