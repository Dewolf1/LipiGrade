import unittest

from indicread.features import MODEL_FEATURE_NAMES, compute_mattr, extract_features


class TestFeatures(unittest.TestCase):
    def test_empty_text_returns_zero_features(self):
        feats = extract_features("", language="hi")
        self.assertEqual(feats["word_count"], 0.0)
        for name in MODEL_FEATURE_NAMES:
            self.assertIn(name, feats)
            self.assertEqual(feats[name], 0.0)

    def test_complexity_gradient_across_hindi_texts(self):
        easy = "राम घर गया। उसने आम खाया। वह सो गया।"
        hard = (
            "संविधान की प्रस्तावना में भारत को एक संपूर्ण प्रभुत्व-संपन्न, समाजवादी, "
            "पंथनिरपेक्ष, लोकतंत्रात्मक गणराज्य घोषित किया गया है।"
        )
        f_easy = extract_features(easy, language="hi")
        f_hard = extract_features(hard, language="hi")
        self.assertGreater(f_hard["avg_sentence_len_words"], f_easy["avg_sentence_len_words"])
        self.assertGreater(f_hard["conjunct_per_100_aksharas"], f_easy["conjunct_per_100_aksharas"])
        self.assertGreater(f_hard["avg_word_len_aksharas"], f_easy["avg_word_len_aksharas"])

    def test_mattr_length_invariance(self):
        short = ["a", "b", "c", "d"]
        repeated = short * 15
        self.assertAlmostEqual(compute_mattr(short, window=20), 1.0)
        # Window 20 contains 5 copies of 4 unique tokens -> 4/20 = 0.20, regardless of total repeats
        self.assertAlmostEqual(compute_mattr(repeated, window=20), 0.20)
        self.assertAlmostEqual(compute_mattr(short * 30, window=20), 0.20)


if __name__ == "__main__":
    unittest.main()

