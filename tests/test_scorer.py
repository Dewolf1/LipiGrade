import tempfile
from pathlib import Path
import unittest

from indicread.dataset import build_record
from indicread.scorer import IndicReadScorer


def _make_sample_records():
    easy_texts = [
        ("doc1", "बिल्ली आई। दूध पी गई।"),
        ("doc2", "लड़का घर गया। आम खाया।"),
        ("doc3", "चिड़िया पेड़ पर बैठी। गाना गाया।"),
        ("doc4", "हवा चली। पत्ते हिले।"),
        ("doc5", "नदी में पानी है। नाव चली।"),
    ]
    hard_texts = [
        ("doc6", "संवैधानिक लोकतंत्र में संस्थागत पारदर्शिता और न्यायिक स्वतंत्रता अत्यंत महत्वपूर्ण सिद्धांत हैं।"),
        ("doc7", "अर्थशास्त्र में मुद्रास्फीति तथा राजकोषीय नीति के पारस्परिक संबंधों का विश्लेषण किया जाता है।"),
        ("doc8", "वैज्ञानिक अनुसंधान में परिकल्पना के परीक्षण हेतु प्रायोगिक प्रमाणों की आवश्यकता होती है।"),
        ("doc9", "पर्यावरणीय असंतुलन के कारण जैवविविधता पर गंभीर प्रतिकूल प्रभाव परिलक्षित हो रहे हैं।"),
        ("doc10", "प्रौद्योगिकी के तीव्र विकास ने समकालीन संचार प्रणालियों की संरचना को रूपांतरित किया है।"),
    ]
    records = []
    for idx, (doc, txt) in enumerate(easy_texts):
        records.append(
            build_record(
                record_id=f"hi-e-{idx}",
                language="hi",
                text=txt,
                difficulty_tier=1,
                raw_source_level="storyweaver_level_1",
                label_basis="pratham_reading_level",
                domain="children_fiction",
                source_name="test",
                source_doc_id=doc,
                source_title=doc,
                source_url="https://example.org",
                author="test",
                license_name="CC BY 4.0",
                attribution="test",
                split="train" if idx < 4 else "dev",
            )
        )
    for idx, (doc, txt) in enumerate(hard_texts):
        records.append(
            build_record(
                record_id=f"hi-h-{idx}",
                language="hi",
                text=txt,
                difficulty_tier=5,
                raw_source_level="wikipedia_encyclopedic",
                label_basis="wikimedia_encyclopedic_prose",
                domain="encyclopedic_informational",
                source_name="test",
                source_doc_id=doc,
                source_title=doc,
                source_url="https://example.org",
                author="test",
                license_name="CC BY-SA 4.0",
                attribution="test",
                split="train" if idx < 4 else "dev",
            )
        )
    return records


class TestScorer(unittest.TestCase):
    def test_fit_predict_save_and_load(self):
        recs = _make_sample_records()
        train = [r for r in recs if r.split == "train"]
        dev = [r for r in recs if r.split == "dev"]
        scorer = IndicReadScorer.fit_corpus(train, dev_records=dev)
        self.assertIn("hi", scorer.models)

        easy_res = scorer.score("लड़की स्कूल गई। उसने किताब पढ़ी।", language="hi")
        hard_res = scorer.score(
            "अंतरराष्ट्रीय संबंधों के अध्ययन में भू-राजनीतिक समीकरणों तथा कूटनीतिक वार्ताओं की निर्णायक भूमिका रहती है।",
            language="hi",
        )
        self.assertLess(easy_res.predicted_score, hard_res.predicted_score)
        self.assertTrue(easy_res.calibrated)
        self.assertTrue(len(hard_res.contributions) > 0)

        with tempfile.TemporaryDirectory() as tmpdir:
            wpath = Path(tmpdir) / "weights.json"
            scorer.save(wpath)
            reloaded = IndicReadScorer.load(wpath)
            res2 = reloaded.score("लड़की स्कूल गई। उसने किताब पढ़ी।", language="hi")
            self.assertAlmostEqual(easy_res.predicted_score, res2.predicted_score, places=5)

            # Unseen language should use learned universal fallback rather than uncalibrated heuristic
            unseen = reloaded.score("ગુજરાતી વાક્ય સરળ છે.", language="gu")
            self.assertTrue(unseen.calibrated)
            self.assertIn(unseen.model_scope, {"family:indo_aryan", "universal"})

        # Sentence and word explainability
        explained = scorer.explain(
            "लड़की घर गई। संविधान की प्रस्तावना लोकतंत्र का आधारस्तंभ है।",
            language="hi",
        )
        self.assertEqual(len(explained.sentences), 2)
        self.assertGreater(explained.sentences[1].predicted_score, explained.sentences[0].predicted_score)
        self.assertTrue(any(w.word == "प्रस्तावना" for w in explained.hardest_words))

class TestInvalidInput(unittest.TestCase):
    def test_non_indic_text_flagged(self):
        r = IndicReadScorer().score("Hello world", language="hi")
        self.assertFalse(r.valid)
        self.assertIn("script_purity", r.warning)

    def test_hindi_text_valid(self):
        r = IndicReadScorer().score("बिल्ली आई। दूध पी गई।", language="hi")
        self.assertTrue(r.valid)
        self.assertEqual(r.warning, "")


if __name__ == "__main__":
    unittest.main()
