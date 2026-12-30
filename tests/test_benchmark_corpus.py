from pathlib import Path
import unittest

from indicread.dataset import audit_corpus_files, load_corpus
from indicread.scorer import IndicReadScorer

ROOT = Path(__file__).resolve().parents[1]
ALL_TEN_LANGUAGES = {"bn", "gu", "hi", "kn", "ml", "mr", "or", "pa", "ta", "te"}


class TestShippedBenchmarkCorpus(unittest.TestCase):
    def test_shipped_corpus_passes_full_audit(self):
        sw_path = ROOT / "data" / "storyweaver.jsonl"
        wp_path = ROOT / "data" / "wikipedia.jsonl"
        self.assertTrue(sw_path.exists(), "data/storyweaver.jsonl must exist")
        self.assertTrue(wp_path.exists(), "data/wikipedia.jsonl must exist")
        self.assertFalse((ROOT / "data" / "benchmark.jsonl").exists(), "mixed benchmark.jsonl must remain split")

        sw_records = load_corpus(sw_path)
        wp_records = load_corpus(wp_path)
        self.assertEqual({r.license for r in sw_records}, {"CC BY 4.0"})
        self.assertEqual({r.license for r in wp_records}, {"CC BY-SA 4.0"})

        records = load_corpus([sw_path, wp_path])
        self.assertEqual(len(records), len(sw_records) + len(wp_records))
        self.assertGreaterEqual(len(records), 2000)

        report = audit_corpus_files([sw_path, wp_path], min_words=12, min_purity=0.80, release=True)
        self.assertTrue(report.passed, msg=f"Corpus audit errors: {report.errors[:5]}")
        self.assertEqual(report.warnings, [])
        self.assertEqual(set(report.languages), ALL_TEN_LANGUAGES)
        self.assertEqual(set(report.splits), {"dev", "test", "train"})
        self.assertIsNotNone(report.wikipedia_audit)
        self.assertEqual(report.wikipedia_audit["total_wikipedia_records"], len(wp_records))
        self.assertEqual(report.wikipedia_audit["missing_title"], [])
        self.assertEqual(report.wikipedia_audit["missing_url"], [])
        self.assertEqual(report.wikipedia_audit["missing_revision_id"], [])
        self.assertEqual(report.wikipedia_audit["missing_page_history_url"], [])
        self.assertEqual(report.wikipedia_audit["missing_retrieved_at"], [])

        for rec in records:
            self.assertNotIn("()", rec.text)
            self.assertNotIn("( )", rec.text)

        parallel_ids = {rec.parallel_group_id for rec in records if rec.parallel_group_id}
        self.assertGreaterEqual(len(parallel_ids), 100)

    def test_shipped_weights_load_and_score_all_ten_languages(self):
        scorer = IndicReadScorer.load()
        self.assertEqual(set(scorer.models), ALL_TEN_LANGUAGES)
        self.assertIn("universal", scorer.fallback_models)
        self.assertIn("family:indo_aryan", scorer.fallback_models)
        self.assertIn("family:dravidian", scorer.fallback_models)

        samples = {
            "hi": "बिल्ली घर आई। उसने दूध पिया।",
            "mr": "मुलगा शाळेत गेला. त्याने पुस्तक वाचले.",
            "bn": "ছেলেটি স্কুলে গেল। সে বই পড়ল।",
            "gu": "છોકરો શાળાએ ગયો. તેણે પુસ્તક વાંચ્યું.",
            "pa": "ਮੁੰਡਾ ਸਕੂਲ ਗਿਆ। ਉਸ ਨੇ ਕਿਤਾਬ ਪੜ੍ਹੀ।",
            "or": "ପିଲାଟି ବିଦ୍ୟାଳୟକୁ ଗଲା। ସେ ବହି ପଢ଼ିଲା।",
            "ta": "பூனை பால் குடித்தது. நாய் ஓடியது.",
            "te": "పిల్లి పాలు తాగింది. కుక్క పరిగెత్తింది.",
            "kn": "ಬೆಕ್ಕು ಹಾಲು ಕುಡಿಯಿತು. ನಾಯಿ ಓಡಿತು.",
            "ml": "പൂച്ച പാൽ കുടിച്ചു. നായ ഓടി.",
        }
        for lang, txt in samples.items():
            res = scorer.score(txt, language=lang)
            self.assertTrue(res.calibrated, msg=lang)
            self.assertEqual(res.model_scope, "language", msg=lang)
            self.assertGreaterEqual(res.predicted_tier, 1)
            self.assertLessEqual(res.predicted_tier, 5)
