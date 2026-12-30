import tempfile
from pathlib import Path
import unittest

from indicread.dataset import assign_grouped_splits, audit_corpus, audit_corpus_files, build_record, load_corpus, save_corpus


class TestDataset(unittest.TestCase):
    def test_grouped_splits_prevent_document_and_text_leakage(self):
        recs = []
        # Create 6 documents across 2 tiers with 2 passages per document
        for doc_idx in range(6):
            tier = 1 if doc_idx < 3 else 4
            for part in range(2):
                text = (
                    f"रानी घर गई और उसने फल खाए। यह भाग {doc_idx} और {part} है। "
                    "बच्चे मैदान में खेल रहे थे। शाम को सब घर लौट आए।"
                    if tier == 1
                    else f"प्रौद्योगिकी और विज्ञान के क्षेत्र में निरंतर अनुसंधान हो रहा है। अध्याय {doc_idx} भाग {part} में विस्तार से चर्चा है।"
                )
                recs.append(
                    build_record(
                        record_id=f"hi-{doc_idx}-{part}",
                        language="hi",
                        text=text,
                        difficulty_tier=tier,
                        raw_source_level=f"level_{tier}",
                        label_basis="pratham_reading_level",
                        domain="children_fiction",
                        source_name="TestSource",
                        source_doc_id=f"doc-{doc_idx}",
                        source_title=f"Title {doc_idx}",
                        source_url=f"https://example.org/{doc_idx}",
                        author="Author",
                        license_name="CC BY 4.0",
                        attribution="Author (CC BY 4.0)",
                    )
                )

        split_recs = assign_grouped_splits(recs, seed=123)
        report = audit_corpus(split_recs, min_words=10, min_purity=0.70)
        self.assertTrue(report.passed, msg=f"Audit errors: {report.errors}")
        self.assertEqual(report.total_records, 12)

        with tempfile.TemporaryDirectory() as tmpdir:
            p = Path(tmpdir) / "corpus.jsonl"
            save_corpus(split_recs, p)
            loaded = load_corpus(p)
            self.assertEqual(len(loaded), 12)

    def test_audit_catches_non_open_license_and_doc_leakage(self):
        r1 = build_record(
            record_id="hi-1",
            language="hi",
            text="यह एक सरल वाक्य है जिसमें बारह से अधिक हिंदी के शब्द उपस्थित हैं।",
            difficulty_tier=1,
            raw_source_level="ncert_class_1",
            label_basis="textbook",
            domain="textbook",
            source_name="NCERT",
            source_doc_id="shared-doc",
            source_title="Book",
            source_url="https://ncert.nic.in",
            author="NCERT",
            license_name="CC BY-NC-ND 4.0",  # Forbidden for open redistribution!
            attribution="NCERT",
            split="train",
        )
        r2 = build_record(
            record_id="hi-2",
            language="hi",
            text="यह दूसरा सरल वाक्य है जो उसी दस्तावेज़ से लिया गया है और टेस्ट में है।",
            difficulty_tier=1,
            raw_source_level="ncert_class_1",
            label_basis="textbook",
            domain="textbook",
            source_name="NCERT",
            source_doc_id="shared-doc",
            source_title="Book",
            source_url="https://ncert.nic.in",
            author="NCERT",
            license_name="CC BY-NC-ND 4.0",
            attribution="NCERT",
            split="test",
        )
        report = audit_corpus([r1, r2], min_words=8)
        self.assertFalse(report.passed)
        joined = "\n".join(report.errors)
        self.assertIn("non-open", joined)
        self.assertIn("Document leakage", joined)

    def test_split_file_audit_catches_mixed_license_and_tracks_wikipedia_fields(self):
        sw_rec = build_record(
            record_id="hi-sw-1",
            language="hi",
            text="यह एक सरल वाक्य है जिसमें बारह से अधिक हिंदी के शब्द उपस्थित हैं।",
            difficulty_tier=1,
            raw_source_level="level_1",
            label_basis="pratham_reading_level",
            domain="children_fiction",
            source_name="StoryWeaver",
            source_doc_id="sw1",
            source_title="Story",
            source_url="https://storyweaver.org.in/stories/1",
            author="Author",
            license_name="CC BY 4.0",
            attribution="Author (CC BY 4.0)",
            split="train",
        )
        wp_rec = build_record(
            record_id="hi-wp-1",
            language="hi",
            text="संवैधानिक लोकतंत्र में पारदर्शिता एवं उत्तरदायित्व अत्यंत आवश्यक सिद्धांत माने जाते हैं।",
            difficulty_tier=5,
            raw_source_level="wikipedia_encyclopedic",
            label_basis="wikimedia_encyclopedic_prose",
            domain="encyclopedic_informational",
            source_name="Wikipedia",
            source_doc_id="wp1",
            source_title="Article",
            source_url="https://hi.wikipedia.org/wiki/Test",
            author="Wikipedia contributors",
            license_name="CC BY-SA 4.0",
            attribution="Wikipedia contributors",
            split="test",
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            sw_p = Path(tmpdir) / "storyweaver.jsonl"
            wp_p = Path(tmpdir) / "wikipedia.jsonl"
            save_corpus([sw_rec, wp_rec], sw_p)
            save_corpus([wp_rec], wp_p)
            bad_report = audit_corpus_files([sw_p], min_words=8)
            self.assertFalse(bad_report.passed)
            self.assertTrue(any("expected 'CC BY 4.0'" in e for e in bad_report.errors))

            save_corpus([sw_rec], sw_p)
            ok_report = audit_corpus_files([sw_p, wp_p], min_words=8)
            self.assertTrue(ok_report.passed, msg=ok_report.errors)
            self.assertEqual(ok_report.wikipedia_audit["missing_title"], [])
            self.assertEqual(ok_report.wikipedia_audit["missing_url"], [])
            self.assertEqual(ok_report.wikipedia_audit["missing_revision_id"], ["hi-wp-1"])
            self.assertEqual(ok_report.wikipedia_audit["missing_page_history_url"], ["hi-wp-1"])
            self.assertEqual(ok_report.wikipedia_audit["missing_retrieved_at"], ["hi-wp-1"])

            strict_fail = audit_corpus_files([sw_p, wp_p], min_words=8, release=True)
            self.assertFalse(strict_fail.passed)
            self.assertTrue(any("missing revision_id" in e for e in strict_fail.errors))


if __name__ == "__main__":
    unittest.main()

