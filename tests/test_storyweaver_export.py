import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from indicread.dataset import build_record, save_corpus
from ingest_storyweaver_export import (
    DedupeIndex,
    check_cc_by_40,
    process_bulk_export,
    validate_export_record,
)


class TestStoryWeaverBulkExport(unittest.TestCase):
    def test_license_and_schema_validation(self):
        self.assertTrue(check_cc_by_40("CC BY 4.0"))
        self.assertTrue(check_cc_by_40("cc-by-4.0"))
        self.assertFalse(check_cc_by_40("Public Domain"))
        self.assertFalse(check_cc_by_40("CC BY-NC 4.0"))
        self.assertFalse(check_cc_by_40("CC BY-ND 4.0"))
        self.assertFalse(check_cc_by_40("CC BY-SA 4.0"))

        bad_rec = {"story_id": 10, "language": "Bengali", "reading_level": 5, "license_type": "CC BY-NC 4.0"}
        errs = validate_export_record(bad_rec)
        self.assertTrue(any("reading_level" in e for e in errs))
        self.assertTrue(any("CC BY 4.0" in e for e in errs))
        self.assertTrue(any("authors" in e for e in errs))

    def test_mock_bulk_export_dedupe_parallel_grouping_and_audit(self):
        # Synthetic Hindi existing corpus record to trigger SHA-256 & title dedupe against existing benchmark
        existing_hi_txt = (
            "मीना रोज़ सुबह जल्दी उठती थी और बगीचे में जाकर फूलों को पानी देती थी। "
            "चिड़िया उसके पास आकर मीठा गाना गाती थी और वह बहुत खुश होती थी।"
        )
        existing = [
            build_record(
                record_id="hi-sw-0001-p01",
                language="hi",
                text=existing_hi_txt,
                difficulty_tier=1,
                raw_source_level="level_1",
                label_basis="pratham_reading_level",
                domain="children_fiction",
                source_name="Pratham Books StoryWeaver (pb-source)",
                source_doc_id="0001_existing",
                source_title="मीना का बगीचा",
                source_url="https://storyweaver.org.in/stories/1",
                author="Mock Author",
                license_name="CC BY 4.0",
                attribution="Mock Author",
                parallel_group_id="pb:900",
            )
        ]

        bn_story_a = (
            "সকালবেলা রিনি স্কুলে যাওয়ার জন্য তৈরি হচ্ছে। মায়ের সঙ্গে সে গরম ভাত আর ডাল খেল। "
            "রাস্তার পাশে সবুজ গাছপালা বাতাসে দুলছিল এবং নীল আকাশে সাদা মেঘ ভেসে যাচ্ছিল।"
        )
        or_story_parallel = (
            "ସକାଳେ ରିନି ସ୍କୁଲ ଯିବା ପାଇଁ ପ୍ରସ୍ତୁତ ହେଉଛି। ମାଆଙ୍କ ସହିତ ସେ ଗରମ ଭାତ ଓ ଡାଲି ଖାଇଲା। "
            "ରାସ୍ତା କଡ଼ରେ ସବୁଜ ଗଛପତ୍ର ପବନରେ ଝୁଲୁଥିଲା ଏବଂ ନୀଳ ଆକାଶରେ ଧଳା ମେଘ ଭାସୁଥିଲା।"
        )
        # Near-duplicate of bn_story_a with slight punctuation/one-word tweak (Stage 4 shingle trap)
        bn_story_near_dup = (
            "সকালবেলা রিনি স্কুলে যাওয়ার জন্য তৈরি হচ্ছে! মায়ের সঙ্গে সে গরম ভাত আর ডাল খেল। "
            "রাস্তার পাশে সবুজ গাছপালা বাতাসে দুলছিল এবং নীল আকাশে সুন্দর সাদা মেঘ ভেসে যাচ্ছিল।"
        )

        mock_export = [
            # 1. Valid novel Bengali CC BY 4.0 record (linked to root 7777)
            {
                "story_id": 7778,
                "slug": "7778-rinis-morning",
                "language": "Bengali",
                "reading_level": 2,
                "title": "রিনির সকাল",
                "english_title": "Rini's Morning",
                "original_story_id": 7777,
                "authors": ["Ananya Sen"],
                "translators": ["Rohan Das"],
                "license_type": "CC BY 4.0",
                "source_url": "https://storyweaver.org.in/en/stories/7778-rinis-morning",
                "pages": [{"page": 1, "text": bn_story_a}],
            },
            # 2. Valid parallel Odia translation sharing original_story_id=7777 -> MUST get same parallel_group_id
            {
                "story_id": 7779,
                "slug": "7779-rinira-sakala",
                "language": "Odia",
                "reading_level": 2,
                "title": "ରିନିର ସକାଳ",
                "english_title": "Rini's Morning",
                "original_story_id": 7777,
                "authors": ["Ananya Sen"],
                "translators": ["Smita Nayak"],
                "license_type": "CC BY 4.0",
                "source_url": "https://storyweaver.org.in/en/stories/7779-rinira-sakala",
                "pages": [{"page": 1, "text": or_story_parallel}],
            },
            # 3. Non-CC-BY (Public Domain) -> rejected schema/license
            {
                "story_id": 8001,
                "slug": "8001-pd",
                "language": "Bengali",
                "reading_level": 1,
                "title": "পাবলিক গল্প",
                "authors": ["Old Author"],
                "license_type": "Public Domain",
                "source_url": "https://storyweaver.org.in/en/stories/8001-pd",
                "pages": [bn_story_a],
            },
            # 4. Stage 2 Title match against existing Hindi record
            {
                "story_id": 8002,
                "slug": "8002-title-dup",
                "language": "hi",
                "reading_level": 1,
                "title": "मीना का बगीचा!",
                "authors": ["Dup Author"],
                "license_type": "CC BY 4.0",
                "source_url": "https://storyweaver.org.in/en/stories/8002-title-dup",
                "pages": ["अन्य नया पाठ जो कम से कम बारह शब्दों से अधिक लंबा लिखा गया है ताकि जांच हो सके।"],
            },
            # 5. Stage 3 Exact SHA-256 hash match (different title, identical normalized body)
            {
                "story_id": 8003,
                "slug": "8003-hash-dup",
                "language": "hi",
                "reading_level": 1,
                "title": "बिलकुल अलग शीर्षक",
                "authors": ["Dup Author"],
                "license_type": "CC BY 4.0",
                "source_url": "https://storyweaver.org.in/en/stories/8003-hash-dup",
                "pages": [existing_hi_txt],
            },
            # 6. Stage 4 Near-duplicate shingle match on bn_story_a
            {
                "story_id": 8004,
                "slug": "8004-near-dup",
                "language": "bn",
                "reading_level": 2,
                "title": "নতুন নাম",
                "authors": ["Near Dup Author"],
                "license_type": "CC BY 4.0",
                "source_url": "https://storyweaver.org.in/en/stories/8004-near-dup",
                "pages": [bn_story_near_dup],
            },
        ]

        # Also test Stage 1 Bloom Pratham-origin detector
        self.assertTrue(
            DedupeIndex.detect_bloom_pratham_origin(
                "Copyright © 2026, Pratham Books under a CC BY 4.0 license on StoryWeaver"
            )
        )

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            existing_path = tmp_path / "existing.jsonl"
            export_path = tmp_path / "mock_export.jsonl"
            save_corpus(existing, existing_path)
            export_path.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in mock_export), encoding="utf-8")

            recs, summary = process_bulk_export(export_path, existing_corpus=existing_path)
            self.assertEqual(summary["accepted_records"], 2)
            self.assertEqual(summary["rejected_schema_or_license"], 1)
            self.assertEqual(summary["rejected_dedupe"], 3)
            self.assertTrue(summary["audit_passed"])

            pgids = {r.language: r.parallel_group_id for r in recs}
            self.assertEqual(pgids["bn"], "pb:7777")
            self.assertEqual(pgids["or"], "pb:7777")
            for r in recs:
                self.assertEqual(r.license, "CC BY 4.0")
                self.assertIn("CC BY 4.0", r.attribution)
                self.assertIn(r.author, r.attribution)


if __name__ == "__main__":
    unittest.main()

