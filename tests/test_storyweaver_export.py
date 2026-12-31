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
    parse_bloom_html_book,
    process_bulk_export,
    validate_export_record,
)


class TestBloomHtmlBook(unittest.TestCase):
    BOOK = """<!DOCTYPE html><html><head>
      <meta name="bookId" content="synthetic-1">
    </head><body data-copyright="© Example Press">
      <div id="bloomDataDiv">
        <div data-book="bookTitle" lang="en">Rain &amp; Sun</div>
        <div data-book="bookTitle" lang="hi"><p>धूप और बारिश</p></div>
        <div data-book="licenseUrl" lang="*">https://creativecommons.org/licenses/by/4.0/</div>
        <div data-book="readingLevel">Level 2</div>
        <div data-book="sourceUrl">https://example.org/book/1</div>
        <div data-book="publisher">Example Press</div>
        <div data-book="contributions" lang="en">Written by Test Author</div>
        <div class="bloom-editable" lang="hi">metadata</div>
      </div>
      <div class="bloom-page bloom-frontMatter">
        <div class="bloom-editable" lang="hi">cover</div>
      </div>
      <div class="bloom-page numberedPage">
        <div class="bloom-translationGroup">
          <div lang="en" class="bloom-editable">Rain.</div>
          <div class="normal-style bloom-editable" lang="hi">
            <p>बा<span>रिश</span> हुई।<br>फूल खिले।</p><p>धूप आई।</p>
            <span lang="en">Sun.</span>
          </div>
          <div class="bloom-editable">unknown</div>
        </div>
        <div class="bloom-editable" lang="hi" data-book="bookTitle">धूप और बारिश</div>
      </div>
      <div class="bloom-page">
        <div class="bloom-editable" lang="hi">सब हँसे।</div>
      </div>
      <div class="bloom-backMatter bloom-page">
        <div class="bloom-editable" lang="hi">credits</div>
      </div>
    </body></html>"""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "book.htm"

    def parse(self, html, lang="hi"):
        self.path.write_text(html, encoding="utf-8")
        return parse_bloom_html_book(self.path, lang)

    def test_offline_extraction_and_dedupe(self):
        book = self.parse(self.BOOK)
        self.assertEqual(book.language, "hi")
        self.assertEqual(book.title, "धूप और बारिश")
        self.assertEqual(book.en_title, "Rain & Sun")
        self.assertEqual(book.full_text, "बारिश हुई। फूल खिले। धूप आई। सब हँसे।")
        self.assertEqual(book.reading_level, 2)
        self.assertEqual(book.license_type, "CC BY 4.0")
        self.assertEqual(book.source_url, "https://example.org/book/1")
        self.assertEqual(book.doc_id, "synthetic-1")
        self.assertEqual(book.origin_copyright, "© Example Press")
        self.assertIn("Written by Test Author", book.origin_contributions)
        self.assertEqual(book.publisher, "Example Press")
        index = DedupeIndex()
        self.assertFalse(index.check_and_register(**book.dedupe_kwargs()).duplicate)
        self.assertEqual(index.check_and_register(**book.dedupe_kwargs()).stage, "stage_2_doc_id")

    def test_origin_in_credits_copyright_or_publisher(self):
        for old, new in (("Test Author", "storyweaver.org.in"),
                         ("© Example Press", "© Pratham Books"),
                         (">Example Press<", ">Pratham Books<")):
            with self.subTest(origin=old):
                book = self.parse(self.BOOK.replace(old, new))
                decision = DedupeIndex().check_and_register(**book.dedupe_kwargs())
                self.assertEqual(decision.stage, "stage_1_origin_pratham")

    def test_explicit_label_and_numeric_level(self):
        html = self.BOOK.replace('data-book="licenseUrl"', 'data-book="license"')
        html = html.replace("https://creativecommons.org/licenses/by/4.0/", "CC-BY-4.0")
        html = html.replace('<div data-book="readingLevel">Level 2</div>', "")
        for level in range(1, 5):
            with self.subTest(level=level):
                book = self.parse(html.replace("<body ", f'<body data-leveledreaderlevel="{level}" '))
                self.assertEqual(book.reading_level, level)

    def test_scoped_fields_and_source_links(self):
        html = self.BOOK.replace("<html>", '<html lang="hi">')
        html = html.replace('data-book="bookTitle" lang="en">Rain &amp; Sun',
                            'data-book="bookTitle"><span lang="en">Rain &amp; Sun</span>')
        html = html.replace("Test Author", '<a href="https://storyweaver.org.in/">Test Author</a>')
        html = html.replace("धूप आई।", 'धूप आई।<script>ignored()</script>')
        book = self.parse(html)
        self.assertEqual(book.en_title, "Rain & Sun")
        self.assertEqual(book.full_text, "बारिश हुई। फूल खिले। धूप आई। सब हँसे।")
        self.assertIn("https://storyweaver.org.in/", book.origin_contributions)
        self.assertEqual(DedupeIndex().check_and_register(**book.dedupe_kwargs()).stage,
                         "stage_1_origin_pratham")

    def test_no_inferred_provenance_or_grant(self):
        html = self.BOOK.replace("synthetic-1", "").replace("https://example.org/book/1", "")
        book = self.parse(html)
        self.assertEqual(book.source_url, "")
        self.assertEqual(book.doc_id, str(self.path))
        no_license = html.replace("https://creativecommons.org/licenses/by/4.0/", "")
        for extra in ('<img data-license="CC BY 4.0">', '<p>CC BY 4.0</p>',
                      '<a rel="license" href="https://creativecommons.org/licenses/by/4.0/">image</a>',
                      '<meta name="l-i-c-e-n-s-e" content="CC BY 4.0">',
                      '<template><meta name="license" content="CC BY 4.0"></template>'):
            with self.subTest(extra=extra), self.assertRaisesRegex(ValueError, "CC BY 4.0"):
                self.parse(no_license.replace("</body>", extra + "</body>"))
        with self.assertRaisesRegex(ValueError, "source"):
            self.parse(self.BOOK.replace("https://example.org/book/1", "not a URL"))

    def test_license_must_be_explicit_and_unambiguous(self):
        url = "https://creativecommons.org/licenses/by/4.0/"
        for invalid in ("", "CC BY", "CC BY 4", "CC BY 3.0", "CC BY-SA 4.0", "CC BY-ND 4.0",
                        "CC BY-NC 4.0", "not CC BY 4.0", url + "extra", "https://example.org/" + url,
                        url.replace("/by/", "/by-nc/"), url + '</div><div data-book="license">CC BY-SA 4.0'):
            with self.subTest(invalid=invalid), self.assertRaisesRegex(ValueError, "CC BY 4.0"):
                self.parse(self.BOOK.replace(url, invalid))

    def test_conflicting_book_notices(self):
        for notice in ('<link rel="license" href="https://creativecommons.org/licenses/by-sa/4.0/">',
                       '<div data-book="licenseNotes">No commercial use</div>',
                       '<div data-book="copyright">All rights reserved</div>',
                       '<div data-book="copyright">Example Press (CC BY-NC 4.0)</div>'):
            with self.subTest(notice=notice), self.assertRaisesRegex(ValueError, "CC BY 4.0"):
                self.parse(self.BOOK.replace("</body>", notice + "</body>"))

    def test_copyright_license_evidence(self):
        html = self.BOOK.replace("<body ", '<body data-license="CC BY 4.0" ')
        url = "https://creativecommons.org/licenses/by/4.0/"
        for good, bad in (("CC BY 4.0", "CC BY 3.0"), (url, url.replace("/by/", "/by-nc/")),
                          ("CC BY 4.0", "CC BY"), ("CC BY 4.0", "unknown")):
            with self.subTest(license=bad):
                template = html.replace("© Example Press", "© X. Book license {}")
                self.assertEqual(self.parse(template.format(good)).license_type, "CC BY 4.0")
                with self.assertRaisesRegex(ValueError, "CC BY 4.0"):
                    self.parse(template.format(bad))
        for key in ("copyright", "originalCopyright"):
            with self.subTest(field=key):
                link = f'<div data-book="{key}"><a href="{url}">© X</a></div>'
                self.assertEqual(self.parse(html.replace("</body>", link + "</body>")).license_type, "CC BY 4.0")
                with self.assertRaisesRegex(ValueError, "CC BY 4.0"):
                    self.parse(html.replace("</body>", link.replace("/by/", "/by-sa/") + "</body>"))

    def test_image_copyright_does_not_supply_book_attribution(self):
        html = self.BOOK.replace("Written by Test Author", "")
        for image in ('<div class="bloom-imageContainer" data-copyright="© image only"><img></div>',
                      '<figure data-copyright="© image only"><img></figure>',
                      '<figure><span data-copyright="© image only"></span></figure>',
                      '<figure><span data-book="copyright">© image only</span></figure>',
                      '<img data-copyright="© image only">'):
            with self.subTest(image=image):
                both = html.replace("</body>", image + "</body>")
                book = self.parse(both)
                self.assertIn("© Example Press", book.origin_copyright)
                self.assertIn("© image only", book.origin_copyright)
                with self.assertRaisesRegex(ValueError, "attribution"):
                    self.parse(both.replace("© Example Press", ""))

        url = "https://storyweaver.org.in/"
        image = f'<figure><span data-book="copyright"><a href="{url}">X</a></span></figure>'
        both = html.replace("</body>", image + "</body>")
        with self.assertRaisesRegex(ValueError, "attribution"):
            self.parse(both.replace("© Example Press", ""))
        book = self.parse(both)
        with self.subTest(evidence="image copyright link"):
            self.assertIn(url, book.origin_contributions)
        index = DedupeIndex()
        for attempt in range(2):
            with self.subTest(attempt=attempt):
                result = index.check_and_register(**book.dedupe_kwargs())
                self.assertEqual((result.duplicate, result.stage), (True, "stage_1_origin_pratham"))
        self.assertEqual(len(index.seen_doc_ids), 0)

    def test_publisher_origin_never_registers(self):
        for field in ("publisher", "originalPublisher"):
            for source in ("Pratham Books", '<a href="https://storyweaver.org.in/">X</a>'):
                with self.subTest(field=field, source=source):
                    html = self.BOOK.replace('data-book="publisher">Example Press', f'data-book="{field}">{source}')
                    book = self.parse(html)
                    index = DedupeIndex()
                    results = [index.check_and_register(**book.dedupe_kwargs()) for _ in range(2)]
                    self.assertEqual([(r.duplicate, r.stage) for r in results],
                                     [(True, "stage_1_origin_pratham")] * 2)
                    self.assertEqual(len(index.seen_doc_ids), 0)

    def test_missing_or_ambiguous_metadata_and_empty_body(self):
        for level in ("", "0", "5", "Level 2 or 3", "2.5", '2</div><div data-book="readingLevel">3'):
            with self.subTest(level=level), self.assertRaisesRegex(ValueError, "reading_level"):
                self.parse(self.BOOK.replace("Level 2", level))
        with self.assertRaisesRegex(ValueError, "title"):
            self.parse(self.BOOK.replace("bookTitle", "other"))
        with self.assertRaisesRegex(ValueError, "text"):
            self.parse(self.BOOK.replace("bloom-editable", "not-bloom-editable"))
        with self.assertRaisesRegex(ValueError, "attribution"):
            self.parse(self.BOOK.replace("© Example Press", "").replace("Written by Test Author", ""))
        with self.assertRaisesRegex(ValueError, "language"):
            self.parse(self.BOOK, "unsupported")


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

