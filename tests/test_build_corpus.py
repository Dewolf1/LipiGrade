import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import build_corpus  # noqa: E402
from indicread.dataset import audit_corpus, audit_corpus_files, build_record, load_corpus  # noqa: E402

SAMPLE_HI_INTRO = (
    "आवर्त सारणी रासायनिक तत्वों को उनकी परमाणु संख्या के अनुसार क्रमबद्ध रूप से प्रस्तुत करने की एक व्यवस्थित तालिका है। "
    "इस सारणी में प्रत्येक तत्व अपने रासायनिक गुणों और इलेक्ट्रॉनिक विन्यास के आधार पर निश्चित समूह तथा आवर्त में रखा जाता है। "
    "वैज्ञानिक अध्ययन और रसायन विज्ञान की शिक्षा में आवर्त सारणी का उपयोग तत्वों के व्यवहार को समझने के लिए किया जाता है। "
    "आधुनिक आवर्त नियम के अनुसार तत्वों के गुण उनकी परमाणु संख्या के आवर्ती फलन होते हैं।"
)
SAMPLE_HI_FULL = SAMPLE_HI_INTRO + (
    " इतिहास में अनेक वैज्ञानिकों ने तत्वों को वर्गीकृत करने के लिए अलग-अलग प्रयास किए और क्रमबद्ध व्यवस्था प्रस्तुत की।"
)


class TestBuildCorpus(unittest.TestCase):
    def test_user_agent_points_to_repository(self):
        ua = build_corpus.HEADERS["User-Agent"]
        self.assertIn("https://github.com/Dewolf1/LipiGrade", ua)
        self.assertNotIn("example.org", ua)

    def test_build_history_url_uses_fullurl_slug_and_fallback(self):
        full = "https://hi.wikipedia.org/wiki/%E0%A4%86%E0%A4%B5%E0%A4%B0%E0%A5%8D%E0%A4%A4_%E0%A4%B8%E0%A4%BE%E0%A4%B0%E0%A4%A3%E0%A5%80#History?utm=1"
        self.assertEqual(
            build_corpus.build_history_url("hi", "आवर्त सारणी", full),
            "https://hi.wikipedia.org/w/index.php?title=%E0%A4%86%E0%A4%B5%E0%A4%B0%E0%A5%8D%E0%A4%A4_%E0%A4%B8%E0%A4%BE%E0%A4%B0%E0%A4%A3%E0%A5%80&action=history",
        )
        self.assertEqual(
            build_corpus.build_history_url("hi", "आवर्त सारणी", None),
            "https://hi.wikipedia.org/w/index.php?title=%E0%A4%86%E0%A4%B5%E0%A4%B0%E0%A5%8D%E0%A4%A4_%E0%A4%B8%E0%A4%BE%E0%A4%B0%E0%A4%A3%E0%A5%80&action=history",
        )

    def test_build_wikipedia_tier5_pins_revision_metadata_and_refreshes_on_fallback(self):
        def fake_get(url, params=None, timeout=25, max_retries=5):
            self.assertEqual(url, "https://hi.wikipedia.org/w/api.php")
            if params.get("exintro") == 1:
                return {
                    "query": {
                        "pages": {
                            "27410": {
                                "pageid": 27410,
                                "title": "आवर्त सारणी",
                                "fullurl": "https://hi.wikipedia.org/wiki/%E0%A4%86%E0%A4%B5%E0%A4%B0%E0%A5%8D%E0%A4%A4_%E0%A4%B8%E0%A4%BE%E0%A4%B0%E0%A4%A3%E0%A5%80",
                                "lastrevid": 6663490,
                                "extract": SAMPLE_HI_INTRO,
                            }
                        }
                    }
                }
            # Full-extract fallback should refresh revision metadata alongside the extract
            self.assertIn("info", params.get("prop", ""))
            return {
                "query": {
                    "pages": {
                        "27410": {
                            "pageid": 27410,
                            "title": "आवर्त सारणी",
                            "fullurl": "https://hi.wikipedia.org/wiki/%E0%A4%86%E0%A4%B5%E0%A4%B0%E0%A5%8D%E0%A4%A4_%E0%A4%B8%E0%A4%BE%E0%A4%B0%E0%A4%A3%E0%A5%80",
                            "lastrevid": 6663499,
                            "extract": SAMPLE_HI_FULL,
                        }
                    }
                }
            }

        with tempfile.TemporaryDirectory() as tmp:
            cache_dir = Path(tmp)
            with (
                patch.object(build_corpus, "_get_json_with_retry", side_effect=fake_get),
                patch.object(build_corpus.time, "sleep"),
            ):
                records, stats = build_corpus.build_wikipedia_tier5_records(
                    {"hi": ["आवर्त सारणी"]},
                    {"hi": {"आवर्त सारणी": "Periodic_table"}},
                    cache_dir,
                    target_per_lang=5,
                )

            self.assertEqual(stats["hi"], 1)
            self.assertEqual(len(records), 1)
            rec = records[0]
            self.assertEqual(rec.revision_id, "6663499")
            self.assertEqual(
                rec.page_history_url,
                "https://hi.wikipedia.org/w/index.php?title=%E0%A4%86%E0%A4%B5%E0%A4%B0%E0%A5%8D%E0%A4%A4_%E0%A4%B8%E0%A4%BE%E0%A4%B0%E0%A4%A3%E0%A5%80&action=history",
            )
            self.assertIsNotNone(rec.retrieved_at)
            self.assertRegex(rec.retrieved_at, r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$")
            self.assertIn("rev. 6663499", rec.attribution)
            self.assertIn(f"history: {rec.page_history_url}", rec.attribution)
            self.assertIn(f"retrieved {rec.retrieved_at}", rec.attribution)

            report = audit_corpus(records, min_words=12, min_purity=0.80, release=True)
            self.assertTrue(report.passed, msg=report.errors)

            # Cached reload preserves pinned metadata without network access
            with patch.object(build_corpus, "_get_json_with_retry", side_effect=AssertionError("unexpected fetch")):
                cached_records, _ = build_corpus.build_wikipedia_tier5_records(
                    {"hi": ["आवर्त सारणी"]},
                    {"hi": {"आवर्त सारणी": "Periodic_table"}},
                    cache_dir,
                    target_per_lang=5,
                )
            self.assertEqual(cached_records[0].revision_id, "6663499")
            self.assertEqual(cached_records[0].page_history_url, rec.page_history_url)
            self.assertEqual(cached_records[0].retrieved_at, rec.retrieved_at)

    def test_full_extract_fallback_without_lastrevid_clears_stale_revision(self):
        def fake_get(url, params=None, timeout=25, max_retries=5):
            if params.get("exintro") == 1:
                return {
                    "query": {
                        "pages": {
                            "27410": {
                                "pageid": 27410,
                                "title": "आवर्त सारणी",
                                "fullurl": "https://hi.wikipedia.org/wiki/%E0%A4%86%E0%A4%B5%E0%A4%B0%E0%A5%8D%E0%A4%A4_%E0%A4%B8%E0%A4%BE%E0%A4%B0%E0%A4%A3%E0%A5%80",
                                "lastrevid": 6663490,
                                "extract": SAMPLE_HI_INTRO,
                            }
                        }
                    }
                }
            return {
                "query": {
                    "pages": {
                        "27410": {
                            "pageid": 27410,
                            "title": "आवर्त सारणी",
                            "fullurl": "https://hi.wikipedia.org/wiki/%E0%A4%86%E0%A4%B5%E0%A4%B0%E0%A5%8D%E0%A4%A4_%E0%A4%B8%E0%A4%BE%E0%A4%B0%E0%A4%A3%E0%A5%80",
                            "extract": SAMPLE_HI_FULL,
                        }
                    }
                }
            }

        with tempfile.TemporaryDirectory() as tmp:
            cache_dir = Path(tmp)
            with (
                patch.object(build_corpus, "_get_json_with_retry", side_effect=fake_get),
                patch.object(build_corpus.time, "sleep"),
            ):
                records, _ = build_corpus.build_wikipedia_tier5_records(
                    {"hi": ["आवर्त सारणी"]},
                    {"hi": {"आवर्त सारणी": "Periodic_table"}},
                    cache_dir,
                    target_per_lang=5,
                )

            self.assertEqual(len(records), 1)
            self.assertIsNone(records[0].revision_id)
            report = audit_corpus(records, min_words=12, min_purity=0.80, release=True)
            self.assertFalse(report.passed)
            self.assertIn("hi-wp-27410-p01", report.wikipedia_audit["missing_revision_id"])

    def test_main_writes_split_license_isolated_files(self):
        sw_rec = build_record(
            record_id="hi-sw-001-p01",
            language="hi",
            text="बिल्ली घर आई। उसने गर्म दूध पिया। फिर वह आराम से सो गई और सुबह बाहर खेलने चली गई।",
            difficulty_tier=1,
            raw_source_level="storyweaver_level_1",
            label_basis="pratham_reading_level",
            domain="children_fiction",
            source_name="Pratham Books StoryWeaver (pb-source)",
            source_doc_id="sw_hi_001",
            source_title="बिल्ली",
            source_url="https://storyweaver.org.in/en/stories/1-billi",
            author="Pratham Author",
            license_name="CC BY 4.0",
            attribution="'बिल्ली' by Pratham Author, CC BY 4.0.",
        )
        wp_rec = build_record(
            record_id="hi-wp-27410-p01",
            language="hi",
            text=SAMPLE_HI_INTRO,
            difficulty_tier=5,
            raw_source_level="wikipedia_encyclopedic",
            label_basis="wikimedia_encyclopedic_prose",
            domain="encyclopedic_informational",
            source_name="Wikipedia",
            source_doc_id="wp_hi_27410",
            source_title="आवर्त सारणी",
            source_url="https://hi.wikipedia.org/wiki/%E0%A4%86%E0%A4%B5%E0%A4%B0%E0%A5%8D%E0%A4%A4_%E0%A4%B8%E0%A4%BE%E0%A4%B0%E0%A4%A3%E0%A5%80",
            author="Wikipedia contributors",
            license_name="CC BY-SA 4.0",
            attribution="Wikipedia article 'आवर्त सारणी', rev. 6663491, CC BY-SA 4.0.",
        )
        wp_rec = build_corpus.replace(
            wp_rec,
            revision_id="6663491",
            page_history_url="https://hi.wikipedia.org/w/index.php?title=%E0%A4%86%E0%A4%B5%E0%A4%B0%E0%A5%8D%E0%A4%A4_%E0%A4%B8%E0%A4%BE%E0%A4%B0%E0%A4%A3%E0%A5%80&action=history",
            retrieved_at="2026-12-31T14:00:00Z",
        )

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "out"
            cache_dir = Path(tmp) / "cache"
            with (
                patch.object(build_corpus, "download_pb_source", return_value=cache_dir),
                patch.object(build_corpus, "build_storyweaver_records", return_value=([sw_rec], {"hi": {}})),
                patch.object(build_corpus, "fetch_wiki_langlinks", return_value=({}, {})),
                patch.object(build_corpus, "build_wikipedia_tier5_records", return_value=([wp_rec], {"hi": 1})),
            ):
                rc = build_corpus.main(["--out-dir", str(out_dir), "--cache-dir", str(cache_dir)])

            self.assertEqual(rc, 0)
            sw_path = out_dir / "storyweaver.jsonl"
            wp_path = out_dir / "wikipedia.jsonl"
            self.assertTrue(sw_path.exists())
            self.assertTrue(wp_path.exists())
            self.assertFalse((out_dir / "benchmark.jsonl").exists())
            self.assertTrue((out_dir / "summary.json").exists())

            self.assertEqual({r.license for r in load_corpus(sw_path)}, {"CC BY 4.0"})
            self.assertEqual({r.license for r in load_corpus(wp_path)}, {"CC BY-SA 4.0"})
            self.assertEqual(len(load_corpus(sw_path)), 1)
            self.assertEqual(len(load_corpus(wp_path)), 1)

            report = audit_corpus_files([sw_path, wp_path], min_words=12, min_purity=0.80, release=True)
            self.assertTrue(report.passed, msg=report.errors)
            self.assertEqual(report.warnings, [])
            summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["total_passages"], 2)

    def test_main_rejects_mixed_license_for_storyweaver_output(self):
        bad_sw = build_record(
            record_id="hi-sw-002-p01",
            language="hi",
            text="बिल्ली घर आई। उसने गर्म दूध पिया। फिर वह आराम से सो गई और सुबह बाहर खेलने चली गई।",
            difficulty_tier=1,
            raw_source_level="storyweaver_level_1",
            label_basis="pratham_reading_level",
            domain="children_fiction",
            source_name="Pratham Books StoryWeaver (pb-source)",
            source_doc_id="sw_hi_002",
            source_title="बिल्ली",
            source_url="https://storyweaver.org.in/en/stories/2-billi",
            author="Pratham Author",
            license_name="CC BY-SA 4.0",
            attribution="'बिल्ली' by Pratham Author, CC BY-SA 4.0.",
        )

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "out"
            cache_dir = Path(tmp) / "cache"
            with (
                patch.object(build_corpus, "download_pb_source", return_value=cache_dir),
                patch.object(build_corpus, "build_storyweaver_records", return_value=([bad_sw], {"hi": {}})),
                patch.object(build_corpus, "fetch_wiki_langlinks", return_value=({}, {})),
                patch.object(build_corpus, "build_wikipedia_tier5_records", return_value=([], {})),
            ):
                rc = build_corpus.main(["--out-dir", str(out_dir), "--cache-dir", str(cache_dir)])

            self.assertEqual(rc, 1)
            self.assertFalse((out_dir / "storyweaver.jsonl").exists())
            self.assertFalse((out_dir / "wikipedia.jsonl").exists())


if __name__ == "__main__":
    unittest.main()
