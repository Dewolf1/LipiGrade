"""Synthetic extracted text only: no PDF or network access."""

from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from pilot_diksha_gu_kn import classify_pdf_text, extract_copyright_and_mismatch


class TestPilotDikshaClassifier(unittest.TestCase):
    def test_scanned_legacy_font_and_unicode_text(self):
        for lang, word in (("gu", "ફૂલ"), ("kn", "ಹೂವು")):
            cases = [
                ("scanned", "   \n" + word, len(word), 0, 0.0),
                ("legacy-font", "é�\ue000" * 20, 60, 0, 1.0),
                ("unicode-text", (word + " ") * 20, len(word) * 20, len(word) * 20, 0.0),
            ]
            for expected, text, total, target, garbled in cases:
                with self.subTest(lang=lang, expected=expected):
                    label, metrics = classify_pdf_text(text, lang)
                    self.assertEqual(label, expected)
                    self.assertEqual(metrics["total_chars"], total)
                    self.assertEqual(metrics["target_unicode_chars"], target)
                    self.assertEqual(metrics["target_ratio"], target / total)
                    self.assertEqual(metrics["garbled_ratio"], garbled)

    def test_restrictive_notice_conflicts_with_open_api_license(self):
        for notice in ("All rights reserved", "Not to be republished"):
            for api_license in ("CC BY 4.0", "CC BY-SA 4.0"):
                with self.subTest(notice=notice, api_license=api_license):
                    text = "Synthetic passage for classifier testing only. " + notice + "."
                    snippet, status = extract_copyright_and_mismatch(text, api_license)
                    self.assertEqual(status, "mismatch_restrictive_notice_in_pdf")
                    self.assertIn(notice, snippet)

    def test_open_notice_and_unreadable_text(self):
        text = "Synthetic passage for testing only. Creative Commons CC BY 4.0."
        for api_license, expected in (
            ("CC BY 4.0", "match_cc_confirmed"),
            ("CC BY-NC-ND 4.0", "mismatch_open_in_pdf_restricted_in_api"),
        ):
            with self.subTest(api_license=api_license):
                snippet, status = extract_copyright_and_mismatch(text, api_license)
                self.assertEqual(status, expected)
                self.assertIn("Creative Commons", snippet)
        self.assertEqual(extract_copyright_and_mismatch("   ", "CC BY 4.0"),
                         ("", "unreadable_scanned"))
