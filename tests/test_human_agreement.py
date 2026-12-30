import csv
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from indicread.dataset import build_record, save_corpus
from indicread.eval import extract_fixed_windows
from run_validity_eval import MIN_EVAL_N, MIN_EVAL_TIERS, evaluate_subset
from score_human_agreement import (
    evaluate_agreement,
    krippendorff_alpha_ordinal,
    linear_weighted_kappa,
)


class TestHumanAgreementAndValidityGuards(unittest.TestCase):
    def test_krippendorff_ordinal_alpha_and_lwk(self):
        # Perfect agreement -> alpha = 1.0, LWK = 1.0
        perfect = [[1, 1], [2, 2], [3, 3], [4, 4], [5, 5]]
        self.assertAlmostEqual(krippendorff_alpha_ordinal(perfect), 1.0, places=6)
        ya = np.array([1, 2, 3, 4, 5])
        yb = np.array([1, 2, 3, 4, 5])
        self.assertAlmostEqual(linear_weighted_kappa(ya, yb), 1.0, places=6)

        # Partial ordinal agreement with missing rater and 3 raters
        mixed = [
            [1, 1, 2],
            [2, 2],
            [3, 4, 3],
            [4, 4],
            [5, 5, 4],
        ]
        alpha = krippendorff_alpha_ordinal(mixed)
        self.assertGreater(alpha, 0.70)
        self.assertLess(alpha, 1.0)
        self.assertLess(linear_weighted_kappa(np.array([1, 2, 3, 4, 5]), np.array([1, 3, 3, 5, 5])), 1.0)

    def test_agreement_script_reports_unvalidated_on_blank_and_works_on_completed(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            recs = []
            for i in range(24):
                tier = (i % 4) + 1
                txt = " ".join(["राम ने आम खाया।"] * 12) if tier <= 2 else " ".join(["संवैधानिक लोकतंत्र अत्यंत आवश्यक है।"] * 12)
                recs.append(
                    build_record(
                        record_id=f"hi-{i}",
                        language="hi",
                        text=txt,
                        difficulty_tier=tier,
                        raw_source_level=f"level_{tier}",
                        label_basis="pratham_reading_level",
                        domain="children_fiction",
                        source_name="test",
                        source_doc_id=f"doc-{i}",
                        source_title=f"doc-{i}",
                        source_url="https://example.org",
                        author="author",
                        license_name="CC BY 4.0",
                        attribution="author",
                    )
                )
            corpus_path = tmp_path / "corpus.jsonl"
            save_corpus(recs, corpus_path)

            blank_csv = tmp_path / "blank.csv"
            with blank_csv.open("w", encoding="utf-8", newline="") as fh:
                w = csv.writer(fh)
                w.writerow(["id", "language", "excerpt_word_count", "is_overlap_30", "text", "rater_id", "human_tier_1_to_5", "confidence_1_to_3", "notes"])
                for r in recs:
                    w.writerow([r.id, "hi", r.word_count, "true", r.text, "", "", "", ""])
            unval = evaluate_agreement([blank_csv], corpus_path)
            self.assertEqual(unval["status"], "unvalidated")
            self.assertEqual(unval["rated_items"], 0)

            r1_csv = tmp_path / "r1.csv"
            r2_csv = tmp_path / "r2.csv"
            for rater, path in [("r1", r1_csv), ("r2", r2_csv)]:
                with path.open("w", encoding="utf-8", newline="") as fh:
                    w = csv.writer(fh)
                    w.writerow(["id", "language", "excerpt_word_count", "is_overlap_30", "text", "rater_id", "human_tier_1_to_5", "confidence_1_to_3", "notes"])
                    for r in recs:
                        w.writerow([r.id, "hi", r.word_count, "true", r.text, rater, str(r.difficulty_tier), "3", ""])
            val = evaluate_agreement([r1_csv, r2_csv], corpus_path)
            self.assertEqual(val["status"], "validated")
            self.assertAlmostEqual(val["krippendorff_alpha_ordinal_overlap_30"], 1.0, places=5)
            self.assertEqual(val["all_tiers_alignment"]["human_vs_indicread"]["status"], "ok")

    def test_extract_windows_preserves_punctuation_and_rule3_insufficient_data(self):
        long_text = " ".join(["बिल्ली घर आई। उसने दूध पिया। वह सो गई। शाम हो गई।"] * 12)
        rec = build_record(
            record_id="hi-win",
            language="hi",
            text=long_text,
            difficulty_tier=1,
            raw_source_level="level_1",
            label_basis="pratham_reading_level",
            domain="children_fiction",
            source_name="test",
            source_doc_id="d1",
            source_title="d1",
            source_url="https://example.org",
            author="a",
            license_name="CC BY 4.0",
            attribution="a",
        )
        wins = extract_fixed_windows(rec, target_words=60, min_words=45, max_words=75)
        self.assertGreaterEqual(len(wins), 2)
        for w in wins:
            self.assertTrue(45 <= w.word_count <= 75)
            self.assertIn("।", w.text)
        # Fewer than MIN_EVAL_N or fewer than MIN_EVAL_TIERS -> insufficient data
        tiny = [rec] * (MIN_EVAL_N - 1)
        from indicread.scorer import IndicReadScorer
        res = evaluate_subset(tiny, IndicReadScorer(), ["hi"], n_boot=20)
        self.assertEqual(res["hi"]["status"], "insufficient data")
        self.assertEqual(MIN_EVAL_TIERS, 3)


if __name__ == "__main__":
    unittest.main()

