import unittest

import numpy as np

from indicread.cli import main as cli_main
from indicread.dataset import build_record
from indicread.eval import (
    evaluate_cross_lingual_parallel,
    evaluate_scorer,
    extract_fixed_windows,
    find_disagreements,
    pairwise_concordance,
    pearson_r,
    quadratic_weighted_kappa,
    spearman_rho,
)


class TestEval(unittest.TestCase):
    def test_rank_and_kappa_metrics(self):
        yt = np.array([1, 2, 3, 4, 5], dtype=float)
        yp = np.array([1.1, 2.0, 2.9, 4.2, 4.8], dtype=float)
        self.assertAlmostEqual(spearman_rho(yt, yp), 1.0, places=5)
        self.assertGreater(pearson_r(yt, yp), 0.99)
        self.assertAlmostEqual(pairwise_concordance(yt, yp), 1.0, places=5)
        self.assertAlmostEqual(quadratic_weighted_kappa(yt.astype(int), np.rint(yp).astype(int)), 1.0, places=5)

    def test_spearman_handles_ties(self):
        yt = np.array([1, 1, 2, 3], dtype=float)
        yp = np.array([1.0, 1.0, 2.0, 3.0], dtype=float)
        self.assertAlmostEqual(spearman_rho(yt, yp), 1.0, places=5)

    def test_evaluate_scorer_and_disagreements(self):
        recs = [
            build_record(
                record_id=f"hi-{i}",
                language="hi",
                text=(
                    "बिल्ली आई और दूध पीकर चली गई। बगीचे में फूल खिले थे।"
                    if i <= 3
                    else "संवैधानिक व्यवस्था में संस्थागत उत्तरदायित्व एवं प्रशासनिक पारदर्शिता लोकतंत्र के आधारभूत सिद्धांत माने जाते हैं।"
                ),
                difficulty_tier=1 if i <= 3 else 5,
                raw_source_level="test",
                label_basis="test",
                domain="test",
                source_name="test",
                source_doc_id=f"d{i}",
                source_title=f"Doc {i}",
                source_url="https://example.org",
                author="test",
                license_name="CC BY 4.0",
                attribution="test",
                split="test",
            )
            for i in range(1, 7)
        ]
        metrics = evaluate_scorer(
            recs,
            score_fn=lambda t, l: 1.0 if "बिल्ली" in t else 5.0,
            scorer_name="perfect_toy",
            language="hi",
            n_boot=50,
        )
        self.assertAlmostEqual(metrics.spearman_rho, 1.0, places=4)
        self.assertAlmostEqual(metrics.pairwise_concordance, 1.0, places=4)

        errors = find_disagreements(recs, score_fn=lambda t, l: 3.0, limit=2)
        self.assertEqual(len(errors), 2)
        self.assertAlmostEqual(errors[0]["abs_error"], 2.0)

    def test_cross_lingual_parallel_evaluation(self):
        recs = [
            build_record(
                record_id=f"{lang}-p1",
                language=lang,
                text=txt,
                difficulty_tier=1,
                raw_source_level="level_1",
                label_basis="test",
                domain="children_fiction",
                source_name="pb",
                source_doc_id=f"d-{lang}",
                source_title="Story",
                source_url="https://example.org",
                author="a",
                license_name="CC BY 4.0",
                attribution="a",
                parallel_group_id="pb:0001",
            )
            for lang, txt in [
                ("hi", "हिरण दौड़ रहा था। वह कूद गया।"),
                ("mr", "हरणाचे पिल्लू पळत होते. त्याने उडी मारली."),
                ("ta", "மான்குட்டி ஓடியது. அது குதித்தது."),
            ]
        ]
        res = evaluate_cross_lingual_parallel(recs, score_fn=lambda t, l: 1.5, min_langs=3)
        self.assertEqual(res["parallel_groups"], 1)
        self.assertAlmostEqual(res["mean_cross_lang_std"], 0.0, places=5)

    def test_extract_fixed_windows_enforces_max_words_consistently(self):
        long_sent = " ".join(["बिल्ली"] * 80) + "।"
        short_mid = " ".join(["बच्चा"] * 5) + "।"
        valid_sent = " ".join(["किताब"] * 50) + "।"

        def _rec(rid: str, text: str):
            return build_record(
                record_id=rid,
                language="hi",
                text=text,
                difficulty_tier=2,
                raw_source_level="test",
                label_basis="test",
                domain="test",
                source_name="test",
                source_doc_id=rid,
                source_title=rid,
                source_url="https://example.org",
                author="test",
                license_name="CC BY 4.0",
                attribution="test",
            )

        # Overlong sentence mid-passage must be skipped just like trailing overlong sentence.
        mid_wins = extract_fixed_windows(_rec("mid", f"{long_sent} {short_mid} {valid_sent}"))
        self.assertEqual([w.word_count for w in mid_wins], [55])

        trail_wins = extract_fixed_windows(_rec("trail", f"{valid_sent} {long_sent}"))
        self.assertEqual([w.word_count for w in trail_wins], [50])

    def test_cli_score_smoke(self):
        rc = cli_main(["score", "--lang", "hi", "--text", "बच्चा स्कूल गया। उसने पाठ पढ़ा।"])
        self.assertEqual(rc, 0)


if __name__ == "__main__":
    unittest.main()

