import unittest
from unittest.mock import patch

import numpy as np

from indicread.cli import main as cli_main
from indicread.dataset import build_record
from indicread.eval import (
    bootstrap_ci,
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
    def test_fixed_windows_respect_bounds(self):
        def sentence(word, count):
            return " ".join([word] * count) + "।"

        long = sentence("लंबा", 76)
        first = sentence("घर", 60)
        last = sentence("नदी", 60)
        short = sentence("फूल", 20)
        near_max = sentence("पेड़", 70)
        cases = [
            ("middle", [first, long, last], [first, last], [60, 60]),
            ("trailing", [first, long], [first], [60]),
            ("leading", [long, last], [last], [60]),
            ("long only", [long], [], []),
            ("short before overflow", [short, near_max], [near_max], [70]),
            ("short before long", [short, long, last], [last], [60]),
            ("exact bounds", [sentence("घर", 45), sentence("नदी", 75)],
             [sentence("घर", 45), sentence("नदी", 75)], [45, 75]),
            ("combine short sentences", [short, short, short],
             [" ".join([short, short, short])], [60]),
        ]
        for label, sentences, expected_texts, expected_counts in cases:
            with self.subTest(label=label):
                rec = build_record(
                    record_id="hi-window",
                    language="hi",
                    text=" ".join(sentences),
                    difficulty_tier=1,
                    raw_source_level="test",
                    label_basis="test",
                    domain="test",
                    source_name="test",
                    source_doc_id="doc",
                    source_title="Synthetic example",
                    source_url="https://example.org",
                    author="test",
                    license_name="CC BY 4.0",
                    attribution="test",
                    split="test",
                )
                windows = extract_fixed_windows(rec)
                self.assertEqual([w.text for w in windows], expected_texts)
                self.assertEqual([w.word_count for w in windows], expected_counts)
                self.assertEqual(
                    [w.id for w in windows],
                    [f"hi-window#w{i}" for i in range(len(windows))],
                )
                self.assertTrue(all(w.source_doc_id == "doc" for w in windows))

    def test_cluster_bootstrap_resamples_whole_documents(self):
        values = np.arange(6, dtype=float)
        groups = ["a", "b", "a", "c", "b", "c"]
        clusters = [[0, 2], [1, 4], [3, 5]]
        samples = []

        def metric(yt, yp):
            np.testing.assert_array_equal(yp, yt + 10)
            counts = np.bincount(yt.astype(int), minlength=6)
            for indices in clusters:
                self.assertEqual(len(set(counts[indices])), 1)
            samples.append(tuple(yt))
            return float(np.mean(yt))

        ci = bootstrap_ci(values, values + 10, metric,
                          n_boot=50, seed=19, group_ids=groups)
        rng = np.random.default_rng(19)
        expected = [
            tuple(values[np.concatenate([clusters[i] for i in rng.integers(0, 3, size=3)])])
            for _ in range(50)
        ]
        self.assertEqual(samples, expected)
        self.assertEqual(ci, tuple(round(float(v), 4) for v in
                                   np.percentile([np.mean(s) for s in expected], [2.5, 97.5])))

    def test_cluster_bootstrap_singletons_and_unequal_sizes(self):
        values = np.arange(6, dtype=float)
        metric = lambda yt, yp: float(np.mean(yt))
        self.assertEqual(
            bootstrap_ci(values, values, metric, n_boot=50),
            bootstrap_ci(values, values, metric, n_boot=50, group_ids=list(range(6))),
        )
        groups = ["a", "a", "a", "a", "b", "c"]
        lengths = []
        def record_length(yt, yp):
            lengths.append(len(yt))
            return float(np.mean(yt))
        bootstrap_ci(values, values, record_length, n_boot=100, group_ids=groups)
        self.assertGreater(len(set(lengths)), 1)
        with self.assertRaises(ValueError):
            bootstrap_ci(values, values, metric, group_ids=["a"])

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
        with patch("indicread.eval.bootstrap_ci", wraps=bootstrap_ci) as bootstrap:
            metrics = evaluate_scorer(
                recs,
                score_fn=lambda t, l: 1.0 if "बिल्ली" in t else 5.0,
                scorer_name="perfect_toy",
                language="hi",
                n_boot=50,
            )
        self.assertEqual(bootstrap.call_count, 2)
        for call in bootstrap.call_args_list:
            self.assertEqual(call.kwargs["group_ids"], [("hi", f"d{i}") for i in range(1, 7)])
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

    def test_cli_score_smoke(self):
        rc = cli_main(["score", "--lang", "hi", "--text", "बच्चा स्कूल गया। उसने पाठ पढ़ा।"])
        self.assertEqual(rc, 0)


if __name__ == "__main__":
    unittest.main()

