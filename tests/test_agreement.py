from __future__ import annotations

import contextlib
import csv
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from indicread.cli import main as cli_main
from indicread.dataset import build_record, save_corpus


def _synthetic_corpus(tmp_path: Path, n: int = 24) -> Path:
    recs = []
    for i in range(n):
        tier = (i % 4) + 1
        txt = (
            " ".join(["राम ने आम खाया।"] * 12)
            if tier <= 2
            else " ".join(["संवैधानिक लोकतंत्र अत्यंत आवश्यक है।"] * 12)
        )
        recs.append(
            build_record(
                record_id=f"hi-{i}",
                language="hi",
                text=txt,
                difficulty_tier=tier,
                raw_source_level=f"level_{tier}",
                label_basis="pratham_reading_level",
                domain="children_fiction",
                source_name="synthetic_test",
                source_doc_id=f"doc-{i}",
                source_title=f"Synthetic {i}",
                source_url="https://example.org",
                author="synthetic",
                license_name="CC BY 4.0",
                attribution="synthetic",
            )
        )
    corpus_path = tmp_path / "corpus.jsonl"
    save_corpus(recs, corpus_path)
    return corpus_path, recs


class TestAgreementAndCliUnification(unittest.TestCase):
    def test_agreement_module_metrics_and_degenerate_cases(self) -> None:
        from indicread.agreement import (
            krippendorff_alpha_ordinal,
            linear_weighted_kappa,
        )
        from indicread.eval import quadratic_weighted_kappa

        ya = np.array([1, 2, 3, 4, 5])
        yb = np.array([1, 2, 3, 4, 5])
        self.assertAlmostEqual(linear_weighted_kappa(ya, yb), 1.0, places=6)
        self.assertAlmostEqual(quadratic_weighted_kappa(ya, yb), 1.0, places=6)
        self.assertEqual(linear_weighted_kappa(np.array([], dtype=int), np.array([], dtype=int)), 0.0)

        perfect = [[1, 1], [2, 2], [3, 3], [4, 4], [5, 5]]
        self.assertAlmostEqual(krippendorff_alpha_ordinal(perfect), 1.0, places=6)
        constant = [[3, 3], [3, 3], [3, 3]]
        self.assertAlmostEqual(krippendorff_alpha_ordinal(constant), 1.0, places=6)
        singletons = [[1], [2], [3]]
        self.assertEqual(krippendorff_alpha_ordinal(singletons), 0.0)

        mixed = [[1, 1, 2], [2, 2], [3, 4, 3], [4, 4], [5, 5, 4]]
        alpha = krippendorff_alpha_ordinal(mixed)
        self.assertGreater(alpha, 0.70)
        self.assertLess(alpha, 1.0)

    def test_cli_audit_human_sheet_multi_rater_columns_and_json(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            corpus_path, recs = _synthetic_corpus(tmp_path, n=24)
            multi_csv = tmp_path / "overlap.csv"
            with multi_csv.open("w", encoding="utf-8", newline="") as fh:
                w = csv.writer(fh)
                w.writerow(["id", "is_overlap_30", "text", "rater_1", "rater_2"])
                for r in recs:
                    w.writerow([r.id, "true", r.text, str(r.difficulty_tier), str(r.difficulty_tier)])
            out_json = tmp_path / "out" / "agreement.json"
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = cli_main(
                    [
                        "audit-human-sheet",
                        "--corpus", str(corpus_path),
                        "--sheet", str(multi_csv),
                        "--json-out", str(out_json),
                    ]
                )
            self.assertEqual(rc, 0)
            res = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(res["status"], "validated")
            self.assertEqual(res["double_rated_items"], 24)
            self.assertEqual(res["overlap_30_rated_items"], 24)
            self.assertAlmostEqual(res["krippendorff_alpha_ordinal_overlap_30"], 1.0, places=5)
            pair = res["pairwise_rater_agreement"]["rater_1__vs__rater_2"]
            self.assertEqual(pair["qwk"], 1.0)
            self.assertEqual(pair["lwk"], 1.0)
            self.assertEqual(res["all_tiers_alignment"]["human_vs_proxy_tier"]["status"], "ok")
            self.assertIn("Krippendorff", buf.getvalue())

    def test_cli_audit_human_sheet_multi_file_matches_script(self) -> None:
        from score_human_agreement import evaluate_agreement

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            corpus_path, recs = _synthetic_corpus(tmp_path, n=24)
            r1_csv = tmp_path / "r1.csv"
            r2_csv = tmp_path / "r2.csv"
            for rater, path, offset in [("r1", r1_csv, 0), ("r2", r2_csv, 1)]:
                with path.open("w", encoding="utf-8", newline="") as fh:
                    w = csv.writer(fh)
                    w.writerow(["id", "is_overlap_30", "text", "rater_id", "human_tier_1_to_5"])
                    for idx, r in enumerate(recs):
                        val = max(1, min(5, r.difficulty_tier + (offset if idx % 6 == 0 else 0)))
                        w.writerow([r.id, "true", r.text, rater, str(val)])
            out_json = tmp_path / "multi_file.json"
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = cli_main(
                    [
                        "audit-human-sheet",
                        "--corpus", str(corpus_path),
                        "--sheet", str(r1_csv), str(r2_csv),
                        "--json-out", str(out_json),
                    ]
                )
            self.assertEqual(rc, 0)
            cli_res = json.loads(out_json.read_text(encoding="utf-8"))
            script_res = evaluate_agreement([r1_csv, r2_csv], corpus_path)
            self.assertEqual(cli_res, script_res)

    def test_cli_audit_human_sheet_legacy_single_rater_and_rule3(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            corpus_path, recs = _synthetic_corpus(tmp_path, n=8)
            single_csv = tmp_path / "single.csv"
            with single_csv.open("w", encoding="utf-8", newline="") as fh:
                w = csv.writer(fh)
                w.writerow(["id", "language", "text", "human_tier_1_to_5", "notes"])
                for r in recs[:4]:
                    w.writerow([r.id, r.language, r.text, str(r.difficulty_tier), "ok"])
            out_json = tmp_path / "single.json"
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = cli_main(
                    [
                        "audit-human-sheet",
                        "--corpus", str(corpus_path),
                        "--sheet", str(single_csv),
                        "--json-out", str(out_json),
                    ]
                )
            self.assertEqual(rc, 0)
            out = buf.getvalue()
            self.assertIn("Rated passages: 4", out)
            self.assertIn("Human vs. Proxy Label", out)
            res = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(res["all_tiers_alignment"]["human_vs_proxy_tier"]["status"], "insufficient data")

            blank_csv = tmp_path / "blank.csv"
            with blank_csv.open("w", encoding="utf-8", newline="") as fh:
                w = csv.writer(fh)
                w.writerow(["id", "text", "rater_1", "rater_2"])
                for r in recs[:4]:
                    w.writerow([r.id, r.text, "", ""])
            blank_json = tmp_path / "blank.json"
            with contextlib.redirect_stdout(io.StringIO()):
                rc_b = cli_main(
                    [
                        "audit-human-sheet",
                        "--corpus", str(corpus_path),
                        "--sheet", str(blank_csv),
                        "--json-out", str(blank_json),
                    ]
                )
            self.assertEqual(rc_b, 0)
            self.assertEqual(json.loads(blank_json.read_text(encoding="utf-8"))["status"], "unvalidated")


if __name__ == "__main__":
    unittest.main()
