from __future__ import annotations

import contextlib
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

import eval_local_textbooks as elt
from indicread.baselines import StructuralFormulaBaseline
from indicread.eval import bootstrap_ci, pairwise_concordance, spearman_rho
from indicread.features import extract_features


def _make_hindi_passage(words_per_sent: int, num_sents: int, word: str = "कमल") -> str:
    sent = " ".join([word] * words_per_sent) + "।"
    return " ".join([sent] * num_sents)


class TestEvalLocalTextbooks(unittest.TestCase):
    def test_infer_class_level_arabic_and_roman(self) -> None:
        root = Path("books")
        cases = [
            ("class_1/ch1.txt", 1),
            ("grade_02/ch1.txt", 2),
            ("std-12/ch1.txt", 12),
            ("class_ix/ch1.txt", 9),
            ("grade_x/ch1.txt", 10),
            ("std_XII/ch1.txt", 12),
            ("class_iv/ch1.txt", 4),
            ("VIII/ch1.txt", 8),
            ("11/ch1.txt", 11),
            ("class_intro/ch1.txt", None),
            ("grade_xiii/ch1.txt", None),
            ("class_iiii/ch1.txt", None),
            ("class_0/ch1.txt", None),
            ("class_13/ch1.txt", None),
            ("v_notes/ch1.txt", None),
            ("mix/ch1.txt", None),
        ]
        for rel, expected in cases:
            with self.subTest(rel=rel):
                self.assertEqual(elt._infer_class_level(root / rel, root), expected)

    def test_fixed_windows_baselines_cluster_ci_and_json_export(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "books"
            # 3 classes (Roman + Arabic), 4 chapters per class, each chapter yields 2x 60-word windows -> N=24
            specs = [
                ("class_i", "कमल", 10, 12),
                ("grade_vi", "प्रस्तावना", 12, 10),
                ("std_x", "संविधान", 15, 8),
            ]
            for folder, word, wps, ns in specs:
                d = root / folder
                d.mkdir(parents=True)
                for ch in range(4):
                    (d / f"ch{ch}.txt").write_text(
                        _make_hindi_passage(wps, ns, word=word),
                        encoding="utf-8",
                    )

            out_json = Path(tmp) / "reports" / "eval.json"
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = elt.main(
                    [
                        "--dir", str(root),
                        "--lang", "hi",
                        "--fixed-windows",
                        "--n-boot", "40",
                        "--seed", "7",
                        "--json-out", str(out_json),
                    ]
                )
            self.assertEqual(rc, 0)
            payload = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(payload["status"], "ok")
            self.assertTrue(payload["fixed_windows"])
            self.assertEqual(payload["n_documents"], 12)
            self.assertEqual(payload["n_passages"], 24)
            self.assertEqual(payload["classes"], [1, 6, 10])

            expected_scorers = {
                "indicread_calibrated",
                "hindi_readability_hgl",
                "sinha_structural",
                "structural_formula",
                "word_count_only",
                "mean_sentence_length",
            }
            self.assertEqual(set(payload["scorers"].keys()), expected_scorers)

            # Verify cluster-bootstrap CI matches indicread.eval.bootstrap_ci directly
            y_true = []
            group_ids = []
            wc_preds = []
            msl_preds = []
            sf_preds = []
            sf_model = StructuralFormulaBaseline()
            for grade, (folder, _, _, _) in zip((1, 6, 10), specs):
                for ch in range(4):
                    doc_path = root / folder / f"ch{ch}.txt"
                    rec = elt._build_local_record(
                        doc_path, root, grade, "hi"
                    )
                    from indicread.eval import extract_fixed_windows

                    for w in extract_fixed_windows(rec):
                        y_true.append(float(grade))
                        group_ids.append(w.source_doc_id)
                        feats = extract_features(w.text, language="hi")
                        wc_preds.append(float(feats["word_count"]))
                        msl_preds.append(float(feats["avg_sentence_len_words"]))
                        sf_preds.append(float(sf_model.score(w.text, "hi").difficulty_score))

            yt = np.array(y_true, dtype=np.float64)
            for name, yp_list in [
                ("word_count_only", wc_preds),
                ("mean_sentence_length", msl_preds),
                ("structural_formula", sf_preds),
            ]:
                yp = np.array(yp_list, dtype=np.float64)
                entry = payload["scorers"][name]
                self.assertEqual(entry["status"], "ok")
                self.assertAlmostEqual(entry["spearman_rho"], round(spearman_rho(yt, yp), 4), places=4)
                exp_ci = bootstrap_ci(yt, yp, spearman_rho, n_boot=40, seed=7, group_ids=group_ids)
                self.assertEqual(entry["spearman_ci95"], list(exp_ci))
                exp_conc_ci = bootstrap_ci(yt, yp, pairwise_concordance, n_boot=40, seed=7, group_ids=group_ids)
                self.assertEqual(entry["concordance_ci95"], list(exp_conc_ci))

    def test_rule3_guard_insufficient_n_and_classes(self) -> None:
        # Case A: N=6 (< 20) across 3 classes -> insufficient data, no CI
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "small"
            for folder in ("class_i", "class_v", "class_x"):
                d = root / folder
                d.mkdir(parents=True)
                for i in range(2):
                    (d / f"ch{i}.txt").write_text(_make_hindi_passage(10, 3), encoding="utf-8")
            out_json = Path(tmp) / "small.json"
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = elt.main(["--dir", str(root), "--lang", "hi", "--json-out", str(out_json)])
            self.assertEqual(rc, 0)
            self.assertIn("insufficient data", buf.getvalue().lower())
            scorer_lines = buf.getvalue().splitlines()[3:]
            for line in scorer_lines:
                self.assertNotIn("[", line)
            data = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(data["status"], "insufficient data")
            self.assertEqual(data["n_passages"], 6)
            self.assertIsNone(data["scorers"]["word_count_only"].get("spearman_ci95"))

        # Case B: N=20 (>= 20) across only 2 classes (< 3) -> insufficient data, no CI
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "two_classes"
            for folder in ("class_1", "class_2"):
                d = root / folder
                d.mkdir(parents=True)
                for i in range(10):
                    (d / f"ch{i}.txt").write_text(_make_hindi_passage(10, 3), encoding="utf-8")
            out_json = Path(tmp) / "two.json"
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = elt.main(["--dir", str(root), "--lang", "hi", "--json-out", str(out_json)])
            self.assertEqual(rc, 0)
            self.assertIn("insufficient data", buf.getvalue().lower())
            data = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(data["status"], "insufficient data")
            self.assertEqual(data["classes"], [1, 2])

    def test_non_hindi_marks_hgl_not_applicable(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "mr_books"
            for folder in ("class_i", "class_v", "class_x"):
                d = root / folder
                d.mkdir(parents=True)
                for i in range(7):
                    (d / f"ch{i}.txt").write_text(
                        _make_hindi_passage(10, 3, word="पाणी"), encoding="utf-8"
                    )
            out_json = Path(tmp) / "mr.json"
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = elt.main(
                    ["--dir", str(root), "--lang", "mr", "--n-boot", "20", "--json-out", str(out_json)]
                )
            self.assertEqual(rc, 0)
            data = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(data["scorers"]["hindi_readability_hgl"]["status"], "not applicable")
            self.assertIn("not applicable", buf.getvalue())

    def test_too_few_files_still_exits(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "tiny"
            (root / "class_1").mkdir(parents=True)
            (root / "class_1" / "ch1.txt").write_text(_make_hindi_passage(10, 3), encoding="utf-8")
            with self.assertRaises(SystemExit):
                elt.main(["--dir", str(root), "--lang", "hi"])


if __name__ == "__main__":
    unittest.main()
