from contextlib import redirect_stderr, redirect_stdout
from dataclasses import replace
import csv
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from indicread.cli import main as cli_main
from indicread.dataset import assign_grouped_splits, build_record, save_corpus
from indicread.scorer import IndicReadScorer


class TestCliWorkflow(unittest.TestCase):
    def test_missing_corpus_returns_actionable_error_for_all_corpus_commands(self):
        with tempfile.TemporaryDirectory() as tmp:
            missing = str(Path(tmp) / "missing.jsonl")
            output = Path(tmp) / "output"
            commands = [
                ["audit"],
                ["train", "--out", str(output)],
                ["eval", "--json-out", str(output)],
                ["inspect-errors", "--lang", "hi"],
                ["export-blind-sheet", "--lang", "hi", "--out", str(output)],
                ["audit-human-sheet", "--sheet", str(output)],
                ["report", "--out", str(output)],
                ["cross-lingual"],
                ["dashboard", "--out", str(output)],
            ]
            for command in commands:
                with self.subTest(command=command[0]):
                    stderr, stdout = io.StringIO(), io.StringIO()
                    with redirect_stderr(stderr), redirect_stdout(stdout):
                        code = cli_main([*command, "--corpus", missing])
                    self.assertEqual(code, 1)
                    self.assertIn("Corpus error: data not bundled", stderr.getvalue())
                    self.assertIn("missing.jsonl", stderr.getvalue())
                    self.assertIn("--corpus", stderr.getvalue())
                    self.assertNotIn("Traceback", stderr.getvalue())
                    self.assertEqual(stdout.getvalue(), "")
                    self.assertFalse(output.exists())

    def test_eval_windows_and_length_baselines(self):
        sentence = " ".join(["घर"] * 30) + "।"
        records = [
            build_record(
                record_id=str(i), language="hi", text=" ".join([sentence] * 4),
                difficulty_tier=tier, raw_source_level="test",
                label_basis="test", domain="children_fiction", source_name="test",
                source_doc_id=str(i), source_title=str(i),
                source_url="https://example.org", author="test",
                license_name="CC BY 4.0", attribution="test", split="test",
            )
            for i, tier in enumerate([1, 2, 3] * 3 + [4, 5])
        ]
        with tempfile.TemporaryDirectory() as tmp:
            corpus = Path(tmp) / "corpus.jsonl"
            output = Path(tmp) / "results.json"
            base = ["eval", "--corpus", str(corpus), "--json-out", str(output)]

            def evaluate(sample, *flags):
                save_corpus(sample, corpus)
                with redirect_stdout(io.StringIO()) as stdout:
                    self.assertEqual(cli_main(base + list(flags)), 0)
                rows = json.loads(output.read_text(encoding="utf-8"))
                return stdout.getvalue(), {row["scorer_name"]: row for row in rows}

            text, results = evaluate(records, "--fixed-windows", "--tiers-1-to-4")
            self.assertIn("word_count_only", text)
            self.assertNotIn("insufficient data", text)
            words = results["word_count_only"]
            self.assertEqual((words["n_passages"], words["n_documents"]), (20, 10))
            self.assertEqual(words["tier_means"], {str(i): 60 for i in range(1, 5)})
            self.assertEqual(results["mean_sentence_length"]["tier_means"]["1"], 30)
            self.assertIsNone(words["mae"])

            # Check the sample size and tier requirements independently.
            two_tiers = [replace(r, difficulty_tier=i % 2 + 1) for i, r in enumerate(records)]
            for sample, flags, count in [
                (records, [], 11),
                (records, ["--tiers-1-to-4"], 10),
                (two_tiers, ["--fixed-windows"], 22),
                (records[-1:], ["--tiers-1-to-4"], 0),
            ]:
                with self.subTest(count=count):
                    text, results = evaluate(sample, *flags)
                    self.assertIn("insufficient data", text)
                    for row in results.values():
                        self.assertEqual(row["n_passages"], count)
                        self.assertEqual(row["status"], "insufficient data")
                        self.assertNotIn("spearman_rho", row)

    def test_inspect_errors_filters_and_windows(self):
        text = " ".join(["घर"] * 60) + "।"
        records = [
            build_record(
                record_id=record_id, language="hi", text=text,
                difficulty_tier=tier, raw_source_level="test",
                label_basis="test", domain=domain, source_name="test",
                source_doc_id=record_id, source_title=record_id,
                source_url="https://example.org", author="test",
                license_name="CC BY 4.0", attribution="test", split="test",
            )
            for record_id, tier, domain in [
                ("story-low", 1, "children_fiction"),
                ("story-high", 5, "children_fiction"),
                ("nonfiction", 2, "informational"),
            ]
        ]
        with tempfile.TemporaryDirectory() as tmp:
            corpus = Path(tmp) / "corpus.jsonl"
            save_corpus(records, corpus)
            base = ["inspect-errors", "--lang", "hi", "--corpus", str(corpus)]
            cases = [
                ([], ["story-low", "story-high", "nonfiction"], [], False),
                (["--tiers-1-to-4"], ["story-low", "nonfiction"], ["story-high"], False),
                (["--domain", "children_fiction"], ["story-low", "story-high"], ["nonfiction"], False),
                (["--domain", "children_fiction", "--tiers-1-to-4", "--fixed-windows"],
                 ["story-low"], ["story-high", "nonfiction"], True),
                (["--domain", "informational", "--domain", "children_fiction"],
                 ["story-low", "story-high", "nonfiction"], [], False),
            ]
            for flags, included, excluded, windowed in cases:
                with self.subTest(flags=flags), redirect_stdout(io.StringIO()) as out:
                    self.assertEqual(cli_main(base + flags), 0)
                    rows = out.getvalue()
                    for record_id in included:
                        suffix = "#w0" if windowed else ""
                        self.assertIn(f"{record_id}{suffix} |", rows)
                    for record_id in excluded:
                        self.assertNotIn(record_id, rows)

    def test_train_fixed_windows_preserves_frozen_weights(self):
        sentence = " ".join(["घर"] * 60) + "।"
        records = [
            build_record(
                record_id=record_id, language="hi", text=text,
                difficulty_tier=tier, raw_source_level="test",
                label_basis="test", domain="test", source_name="test",
                source_doc_id=record_id, source_title=record_id,
                source_url="https://example.org", author="test",
                license_name="CC BY 4.0", attribution="test", split=split,
            )
            for record_id, text, tier, split in [
                ("train-a", sentence + " " + sentence, 1, "train"),
                ("train-b", sentence, 3, "train"),
                ("train-short", "घर।", 2, "train"),
                ("dev-a", sentence, 1, "dev"),
                ("test-a", sentence, 4, "test"),
            ]
        ]
        default_path = IndicReadScorer.default_weights_path()
        original = default_path.read_bytes()
        with tempfile.TemporaryDirectory() as tmp:
            corpus, weights = Path(tmp) / "data.jsonl", Path(tmp) / "experimental.json"
            save_corpus(records, corpus)
            base = ["train", "--corpus", str(corpus), "--fixed-windows"]
            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                self.assertNotEqual(cli_main(base), 0)
                self.assertNotEqual(cli_main(base + ["--out", str(default_path)]), 0)
                self.assertEqual(cli_main(base + ["--out", str(weights)]), 0)
            payload = json.loads(weights.read_text(encoding="utf-8"))
            self.assertEqual(payload["models"]["hi"]["train_size"], 3)
            self.assertEqual(payload["metadata"]["train_records"], 3)
            self.assertEqual(payload["metadata"]["dev_records"], 1)
            self.assertTrue(payload["metadata"]["fixed_windows"])
            self.assertEqual(default_path.read_bytes(), original)

            # A corpus with no eligible training windows must not write weights.
            save_corpus([records[2]], corpus)
            before = weights.read_bytes()
            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                self.assertNotEqual(cli_main(base + ["--out", str(weights)]), 0)
            self.assertEqual(weights.read_bytes(), before)

            # Reject train/dev document leakage before fitting.
            save_corpus([records[0], replace(records[3], source_doc_id=records[0].source_doc_id)], corpus)
            stderr = io.StringIO()
            with redirect_stdout(io.StringIO()), redirect_stderr(stderr):
                self.assertNotEqual(cli_main(base + ["--out", str(weights)]), 0)
            self.assertIn("disjoint train/dev", stderr.getvalue())
            self.assertEqual(weights.read_bytes(), before)

    def test_batch_invalid_input_preserves_output(self):
        valid = json.dumps({"body": "राम घर गया।", "language": "hi"}, ensure_ascii=False)
        cases = [
            ("missing-field", valid + '\n\n{"other":"missing"}', "line 3", "body"),
            ("invalid-language", valid + '\n{"body":"text","language":"xx"}', "line 2", "language"),
            ("non-object", valid + '\n[]', "line 2", "object"),
            ("invalid-json", valid + '\n{', "line 2", "JSON"),
            ("empty-text", valid + '\n{"body":" "}', "line 2", "text"),
            ("non-text", valid + '\n{"body":null}', "line 2", "text"),
            ("empty-input", "\n  \n", "no passages", ""),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source, output = root / "input.jsonl", root / "output.jsonl"
            for name, contents, expected, detail in cases:
                for existing in (True, False):
                    with self.subTest(case=name, existing=existing):
                        source.write_text(contents, encoding="utf-8")
                        if existing:
                            output.write_bytes(b"previous output\n")
                        else:
                            output.unlink(missing_ok=True)
                        stderr = io.StringIO()
                        with redirect_stderr(stderr):
                            rc = cli_main(["batch", "--input", str(source),
                                           "--out", str(output), "--text-field", "body"])
                        self.assertNotEqual(rc, 0)
                        self.assertIn(expected, stderr.getvalue())
                        self.assertIn(detail, stderr.getvalue())
                        if existing:
                            self.assertEqual(output.read_bytes(), b"previous output\n")
                        else:
                            self.assertFalse(output.exists())

    def test_batch_unreadable_or_blank_text_preserves_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            source, output = Path(tmp) / "input.txt", Path(tmp) / "output.jsonl"
            for contents in (None, b"\xff", b"\n \n"):
                with self.subTest(contents=contents):
                    if contents is not None:
                        source.write_bytes(contents)
                    output.write_bytes(b"previous output\n")
                    stderr = io.StringIO()
                    with redirect_stderr(stderr):
                        self.assertNotEqual(cli_main(["batch", "--input", str(source),
                                                     "--out", str(output)]), 0)
                    self.assertIn("Batch input", stderr.getvalue())
                    self.assertEqual(output.read_bytes(), b"previous output\n")

    def test_batch_valid_jsonl_retains_fields_and_language_fallback(self):
        rows = [
            {"body": "राम घर गया।", "id": 1},
            {"body": "বই পড়ি।", "language": "bn", "id": 2},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "input.jsonl"
            output = Path(tmp) / "output.jsonl"
            source.write_text("\n".join(json.dumps(row, ensure_ascii=False) for row in rows),
                              encoding="utf-8")
            with redirect_stdout(io.StringIO()):
                self.assertEqual(cli_main(["batch", "--input", str(source),
                                           "--out", str(output), "--text-field", "body"]), 0)
            results = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
            for row, result in zip(rows, results, strict=True):
                self.assertEqual({k: result[k] for k in row}, row)
                self.assertIn("indicread_score", result)
                self.assertIn("indicread_tier", result)
                self.assertIn("indicread_ease", result)

    def run_json(self, args, expected_code=0):
        with redirect_stdout(io.StringIO()) as stdout:
            self.assertEqual(cli_main([*args, "--json"]), expected_code)
        return json.loads(stdout.getvalue())

    def test_features_and_score_file_match_text(self):
        text = "घर में फूल हैं। बच्चे खेलते हैं।"
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "passage.txt"
            path.write_text(text, encoding="utf-8")
            for command in ("features", "score"):
                with self.subTest(command=command):
                    args = [command, "--lang", "hi"]
                    if command == "score":
                        args.append("--json")
                    outputs = []
                    for source in (["--file", str(path)], ["--text", text]):
                        with redirect_stdout(io.StringIO()) as stdout:
                            self.assertEqual(cli_main([*args, *source]), 0)
                        outputs.append(json.loads(stdout.getvalue()))
                    self.assertEqual(outputs[0], outputs[1])
                    features = outputs[0] if command == "features" else outputs[0]["features"]
                    self.assertEqual(features["word_count"], 7)

    def test_compare_file_pair_matches_text_pair(self):
        text_a, text_b = "घर में फूल हैं।", "बारिश हो रही है। बच्चे घर लौटे।"
        with tempfile.TemporaryDirectory() as tmp:
            path_a, path_b = Path(tmp) / "a.txt", Path(tmp) / "b.txt"
            path_a.write_text(text_a, encoding="utf-8")
            path_b.write_text(text_b, encoding="utf-8")
            by_file = self.run_json(["compare", "--lang", "hi",
                                     "--file-a", str(path_a), "--file-b", str(path_b)])
            by_text = self.run_json(["compare", "--lang", "hi",
                                     "--text-a", text_a, "--text-b", text_b])
            self.assertEqual(by_file, by_text)
            self.assertEqual(by_file["passage_a"]["word_count"], 4)
            self.assertEqual(by_file["passage_b"]["word_count"], 7)

    def test_cross_lingual_uses_parallel_groups_and_min_langs(self):
        records = [
            build_record(
                record_id=f"synthetic-{lang}", language=lang, text=text,
                difficulty_tier=1, raw_source_level="level_1",
                label_basis="pratham_reading_level", domain="children_fiction",
                source_name="synthetic", source_doc_id=f"synthetic-{lang}",
                source_title="Synthetic passage", source_url="https://example.org",
                author="Synthetic fixture", license_name="CC BY 4.0",
                attribution="Synthetic fixture", parallel_group_id="pb:synthetic",
            )
            for lang, text in (("hi", "घर में फूल हैं।"), ("bn", "ঘরে ফুল আছে।"))
        ]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "parallel.jsonl"
            save_corpus(records, path)
            for minimum in (2, 3):
                with self.subTest(min_langs=minimum), redirect_stdout(io.StringIO()) as stdout:
                    self.assertEqual(cli_main(["cross-lingual", "--corpus", str(path),
                                               "--min-langs", str(minimum)]), 0)
                report = json.loads(stdout.getvalue())
                self.assertEqual(report["parallel_groups"], int(minimum == 2))
                self.assertGreaterEqual(report["mean_cross_lang_std"], 0.0)
                self.assertEqual(report["pair_correlations"], {})

    def test_missing_or_invalid_utf8_text_file_exit_status(self):
        # Test the actual command entry point: main() may raise rather than return.
        root = Path(__file__).resolve().parents[1]
        env = dict(os.environ, PYTHONPATH=str(root / "src"))
        with tempfile.TemporaryDirectory() as tmp:
            good, missing, corrupt = (Path(tmp) / name for name in ("good.txt", "missing.txt", "bad.txt"))
            good.write_text("घर में फूल हैं।", encoding="utf-8")
            corrupt.write_bytes(b"\xff")
            for path, diagnostic in ((missing, "FileNotFoundError"), (corrupt, "UnicodeDecodeError")):
                cases = [
                    ["features", "--file", str(path)],
                    ["score", "--file", str(path)],
                    ["compare", "--file-a", str(path), "--file-b", str(good)],
                    ["compare", "--file-a", str(good), "--file-b", str(path)],
                ]
                for args in cases:
                    with self.subTest(file=path.name, args=args[0:2]):
                        result = subprocess.run(
                            [sys.executable, "-m", "indicread.cli", args[0], "--lang", "hi", *args[1:]],
                            cwd=tmp, env=env, capture_output=True, text=True,
                            timeout=30,
                        )
                        self.assertEqual(result.returncode, 1)
                        self.assertEqual(result.stdout, "")
                        self.assertIn(diagnostic, result.stderr)

    def test_end_to_end_audit_train_eval_and_export(self):
        easy_docs = [
            ("d1", "बिल्ली घर आई। उसने दूध पिया। वह सो गई। शाम हो गई।"),
            ("d2", "राम ने आम खाया। सीता स्कूल गई। चिड़िया गाना गा रही थी।"),
            ("d3", "नदी में नाव चली। बच्चे बहुत खुश हुए। सूरज चमक रहा था।"),
            ("d4", "हवा धीरे चली। पत्ते हिलने लगे। बारिश की बूंदें गिर पड़ीं।"),
            ("d5", "दादी ने कहानी सुनाई। सब बच्चे ध्यान से सुनते रहे। रात हो गई।"),
        ]
        hard_docs = [
            ("d6", "संवैधानिक लोकतंत्र में संस्थागत उत्तरदायित्व एवं प्रशासनिक पारदर्शिता अत्यंत आवश्यक मानी जाती है।"),
            ("d7", "अर्थव्यवस्था में मुद्रास्फीति तथा राजकोषीय नीति के पारस्परिक प्रभावों का गहन विश्लेषण किया जाता है।"),
            ("d8", "वैज्ञानिक अनुसंधान में परिकल्पनाओं के परीक्षण हेतु प्रायोगिक प्रमाणों का व्यवस्थित संकलन आवश्यक होता है।"),
            ("d9", "जैवविविधता के संरक्षण हेतु पर्यावरणीय नीतियों का प्रभावी क्रियान्वयन समय की महत्वपूर्ण आवश्यकता है।"),
            ("d10", "संचार प्रौद्योगिकी के विकास ने वैश्विक सूचना तंत्र की संरचना में व्यापक परिवर्तन उत्पन्न किया है।"),
        ]
        recs = []
        for idx, (doc, txt) in enumerate(easy_docs):
            recs.append(
                build_record(
                    record_id=f"hi-e-{idx}",
                    language="hi",
                    text=txt,
                    difficulty_tier=1,
                    raw_source_level="level_1",
                    label_basis="pratham_reading_level",
                    domain="children_fiction",
                    source_name="test",
                    source_doc_id=doc,
                    source_title=doc,
                    source_url="https://example.org",
                    author="author",
                    license_name="CC BY 4.0",
                    attribution="author",
                )
            )
        for idx, (doc, txt) in enumerate(hard_docs):
            recs.append(
                build_record(
                    record_id=f"hi-h-{idx}",
                    language="hi",
                    text=txt,
                    difficulty_tier=5,
                    raw_source_level="wiki",
                    label_basis="wikimedia_encyclopedic_prose",
                    domain="encyclopedic_informational",
                    source_name="Wikipedia",
                    source_doc_id=doc,
                    source_title=doc,
                    source_url="https://hi.wikipedia.org",
                    author="Wikipedia contributors",
                    license_name="CC BY-SA 4.0",
                    attribution="Wikipedia contributors",
                )
            )

        split_recs = assign_grouped_splits(recs, train_ratio=0.60, dev_ratio=0.20, seed=7)
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            corpus_path = tmp_path / "bench.jsonl"
            weights_path = tmp_path / "weights.json"
            eval_json = tmp_path / "eval.json"
            blind_csv = tmp_path / "blind.csv"
            save_corpus(split_recs, corpus_path)

            self.assertEqual(cli_main(["audit", "--corpus", str(corpus_path), "--min-words", "8"]), 0)
            audit_args = ["audit", "--corpus", str(corpus_path), "--min-words"]
            audit = self.run_json([*audit_args, "8"])
            self.assertEqual(set(audit), {
                "total_records", "languages", "splits", "licenses", "wikipedia_audit",
                "errors", "warnings", "passed",
            })
            self.assertTrue(audit["passed"])
            self.assertEqual(audit["total_records"], len(split_recs))
            self.assertEqual(audit["languages"], {"hi": len(split_recs)})
            # The fixture lacks Wikipedia revision metadata, required only for release.
            self.assertTrue(audit["warnings"])
            failed = self.run_json([*audit_args, "8", "--release"], expected_code=1)
            self.assertFalse(failed["passed"])
            self.assertTrue(failed["errors"])

            self.assertEqual(cli_main(["train", "--corpus", str(corpus_path), "--out", str(weights_path)]), 0)
            self.assertTrue(weights_path.exists())
            self.assertEqual(
                cli_main([
                    "eval",
                    "--corpus", str(corpus_path),
                    "--split", "test",
                    "--weights", str(weights_path),
                    "--json-out", str(eval_json),
                ]),
                0,
            )
            loaded_eval = json.loads(eval_json.read_text(encoding="utf-8"))
            self.assertTrue(len(loaded_eval) >= 4)
            self.assertEqual(
                cli_main(["inspect-errors", "--corpus", str(corpus_path), "--lang", "hi", "--weights", str(weights_path)]),
                0,
            )
            self.assertEqual(
                cli_main(["export-blind-sheet", "--corpus", str(corpus_path), "--lang", "hi", "--out", str(blind_csv)]),
                0,
            )
            self.assertTrue(blind_csv.exists())

            with blind_csv.open("r", encoding="utf-8") as bf:
                rows = list(csv.DictReader(bf))
            self.assertEqual(len(rows), 2)

            # Populate simulated human ratings across mixed tiers and verify audit-human-sheet
            all_csv = tmp_path / "all_blind.csv"
            mixed = [split_recs[0], split_recs[1], split_recs[-2], split_recs[-1]]
            with all_csv.open("w", encoding="utf-8", newline="") as fh:
                writer = csv.writer(fh)
                writer.writerow(["id", "language", "word_count", "text", "human_tier_1_to_5", "notes"])
                for r in mixed:
                    writer.writerow([r.id, r.language, r.word_count, r.text, str(r.difficulty_tier), "ok"])
            self.assertEqual(
                cli_main([
                    "audit-human-sheet",
                    "--corpus", str(corpus_path),
                    "--sheet", str(all_csv),
                    "--weights", str(weights_path),
                ]),
                0,
            )
            self.assertEqual(
                cli_main([
                    "score",
                    "--lang", "hi",
                    "--text", "बच्चा स्कूल गया। संविधान की प्रस्तावना महत्वपूर्ण है।",
                    "--weights", str(weights_path),
                    "--explain",
                    "--json",
                ]),
                0,
            )
            md_report = tmp_path / "REPORT.md"
            self.assertEqual(
                cli_main([
                    "report",
                    "--corpus", str(corpus_path),
                    "--weights", str(weights_path),
                    "--out", str(md_report),
                ]),
                0,
            )
            self.assertTrue(md_report.exists())

            compare_args = [
                "compare",
                "--lang", "hi",
                "--text-a", "राम घर गया। उसने आम खाया।",
                "--text-b", "संवैधानिक लोकतंत्र में संस्थागत उत्तरदायित्व एवं प्रशासनिक पारदर्शिता अत्यंत आवश्यक है।",
                "--weights", str(weights_path),
            ]
            self.assertEqual(cli_main(compare_args), 0)
            comparison = self.run_json(compare_args)
            self.assertEqual(set(comparison), {"passage_a", "passage_b", "delta", "top_drivers"})
            a, b = comparison["passage_a"], comparison["passage_b"]
            for passage in (a, b):
                self.assertEqual(set(passage), {"predicted_score", "predicted_tier", "ease_score", "word_count"})
                self.assertGreater(passage["word_count"], 0)
            self.assertAlmostEqual(comparison["delta"]["score"], b["predicted_score"] - a["predicted_score"])
            self.assertAlmostEqual(comparison["delta"]["ease"], b["ease_score"] - a["ease_score"])
            drivers = comparison["top_drivers"]
            self.assertEqual(len(drivers), 5)
            magnitudes = [abs(d["contribution_delta"]) for d in drivers]
            self.assertEqual(magnitudes, sorted(magnitudes, reverse=True))

            batch_in = tmp_path / "batch.txt"
            batch_out = tmp_path / "batch_scored.jsonl"
            batch_in.write_text(
                "राम घर गया। उसने आम खाया।\n"
                "संवैधानिक लोकतंत्र में संस्थागत उत्तरदायित्व एवं प्रशासनिक पारदर्शिता अत्यंत आवश्यक है।\n",
                encoding="utf-8",
            )
            self.assertEqual(
                cli_main([
                    "batch",
                    "--lang", "hi",
                    "--input", str(batch_in),
                    "--out", str(batch_out),
                    "--weights", str(weights_path),
                ]),
                0,
            )
            self.assertTrue(batch_out.exists())
            scored_lines = [json.loads(ln) for ln in batch_out.read_text(encoding="utf-8").splitlines() if ln.strip()]
            self.assertEqual(len(scored_lines), 2)
            self.assertLess(scored_lines[0]["indicread_score"], scored_lines[1]["indicread_score"])

            report_json = tmp_path / "cal_report.json"
            report_json.write_text(
                json.dumps({
                    "corpus_totals": {"all": 10, "test": 2},
                    "test_results": {"hi": loaded_eval},
                    "within_storyweaver_t1_4": {},
                    "lolo_zero_shot": {},
                    "cross_lingual_parallel": {"parallel_groups": 0, "mean_cross_lang_std": 0.0},
                    "sample_disagreements": {},
                }),
                encoding="utf-8",
            )
            dash_html = tmp_path / "dash.html"
            self.assertEqual(
                cli_main([
                    "dashboard",
                    "--corpus", str(corpus_path),
                    "--report-json", str(report_json),
                    "--out", str(dash_html),
                ]),
                0,
            )
            self.assertTrue(dash_html.exists())
            self.assertIn("IndicRead Benchmark Dashboard", dash_html.read_text(encoding="utf-8"))

class TestScoreWarning(unittest.TestCase):
    def test_score_warns_on_non_indic_text(self):
        import contextlib, io
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            self.assertEqual(cli_main(["score", "--lang", "hi", "--text", "Hello world", "--json"]), 0)
        self.assertFalse(json.loads(out.getvalue())["valid"])


if __name__ == "__main__":
    unittest.main()

