"""Train calibrated IndicRead models, run LOLO & within-domain evaluations, and generate reports."""

from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from indicread.baselines import HindiReadabilityBaseline, SinhaBaseline, StructuralFormulaBaseline
from indicread.cli import main as cli_main
from indicread.dashboard import render_dashboard_html
from indicread.dataset import audit_corpus_files, load_corpus
from indicread.eval import evaluate_cross_lingual_parallel, evaluate_scorer, find_disagreements, spearman_rho
from indicread.scorer import IndicReadScorer

sys.path.insert(0, str(ROOT / "scripts"))
from run_validity_eval import evaluate_fixed_windows_t1_4, run_parallel_grouped_lolo


def main() -> int:
    corpus_paths = [ROOT / "data" / "storyweaver.jsonl", ROOT / "data" / "wikipedia.jsonl"]
    for cp in corpus_paths:
        if not cp.exists():
            raise SystemExit(f"Missing split corpus at {cp}.")

    all_recs = load_corpus(corpus_paths)
    audit = audit_corpus_files(corpus_paths)
    if not audit.passed:
        raise SystemExit(f"Corpus audit failed: {audit.errors[:5]}")

    train_recs = [r for r in all_recs if r.split == "train"]
    dev_recs = [r for r in all_recs if r.split == "dev"]
    test_recs = [r for r in all_recs if r.split == "test"]

    weights_file = ROOT / "src" / "indicread" / "models" / "default_weights.json"
    if weights_file.exists():
        scorer = IndicReadScorer.load(weights_file)
        weights_path = weights_file
    else:
        scorer = IndicReadScorer.fit_corpus(train_recs, dev_records=dev_recs)
        weights_path = scorer.save(
            metadata={
                "corpus": "data/storyweaver.jsonl + data/wikipedia.jsonl",
                "train_passages": len(train_recs),
                "dev_passages": len(dev_recs),
                "test_passages": len(test_recs),
                "languages": sorted({r.language for r in all_recs}),
            }
        )

    baselines = [
        ("indicread_calibrated", lambda t, l: scorer.score(t, l).predicted_score, True),
        ("hindi_readability_hgl", lambda t, l: HindiReadabilityBaseline().score(t, l).difficulty_score, False),
        ("sinha_structural", lambda t, l: SinhaBaseline().score(t, l).difficulty_score, False),
        ("structural_formula", lambda t, l: StructuralFormulaBaseline().score(t, l).difficulty_score, False),
    ]

    full_t14_wc_rho: dict[str, float | None] = {}
    for lang in sorted({r.language for r in all_recs}):
        t14_all = [r for r in all_recs if r.language == lang and r.difficulty_tier <= 4]
        if len(t14_all) >= 20 and len({r.difficulty_tier for r in t14_all}) >= 3:
            import numpy as np
            full_t14_wc_rho[lang] = round(
                spearman_rho(
                    np.array([float(r.difficulty_tier) for r in t14_all]),
                    np.array([float(r.word_count) for r in t14_all]),
                ),
                4,
            )
        else:
            full_t14_wc_rho[lang] = None

    langs = sorted({r.language for r in test_recs})
    fixed_win = evaluate_fixed_windows_t1_4(test_recs, scorer, langs)

    report: dict = {
        "weights_path": str(weights_path.relative_to(ROOT)),
        "corpus_totals": {
            "all": len(all_recs),
            "train": len(train_recs),
            "dev": len(dev_recs),
            "test": len(test_recs),
        },
        "full_t1_4_word_count_rho": full_t14_wc_rho,
        "fixed_window_t1_4": fixed_win,
        "test_results": {},
        "within_storyweaver_t1_4": {},
        "lolo_zero_shot": {},
        "cross_lingual_parallel": {},
        "sample_disagreements": {},
        "feature_weights": {
            lang: dict(zip(m.feature_names, m.weights))
            for lang, m in sorted(scorer.models.items())
        },
        "fallback_weights": {
            scope: dict(zip(m.feature_names, m.weights))
            for scope, m in sorted(scorer.fallback_models.items())
        },
    }

    lolo_grouped = run_parallel_grouped_lolo(all_recs)
    report["lolo_zero_shot"] = lolo_grouped
    langs = sorted({r.language for r in test_recs})
    for lang in langs:
        lang_results = []
        print(f"\n=== Test Evaluation: {lang} ===")
        print(f"{'Scorer':24s} {'N':>5s} {'Docs':>5s} {'Spearman':>9s} {'95% CI':>17s} {'Conc.':>7s} {'MAE':>6s} {'QWK':>6s}")
        for name, fn, tier_err in baselines:
            if name == "hindi_readability_hgl" and lang != "hi":
                lang_results.append({"scorer_name": name, "language": lang, "status": "not applicable"})
                print(f"{name:24s} {'not applicable':>5s}")
                continue
            metrics = evaluate_scorer(test_recs, fn, scorer_name=name, language=lang, compute_tier_errors=tier_err)
            lang_results.append(metrics.to_dict())
            ci = f"[{metrics.spearman_ci95[0]:.3f}, {metrics.spearman_ci95[1]:.3f}]"
            mae = f"{metrics.mae:.3f}" if metrics.mae is not None else "  n/a"
            qwk = f"{metrics.qwk:.3f}" if metrics.qwk is not None else "  n/a"
            print(
                f"{name:24s} {metrics.n_passages:5d} {metrics.n_documents:5d} "
                f"{metrics.spearman_rho:9.3f} {ci:>17s} {metrics.pairwise_concordance:7.3f} {mae:>6s} {qwk:>6s}"
            )

        # Within-StoryWeaver (Tiers 1-4 only) evaluation (Rule 3: N >= 20 and >= 3 tiers)
        sw_test = [r for r in test_recs if r.language == lang and r.difficulty_tier <= 4]
        sw_tiers = {r.difficulty_tier for r in sw_test}
        if len(sw_test) >= 20 and len(sw_tiers) >= 3:
            sw_metrics = evaluate_scorer(
                sw_test,
                lambda t, l: scorer.score(t, l).predicted_score,
                scorer_name="indicread_within_t1_4",
                language=lang,
                compute_tier_errors=True,
            )
            report["within_storyweaver_t1_4"][lang] = sw_metrics.to_dict()
            sw_ci = f"[{sw_metrics.spearman_ci95[0]:.3f}, {sw_metrics.spearman_ci95[1]:.3f}]"
            print(
                f"{'within_storyweaver_t1_4':24s} {sw_metrics.n_passages:5d} {sw_metrics.n_documents:5d} "
                f"{sw_metrics.spearman_rho:9.3f} {sw_ci:>17s} {sw_metrics.pairwise_concordance:7.3f} "
                f"{sw_metrics.mae:6.3f} {sw_metrics.qwk:6.3f}"
            )
        else:
            report["within_storyweaver_t1_4"][lang] = {
                "scorer_name": "indicread_within_t1_4",
                "language": lang,
                "status": "insufficient data",
                "n_passages": len(sw_test),
                "n_documents": len({(r.language, r.source_doc_id) for r in sw_test}),
            }
            print(f"{'within_storyweaver_t1_4':24s} insufficient data (N={len(sw_test)}, tiers={len(sw_tiers)})")

        lolo_entry = lolo_grouped[lang]
        lolo_ci = f"[{lolo_entry['spearman_ci95'][0]:.3f}, {lolo_entry['spearman_ci95'][1]:.3f}]"
        print(
            f"{'lolo_parallel_grouped':24s} {lolo_entry['n_passages']:5d} {lolo_entry['n_documents']:5d} "
            f"{lolo_entry['spearman_rho']:9.3f} {lolo_ci:>17s} {lolo_entry['pairwise_concordance']:7.3f} "
            f"{lolo_entry['mae']:6.3f} {lolo_entry['qwk']:6.3f}"
        )

        report["test_results"][lang] = lang_results
        report["sample_disagreements"][lang] = find_disagreements(
            [r for r in test_recs if r.language == lang],
            lambda t, l: scorer.score(t, l).predicted_score,
            limit=5,
        )

    report["cross_lingual_parallel"] = evaluate_cross_lingual_parallel(
        all_recs,
        lambda t, l: scorer.score(t, l).predicted_score,
        min_langs=3,
    )
    print("\n=== Cross-Lingual Parallel Consistency ===")
    print(json.dumps(report["cross_lingual_parallel"], indent=2))

    out_report = ROOT / "data" / "calibration_report.json"
    out_report.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nSaved full calibration report to {out_report}")

    cli_main([
        "report",
        "--corpus", str(corpus_paths[0]), str(corpus_paths[1]),
        "--weights", str(weights_path),
        "--out", str(ROOT / "BENCHMARK_REPORT.md"),
    ])
    dash_path = render_dashboard_html(report, all_recs, ROOT / "BENCHMARK_DASHBOARD.html")
    print(f"Wrote interactive HTML dashboard to {dash_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
