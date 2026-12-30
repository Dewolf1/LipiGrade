"""Round 5 Validity Evaluation Script (No tuning on fresh holdout; v0.1 frozen).

Computes (strictly on data/benchmark.jsonl splits; fresh_holdout preserved unmodified):
1. Primary Table: Length-controlled fixed-window evaluation (`target=60` words,
   sentence-aligned `[45..75]`w, punctuation preserved) across Tiers 1-4:
   `word_count_only`, `mean_sentence_length`, `structural_formula`, `sinha_structural`,
   `calibrated` with 95% bootstrap CIs.
2. Zero-shot Parallel-Grouped LOLO across all 10 languages (`parallel_group_id`
   overlap = 0): `word_count_only`, `mean_sentence_length`, `structural_formula`,
   `genre_only`, and `calibrated` with 95% CIs on All Tiers and Tiers 1-4 Only.
3. Full-passage `rho(word_count, tier)` confound metrics per language across full
   `benchmark.jsonl` and `test` split, marking unwindowed T1-4 as `length-confounded`.
4. Rule 3 reporting guardrails: prints `"insufficient data"` (no CI) when `N < 20` or
   `< 3` distinct tiers, and suppresses degenerate `genre_only` `1.000 [0, 1]` values.
"""

from __future__ import annotations

from collections import Counter, defaultdict
import json
from pathlib import Path
import random
import sys
from typing import Callable

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from indicread.baselines import HindiReadabilityBaseline, SinhaBaseline, StructuralFormulaBaseline
from indicread.dataset import BenchmarkRecord, load_corpus
from indicread.eval import (
    evaluate_scorer,
    extract_fixed_windows,
    spearman_rho,
)
from indicread.features import extract_features
from indicread.scorer import IndicReadScorer

MIN_EVAL_N = 20
MIN_EVAL_TIERS = 3


def _residualize(y: np.ndarray, covs: np.ndarray) -> np.ndarray:
    X = np.column_stack([np.ones(len(y), dtype=np.float64), covs])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    return y - (X @ beta)


def partial_spearman_with_ci(
    records: list[BenchmarkRecord],
    y_pred: np.ndarray,
    cov_fn: Callable[[BenchmarkRecord, dict[str, float]], list[float]],
    n_boot: int = 400,
    seed: int = 42,
) -> tuple[float, tuple[float, float]]:
    if len(records) < MIN_EVAL_N or len({r.difficulty_tier for r in records}) < MIN_EVAL_TIERS:
        return 0.0, (0.0, 0.0)

    y_true = np.array([float(r.difficulty_tier) for r in records], dtype=np.float64)
    feats_list = [extract_features(r.text, language=r.language) for r in records]
    covs = np.array([cov_fn(r, f) for r, f in zip(records, feats_list)], dtype=np.float64)

    res_true = _residualize(y_true, covs)
    res_pred = _residualize(y_pred, covs)
    if np.std(res_true) < 1e-9 or np.std(res_pred) < 1e-9:
        return 0.0, (0.0, 0.0)

    point = spearman_rho(res_true, res_pred)
    rng = np.random.default_rng(seed)
    boot_vals: list[float] = []
    n = len(records)
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        rt = _residualize(y_true[idx], covs[idx])
        rp = _residualize(y_pred[idx], covs[idx])
        boot_vals.append(spearman_rho(rt, rp) if np.std(rt) > 1e-9 and np.std(rp) > 1e-9 else 0.0)
    lo, hi = np.percentile(boot_vals, [2.5, 97.5])
    return round(float(point), 4), (round(float(lo), 4), round(float(hi), 4))


def _genre_only_eval(sub: list[BenchmarkRecord], lang: str, n_docs: int, n_boot: int) -> dict:
    from indicread.eval import bootstrap_ci, pairwise_concordance

    domains = {r.domain for r in sub}
    if len(domains) < 2:
        return {"scorer_name": "genre_only", "language": lang, "status": "n/a (single domain)"}
    non_t5_tiers = {r.difficulty_tier for r in sub if r.difficulty_tier <= 4}
    t5_count = sum(1 for r in sub if r.difficulty_tier == 5)
    if len(non_t5_tiers) < 2 or t5_count < 3 or (len(sub) - t5_count) < 3:
        return {"scorer_name": "genre_only", "language": lang, "status": "insufficient data"}
    y_true = np.array([float(r.difficulty_tier) for r in sub], dtype=np.float64)
    preds = np.array([5.0 if r.domain == "encyclopedic_informational" else 2.0 for r in sub], dtype=np.float64)
    g_rho = spearman_rho(y_true, preds)
    g_ci = bootstrap_ci(y_true, preds, spearman_rho, n_boot=n_boot)
    if g_ci[0] == 0.0 and g_ci[1] == 1.0:
        return {"scorer_name": "genre_only", "language": lang, "status": "insufficient data"}
    g_conc = pairwise_concordance(y_true, preds)
    g_conc_ci = bootstrap_ci(y_true, preds, pairwise_concordance, n_boot=n_boot)
    return {
        "scorer_name": "genre_only",
        "language": lang,
        "status": "ok",
        "n_passages": len(sub),
        "n_documents": n_docs,
        "spearman_rho": round(g_rho, 4),
        "spearman_ci95": list(g_ci),
        "pairwise_concordance": round(g_conc, 4),
        "concordance_ci95": list(g_conc_ci),
    }


def _word_count_confound_block(records: list[BenchmarkRecord], langs: list[str], n_boot: int = 400) -> dict[str, dict]:
    """Compute rho(word_count, tier) with 95% CIs across full passages (All Tiers & T1-4)."""
    out: dict[str, dict] = {}
    for lang in langs:
        sub_all = [r for r in records if r.language == lang]
        sub_t14 = [r for r in sub_all if r.difficulty_tier <= 4]

        def _wc_stat(items: list[BenchmarkRecord]) -> dict:
            tiers = {r.difficulty_tier for r in items}
            if len(items) < MIN_EVAL_N or len(tiers) < MIN_EVAL_TIERS:
                return {"status": "insufficient data", "n_passages": len(items), "n_tiers": len(tiers)}
            m = evaluate_scorer(
                items,
                lambda t, l: extract_features(t, language=l)["word_count"],
                "word_count_only",
                lang,
                compute_tier_errors=False,
                n_boot=n_boot,
            )
            wcs = [r.word_count for r in items]
            return {
                "status": "ok",
                "n_passages": len(items),
                "n_documents": m.n_documents,
                "word_count_range": [min(wcs), max(wcs)],
                "spearman_rho": m.spearman_rho,
                "spearman_ci95": list(m.spearman_ci95),
            }

        out[lang] = {
            "all_tiers": _wc_stat(sub_all),
            "tiers_1_to_4_only": _wc_stat(sub_t14),
        }
    return out


def evaluate_subset(
    records: list[BenchmarkRecord],
    scorer: IndicReadScorer,
    langs: list[str],
    n_boot: int = 400,
    compute_length_controls: bool = True,
    mark_length_confounded: bool = False,
) -> dict[str, dict]:
    hrs = HindiReadabilityBaseline()
    sinha = SinhaBaseline()
    struct_bl = StructuralFormulaBaseline()

    results: dict[str, dict] = {}
    for lang in langs:
        sub = [r for r in records if r.language == lang]
        tiers = {r.difficulty_tier for r in sub}
        n_docs = len({(r.language, r.source_doc_id) for r in sub})
        if len(sub) < MIN_EVAL_N or len(tiers) < MIN_EVAL_TIERS:
            results[lang] = {
                "status": "insufficient data",
                "length_confounded": mark_length_confounded,
                "n_passages": len(sub),
                "n_documents": n_docs,
                "tiers": dict(sorted(Counter(r.difficulty_tier for r in sub).items())),
            }
            continue

        m_cal = evaluate_scorer(sub, lambda t, l: scorer.score(t, l).predicted_score, "calibrated", lang, True, n_boot)
        m_sf = evaluate_scorer(sub, lambda t, l: struct_bl.score(t, l).difficulty_score, "structural_formula", lang, False, n_boot)
        m_wc = evaluate_scorer(sub, lambda t, l: extract_features(t, language=l)["word_count"], "word_count_only", lang, False, n_boot)
        m_msl = evaluate_scorer(sub, lambda t, l: extract_features(t, language=l)["avg_sentence_len_words"], "mean_sentence_length", lang, False, n_boot)
        m_sin = evaluate_scorer(sub, lambda t, l: sinha.score(t, l).difficulty_score, "sinha_structural", lang, False, n_boot)
        genre_dict = _genre_only_eval(sub, lang, n_docs, n_boot)

        hrs_dict = (
            evaluate_scorer(sub, lambda t, l: hrs.score(t, l).difficulty_score, "hindi_readability_hgl", lang, False, n_boot).to_dict()
            if lang == "hi"
            else {"scorer_name": "hindi_readability_hgl", "language": lang, "status": "not applicable"}
        )

        entry: dict = {
            "status": "ok",
            "length_confounded": mark_length_confounded,
            "confound_tag": "length-confounded" if mark_length_confounded else "mixed-domain (genre-confounded)",
            "n_passages": m_cal.n_passages,
            "n_documents": m_cal.n_documents,
            "tiers": dict(sorted(Counter(r.difficulty_tier for r in sub).items())),
            "word_count_only": m_wc.to_dict(),
            "mean_sentence_length": m_msl.to_dict(),
            "structural_formula": m_sf.to_dict(),
            "sinha_structural": m_sin.to_dict(),
            "genre_only": genre_dict,
            "hindi_readability_hgl": hrs_dict,
            "calibrated": m_cal.to_dict(),
        }

        if compute_length_controls:
            cal_preds = np.array([scorer.score(r.text, r.language).predicted_score for r in sub], dtype=np.float64)
            wc_rho, wc_ci = partial_spearman_with_ci(
                sub, cal_preds, lambda r, f: [np.log1p(r.word_count), float(r.word_count)], n_boot=n_boot
            )
            asl_awl_rho, asl_awl_ci = partial_spearman_with_ci(
                sub,
                cal_preds,
                lambda r, f: [f["avg_sentence_len_words"], f["avg_word_len_chars"], np.log1p(r.word_count)],
                n_boot=n_boot,
            )
            entry["calibrated_ctrl_word_count"] = {"partial_spearman_rho": wc_rho, "ci95": list(wc_ci)}
            entry["calibrated_ctrl_asl_awl_log_wc"] = {
                "label": "Partial (ctrl ASL, AWL, log word count)",
                "partial_spearman_rho": asl_awl_rho,
                "ci95": list(asl_awl_ci),
            }

        results[lang] = entry
    return results


def evaluate_fixed_windows_t1_4(
    records: list[BenchmarkRecord],
    scorer: IndicReadScorer,
    langs: list[str],
    n_boot: int = 400,
) -> dict[str, dict]:
    t14 = [r for r in records if r.difficulty_tier <= 4]
    sinha = SinhaBaseline()
    struct_bl = StructuralFormulaBaseline()

    results: dict[str, dict] = {}
    for lang in langs:
        win_recs: list[BenchmarkRecord] = []
        for rec in t14:
            if rec.language == lang:
                win_recs.extend(extract_fixed_windows(rec))
        tiers = {r.difficulty_tier for r in win_recs}
        n_docs = len({(r.language, r.source_doc_id) for r in win_recs})
        if len(win_recs) < MIN_EVAL_N or len(tiers) < MIN_EVAL_TIERS:
            results[lang] = {
                "status": "insufficient data",
                "n_windows": len(win_recs),
                "n_documents": n_docs,
                "tiers": dict(sorted(Counter(r.difficulty_tier for r in win_recs).items())),
            }
            continue

        m_cal = evaluate_scorer(win_recs, lambda t, l: scorer.score(t, l).predicted_score, "calibrated", lang, True, n_boot)
        m_sf = evaluate_scorer(win_recs, lambda t, l: struct_bl.score(t, l).difficulty_score, "structural_formula", lang, False, n_boot)
        m_wc = evaluate_scorer(win_recs, lambda t, l: extract_features(t, language=l)["word_count"], "word_count_only", lang, False, n_boot)
        m_msl = evaluate_scorer(win_recs, lambda t, l: extract_features(t, language=l)["avg_sentence_len_words"], "mean_sentence_length", lang, False, n_boot)
        m_sin = evaluate_scorer(win_recs, lambda t, l: sinha.score(t, l).difficulty_score, "sinha_structural", lang, False, n_boot)
        wc_arr = np.array([float(r.word_count) for r in win_recs], dtype=np.float64)
        tier_arr = np.array([float(r.difficulty_tier) for r in win_recs], dtype=np.float64)

        results[lang] = {
            "status": "ok",
            "n_windows": len(win_recs),
            "n_documents": n_docs,
            "window_word_range": [int(wc_arr.min()), int(wc_arr.max())],
            "window_word_median": round(float(np.median(wc_arr)), 1),
            "rho_window_wc_vs_tier": round(spearman_rho(tier_arr, wc_arr), 4),
            "tiers": dict(sorted(Counter(r.difficulty_tier for r in win_recs).items())),
            "word_count_only": m_wc.to_dict(),
            "mean_sentence_length": m_msl.to_dict(),
            "structural_formula": m_sf.to_dict(),
            "sinha_structural": m_sin.to_dict(),
            "calibrated": m_cal.to_dict(),
        }
    return results


def assign_global_parallel_splits(
    records: list[BenchmarkRecord],
    train_ratio: float = 0.60,
    dev_ratio: float = 0.15,
    seed: int = 42,
) -> dict[str, str]:
    groups: dict[str, list[BenchmarkRecord]] = defaultdict(list)
    for r in records:
        gid = r.parallel_group_id if r.parallel_group_id else f"solo:{r.language}:{r.source_doc_id}"
        groups[gid].append(r)

    strata: dict[int, list[str]] = defaultdict(list)
    for gid, items in groups.items():
        primary_tier = Counter(it.difficulty_tier for it in items).most_common(1)[0][0]
        strata[primary_tier].append(gid)

    rng = random.Random(seed)
    gid_to_split: dict[str, str] = {}
    for _tier, gids in sorted(strata.items()):
        ordered = sorted(gids)
        rng.shuffle(ordered)
        n = len(ordered)
        n_test = max(1, round(n * (1.0 - train_ratio - dev_ratio)))
        n_dev = max(1, round(n * dev_ratio)) if n >= 5 else 0
        n_train = max(1, n - n_test - n_dev)
        for i, gid in enumerate(ordered):
            if i < n_train:
                gid_to_split[gid] = "train"
            elif i < n_train + n_dev:
                gid_to_split[gid] = "dev"
            else:
                gid_to_split[gid] = "test"

    return {r.id: gid_to_split[r.parallel_group_id if r.parallel_group_id else f"solo:{r.language}:{r.source_doc_id}"] for r in records}


def run_parallel_grouped_lolo(all_records: list[BenchmarkRecord], n_boot: int = 400) -> dict[str, dict]:
    rec_splits = assign_global_parallel_splits(all_records, seed=42)

    split_pgids: dict[str, set[str]] = defaultdict(set)
    for r in all_records:
        if r.parallel_group_id:
            split_pgids[rec_splits[r.id]].add(r.parallel_group_id)
    assert not (split_pgids["train"] & split_pgids["test"]), "parallel_group_id leaked train<->test!"
    assert not (split_pgids["dev"] & split_pgids["test"]), "parallel_group_id leaked dev<->test!"

    train_pool = [r for r in all_records if rec_splits[r.id] == "train"]
    dev_pool = [r for r in all_records if rec_splits[r.id] == "dev"]
    test_pool = [r for r in all_records if rec_splits[r.id] == "test"]
    struct_bl = StructuralFormulaBaseline()

    lolo_results: dict[str, dict] = {}
    for lang in sorted({r.language for r in all_records}):
        lolo_train = [r for r in train_pool if r.language != lang]
        lolo_dev = [r for r in dev_pool if r.language != lang]
        lolo_test = [r for r in test_pool if r.language == lang]

        tr_pg = {r.parallel_group_id for r in lolo_train + lolo_dev if r.parallel_group_id}
        te_pg = {r.parallel_group_id for r in lolo_test if r.parallel_group_id}
        assert not (tr_pg & te_pg), f"LOLO parallel leak on {lang}: {tr_pg & te_pg}"

        model = IndicReadScorer.fit_corpus(lolo_train, dev_records=lolo_dev)
        tiers_all = {r.difficulty_tier for r in lolo_test}
        n_docs_all = len({(r.language, r.source_doc_id) for r in lolo_test})

        if len(lolo_test) < MIN_EVAL_N or len(tiers_all) < MIN_EVAL_TIERS:
            all_block = {
                "status": "insufficient data",
                "n_passages": len(lolo_test),
                "n_documents": n_docs_all,
                "tiers": dict(sorted(Counter(r.difficulty_tier for r in lolo_test).items())),
            }
            flat_compat = {
                "scorer_name": "lolo_parallel_grouped",
                "language": lang,
                "status": "insufficient data",
                "n_passages": len(lolo_test),
                "n_documents": n_docs_all,
            }
        else:
            m_cal = evaluate_scorer(lolo_test, lambda t, l, s=model: s.score(t, l).predicted_score, "calibrated", lang, True, n_boot)
            m_sf = evaluate_scorer(lolo_test, lambda t, l: struct_bl.score(t, l).difficulty_score, "structural_formula", lang, False, n_boot)
            m_wc = evaluate_scorer(lolo_test, lambda t, l: extract_features(t, language=l)["word_count"], "word_count_only", lang, False, n_boot)
            m_msl = evaluate_scorer(lolo_test, lambda t, l: extract_features(t, language=l)["avg_sentence_len_words"], "mean_sentence_length", lang, False, n_boot)
            genre_all = _genre_only_eval(lolo_test, lang, n_docs_all, n_boot)
            all_block = {
                "status": "ok",
                "n_passages": len(lolo_test),
                "n_documents": n_docs_all,
                "tiers": dict(sorted(Counter(r.difficulty_tier for r in lolo_test).items())),
                "word_count_only": m_wc.to_dict(),
                "mean_sentence_length": m_msl.to_dict(),
                "structural_formula": m_sf.to_dict(),
                "genre_only": genre_all,
                "calibrated": m_cal.to_dict(),
            }
            flat_compat = m_cal.to_dict()

        sw_sub = [r for r in lolo_test if r.difficulty_tier <= 4]
        tiers_sw = {r.difficulty_tier for r in sw_sub}
        n_docs_sw = len({(r.language, r.source_doc_id) for r in sw_sub})
        if len(sw_sub) < MIN_EVAL_N or len(tiers_sw) < MIN_EVAL_TIERS:
            t14_block = {
                "status": "insufficient data",
                "length_confounded": True,
                "n_passages": len(sw_sub),
                "n_documents": n_docs_sw,
                "tiers": dict(sorted(Counter(r.difficulty_tier for r in sw_sub).items())),
            }
        else:
            sw_cal = evaluate_scorer(sw_sub, lambda t, l, s=model: s.score(t, l).predicted_score, "calibrated", lang, True, n_boot)
            sw_sf = evaluate_scorer(sw_sub, lambda t, l: struct_bl.score(t, l).difficulty_score, "structural_formula", lang, False, n_boot)
            sw_wc = evaluate_scorer(sw_sub, lambda t, l: extract_features(t, language=l)["word_count"], "word_count_only", lang, False, n_boot)
            sw_msl = evaluate_scorer(sw_sub, lambda t, l: extract_features(t, language=l)["avg_sentence_len_words"], "mean_sentence_length", lang, False, n_boot)
            t14_block = {
                "status": "ok",
                "length_confounded": True,
                "confound_tag": "length-confounded",
                "n_passages": len(sw_sub),
                "n_documents": n_docs_sw,
                "tiers": dict(sorted(Counter(r.difficulty_tier for r in sw_sub).items())),
                "word_count_only": sw_wc.to_dict(),
                "mean_sentence_length": sw_msl.to_dict(),
                "structural_formula": sw_sf.to_dict(),
                "genre_only": _genre_only_eval(sw_sub, lang, n_docs_sw, n_boot),
                "calibrated": sw_cal.to_dict(),
            }

        lolo_results[lang] = {
            **flat_compat,
            "parallel_overlap_count": len(tr_pg & te_pg),
            "all_tiers": all_block,
            "tiers_1_to_4_only": t14_block,
        }
    return lolo_results


def _sanitize_holdout_entry(entry: dict, is_t14: bool = False) -> dict:
    """Apply Rule 3 + structural_formula rename on preserved fresh_holdout WITHOUT re-evaluating."""
    n = int(entry.get("n_passages", 0))
    tiers = entry.get("tiers", {})
    if entry.get("status") != "ok" or n < MIN_EVAL_N or len(tiers) < MIN_EVAL_TIERS:
        return {
            "status": "insufficient data",
            "length_confounded": is_t14,
            "n_passages": n,
            "n_documents": entry.get("n_documents", 0),
            "tiers": tiers,
        }
    cleaned = dict(entry)
    if is_t14:
        cleaned["length_confounded"] = True
        cleaned["confound_tag"] = "length-confounded"
    g = cleaned.get("genre_only")
    if isinstance(g, dict):
        ci = g.get("spearman_ci95")
        if (
            g.get("status") == "insufficient data"
            or (ci and abs(ci[0] - 0.0) < 1e-6 and abs(ci[1] - 1.0) < 1e-6)
            or len({k for k in tiers if str(k) != "5"}) < 2
        ):
            cleaned["genre_only"] = {"scorer_name": "genre_only", "language": g.get("language"), "status": "insufficient data"}
        elif "5" not in {str(k) for k in tiers}:
            cleaned["genre_only"] = {"scorer_name": "genre_only", "language": g.get("language"), "status": "n/a (single domain)"}
    return cleaned


def main() -> int:
    bench_records = load_corpus([ROOT / "data" / "storyweaver.jsonl", ROOT / "data" / "wikipedia.jsonl"])
    old_test = [r for r in bench_records if r.split == "test"]
    scorer = IndicReadScorer.load()
    langs = sorted({r.language for r in bench_records})

    fixed_win_t1_4 = evaluate_fixed_windows_t1_4(old_test, scorer, langs)
    lolo_grouped = run_parallel_grouped_lolo(bench_records)
    full_wc_confound = _word_count_confound_block(bench_records, langs)
    test_wc_confound = _word_count_confound_block(old_test, langs)
    old_all_tiers = evaluate_subset(old_test, scorer, langs, mark_length_confounded=False)
    old_t1_4 = evaluate_subset(
        [r for r in old_test if r.difficulty_tier <= 4],
        scorer,
        langs,
        mark_length_confounded=True,
    )

    out_json = ROOT / "data" / "validity_report.json"
    prior_holdout = {}
    if out_json.exists():
        prior_data = json.loads(out_json.read_text(encoding="utf-8"))
        raw_fh = prior_data.get("fresh_holdout") or prior_data.get("fresh_holdout_spent") or {}
        if raw_fh:
            prior_holdout = {
                "n_passages": raw_fh.get("n_passages", 0),
                "overlap_docs_with_benchmark": raw_fh.get("overlap_docs_with_benchmark", 0),
                "note": "Preserved from single-use Round 2 evaluation (unmodified weights/corpus; Rule 3 + structural_formula label applied).",
                "all_tiers": {k: _sanitize_holdout_entry(v, is_t14=False) for k, v in raw_fh.get("all_tiers", {}).items()},
                "tiers_1_to_4_only": {k: _sanitize_holdout_entry(v, is_t14=True) for k, v in raw_fh.get("tiers_1_to_4_only", {}).items()},
            }

    payload = {
        "primary_fixed_window_tiers_1_to_4": {
            "window_policy": "disjoint sentence-aligned windows (~60 words, 45-75 words, punctuation preserved)",
            "languages": fixed_win_t1_4,
        },
        "full_passage_word_count_vs_tier": {
            "benchmark_all_splits": full_wc_confound,
            "benchmark_test_split": test_wc_confound,
        },
        "lolo_parallel_grouped": lolo_grouped,
        "old_test_split_unwindowed": {
            "n_passages": len(old_test),
            "warning": "Tiers 1-4 unwindowed full passages are length-confounded; All Tiers includes Tier 5 vs T1-4 genre confound.",
            "all_tiers": old_all_tiers,
            "tiers_1_to_4_only": old_t1_4,
        },
        "fresh_holdout_spent": prior_holdout,
    }
    out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote Round 5 validity report to {out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
