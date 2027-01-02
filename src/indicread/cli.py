"""Command-line interface for IndicRead scoring, corpus auditing, training, and benchmarking."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import random
import shutil
import sys
import tempfile

import numpy as np

from indicread.baselines import HindiReadabilityBaseline, SinhaBaseline, StructuralFormulaBaseline
from indicread.dashboard import render_dashboard_html
from indicread.dataset import DEFAULT_CORPUS_PATHS, audit_corpus_files, load_corpus
from indicread.eval import (
    evaluate_cross_lingual_parallel,
    evaluate_scorer,
    extract_fixed_windows,
    find_disagreements,
    pairwise_concordance,
    quadratic_weighted_kappa,
    spearman_rho,
)
from indicread.features import extract_features
from indicread.scorer import IndicReadScorer
from indicread.scripts import LANGUAGE_NAMES, SUPPORTED_LANGUAGES


def _read_text_arg(text: str | None, file_path: str | None) -> str:
    if text is not None:
        return text
    if file_path is not None:
        return Path(file_path).read_text(encoding="utf-8")
    if not sys.stdin.isatty():
        return sys.stdin.read()
    raise SystemExit("Provide --text, --file, or pipe UTF-8 text on stdin.")


def cmd_score(args: argparse.Namespace) -> int:
    text = _read_text_arg(args.text, args.file)
    scorer = IndicReadScorer.load(args.weights)
    if args.explain:
        explained = scorer.explain(text, language=args.lang)
        result = explained.overall
    else:
        explained = None
        result = scorer.score(text, language=args.lang)

    if args.json:
        payload = {
            "language": result.language,
            "predicted_score": result.predicted_score,
            "predicted_tier": result.predicted_tier,
            "ease_score": result.ease_score,
            "approx_grade_band": result.approx_grade_band,
            "calibrated": result.calibrated,
            "model_scope": result.model_scope,
            "valid": result.valid,
            "warning": result.warning,
            "top_contributions": dict(
                sorted(result.contributions.items(), key=lambda kv: abs(kv[1]), reverse=True)[:6]
            ),
            "features": {k: round(v, 4) for k, v in result.features.items()},
        }
        if explained is not None:
            payload["sentences"] = [
                {
                    "index": s.index,
                    "predicted_score": s.predicted_score,
                    "predicted_tier": s.predicted_tier,
                    "word_count": s.word_count,
                    "conjunct_count": s.conjunct_count,
                    "text": s.text,
                }
                for s in explained.sentences
            ]
            payload["hardest_words"] = [
                {
                    "word": w.word,
                    "syllables": w.syllables,
                    "aksharas": w.aksharas,
                    "conjuncts": w.conjuncts,
                    "chars": w.chars,
                }
                for w in explained.hardest_words
            ]
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        return 0

    if result.warning:
        print(f"WARNING: {result.warning}", file=sys.stderr)
    mode = f"calibrated ({result.model_scope})" if result.calibrated else "heuristic-fallback"
    print(f"Language      : {result.language}")
    print(f"Mode          : {mode}")
    print(f"Tier (1-5)    : {result.predicted_tier} (continuous: {result.predicted_score:.2f})")
    print(f"Ease (0-100)  : {result.ease_score:.1f}")
    print(f"Approx. Band  : {result.approx_grade_band}")
    print("Top drivers   :")
    for name, val in sorted(result.contributions.items(), key=lambda kv: abs(kv[1]), reverse=True)[:5]:
        sign = "+" if val >= 0 else ""
        print(f"  {name:30s} {sign}{val:.3f} (value={result.features[name]:.3f})")

    if explained is not None:
        print("\nSentence breakdown (hardest first):")
        for s in sorted(explained.sentences, key=lambda x: x.predicted_score, reverse=True):
            print(f"  [S{s.index}] tier={s.predicted_tier} ({s.predicted_score:.2f}) | {s.word_count}w, {s.conjunct_count} conj | {s.text}")
        if explained.hardest_words:
            words_str = ", ".join(f"{w.word} ({w.syllables}syl/{w.conjuncts}conj)" for w in explained.hardest_words)
            print(f"\nComplex words : {words_str}")
    return 0


def cmd_features(args: argparse.Namespace) -> int:
    text = _read_text_arg(args.text, args.file)
    feats = extract_features(text, language=args.lang)
    print(json.dumps({k: round(v, 4) for k, v in feats.items()}, indent=2, ensure_ascii=False))
    return 0


class _CorpusError(Exception):
    """A missing corpus input, distinguished from other missing files."""


def _load_corpus_or_exit(paths, *, language=None, split=None):
    try:
        return load_corpus(paths, language=language, split=split)
    except FileNotFoundError as exc:
        raise _CorpusError(str(exc)) from exc


def cmd_audit(args: argparse.Namespace) -> int:
    try:
        report = audit_corpus_files(
            args.corpus,
            min_words=args.min_words,
            min_purity=args.min_purity,
            release=bool(getattr(args, "release", False)),
        )
    except FileNotFoundError as exc:
        raise _CorpusError(str(exc)) from exc
    if args.json:
        payload = {
            "total_records": report.total_records,
            "languages": report.languages,
            "splits": report.splits,
            "licenses": report.licenses,
            "wikipedia_audit": report.wikipedia_audit,
            "errors": report.errors,
            "warnings": report.warnings,
            "passed": report.passed,
        }
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        return 0 if report.passed else 1
    print(f"Total records : {report.total_records}")
    print(f"By language   : {report.languages}")
    print(f"By split      : {report.splits}")
    if report.licenses:
        print(f"By license    : {report.licenses}")
    print(f"Tiers/lang    : {report.tiers_by_language}")
    if report.wikipedia_audit and report.wikipedia_audit.get("total_wikipedia_records", 0) > 0:
        wa = report.wikipedia_audit
        print(
            f"Wikipedia attr: total={wa['total_wikipedia_records']}, "
            f"missing_title={len(wa['missing_title'])}, missing_url={len(wa['missing_url'])}, "
            f"missing_revision_id={len(wa['missing_revision_id'])}, "
            f"missing_page_history_url={len(wa['missing_page_history_url'])}, "
            f"missing_retrieved_at={len(wa['missing_retrieved_at'])}"
        )
    print(f"Errors ({len(report.errors)}), Warnings ({len(report.warnings)})")
    for err in report.errors[:20]:
        print(f"  ERROR: {err}")
    for warn in report.warnings[:10]:
        print(f"  WARN : {warn}")
    return 0 if report.passed else 1


def cmd_train(args: argparse.Namespace) -> int:
    if args.fixed_windows and (
        args.out is None
        or Path(args.out).resolve() == IndicReadScorer.default_weights_path().resolve()
    ):
        print("Fixed-window training requires --out pointing to separate experimental weights.", file=sys.stderr)
        return 1
    train_recs = _load_corpus_or_exit(args.corpus, split="train")
    dev_recs = _load_corpus_or_exit(args.corpus, split="dev")
    if not train_recs:
        raise SystemExit("No training records found in corpus.")
    if args.fixed_windows:
        train_docs = {(r.language, r.source_doc_id) for r in train_recs}
        dev_docs = {(r.language, r.source_doc_id) for r in dev_recs}
        if train_docs & dev_docs:
            print("Fixed-window training requires disjoint train/dev source documents.", file=sys.stderr)
            return 1
        # Window records retain their source documents for the existing grouped CV.
        train_recs = [w for r in train_recs for w in extract_fixed_windows(r)
                      if 45 <= w.word_count <= 75]
        dev_recs = [w for r in dev_recs for w in extract_fixed_windows(r)
                    if 45 <= w.word_count <= 75]
        if not train_recs:
            print("No eligible fixed training windows found in corpus.", file=sys.stderr)
            return 1
    scorer = IndicReadScorer.fit_corpus(train_recs, dev_records=dev_recs)
    corpus_meta = ", ".join(str(p) for p in args.corpus) if isinstance(args.corpus, (list, tuple)) else str(args.corpus)
    metadata = {"corpus": corpus_meta, "train_records": len(train_recs), "dev_records": len(dev_recs)}
    if args.fixed_windows:
        metadata["fixed_windows"] = True
    saved_path = scorer.save(args.out, metadata=metadata)
    print(f"Saved calibrated models for {sorted(scorer.models)} to {saved_path}")
    for lang, params in sorted(scorer.models.items()):
        print(f"  {lang}: n_train={params.train_size}, alpha={params.alpha}, intercept={params.intercept}")
    return 0


def cmd_eval(args: argparse.Namespace) -> int:
    records = _load_corpus_or_exit(args.corpus, split=args.split)
    if not records:
        raise SystemExit(f"No records found for split={args.split!r}")
    scorer = IndicReadScorer.load(args.weights)
    baselines = [
        ("indicread_calibrated", lambda t, l: scorer.score(t, l).predicted_score, True),
        ("hindi_readability_hgl", lambda t, l: HindiReadabilityBaseline().score(t, l).difficulty_score, False),
        ("sinha_structural", lambda t, l: SinhaBaseline().score(t, l).difficulty_score, False),
        ("structural_formula", lambda t, l: StructuralFormulaBaseline().score(t, l).difficulty_score, False),
    ]

    langs = [args.lang] if args.lang else sorted({r.language for r in records})
    all_results: list[dict] = []
    for lang in langs:
        print(f"\n=== Language: {lang} (split={args.split}) ===")
        print(f"{'Scorer':24s} {'N':>5s} {'Docs':>5s} {'Spearman':>9s} {'95% CI':>17s} {'Conc.':>7s} {'MAE':>6s} {'QWK':>6s}")
        for name, fn, tier_err in baselines:
            if name == "hindi_readability_hgl" and lang != "hi":
                all_results.append({
                    "scorer_name": name,
                    "language": lang,
                    "status": "not applicable",
                })
                print(f"{name:24s} {'not applicable':>5s}")
                continue
            metrics = evaluate_scorer(records, fn, scorer_name=name, language=lang, compute_tier_errors=tier_err)
            all_results.append(metrics.to_dict())
            ci_str = f"[{metrics.spearman_ci95[0]:.3f}, {metrics.spearman_ci95[1]:.3f}]"
            mae_str = f"{metrics.mae:.3f}" if metrics.mae is not None else "  n/a"
            qwk_str = f"{metrics.qwk:.3f}" if metrics.qwk is not None else "  n/a"
            print(
                f"{name:24s} {metrics.n_passages:5d} {metrics.n_documents:5d} "
                f"{metrics.spearman_rho:9.3f} {ci_str:>17s} {metrics.pairwise_concordance:7.3f} {mae_str:>6s} {qwk_str:>6s}"
            )
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(all_results, indent=2), encoding="utf-8")
    return 0


def cmd_inspect_errors(args: argparse.Namespace) -> int:
    records = _load_corpus_or_exit(args.corpus, language=args.lang, split=args.split)
    if args.tiers_1_to_4:
        records = [r for r in records if 1 <= r.difficulty_tier <= 4]
    if args.domain:
        records = [r for r in records if r.domain in args.domain]
    if args.fixed_windows:
        records = [w for r in records for w in extract_fixed_windows(r)]
    scorer = IndicReadScorer.load(args.weights)
    rows = find_disagreements(records, lambda t, l: scorer.score(t, l).predicted_score, limit=args.limit)
    for idx, row in enumerate(rows, start=1):
        print(
            f"[{idx}] {row['id']} | tier={row['difficulty_tier']} vs pred={row['predicted_score']} "
            f"(err={row['signed_error']:+.2f}) | {row['source_title']} ({row['raw_source_level']})"
        )
        print(f"    {row['text_preview']}")
    return 0


def cmd_export_blind_sheet(args: argparse.Namespace) -> int:
    """Export a stratified randomized blind CSV worksheet (hiding proxy tiers) for human verification."""
    records = _load_corpus_or_exit(args.corpus, language=args.lang, split=args.split)
    if not records:
        raise SystemExit("No matching records to export.")
    rng = random.Random(args.seed)
    by_tier: dict[int, list] = {}
    for rec in records:
        by_tier.setdefault(rec.difficulty_tier, []).append(rec)
    for items in by_tier.values():
        rng.shuffle(items)

    # Round-robin across tiers so every tier is fairly represented
    sampled = []
    idx = 0
    while len(sampled) < args.limit:
        added = False
        for tier in sorted(by_tier):
            if idx < len(by_tier[tier]):
                sampled.append(by_tier[tier][idx])
                added = True
                if len(sampled) >= args.limit:
                    break
        if not added:
            break
        idx += 1
    rng.shuffle(sampled)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["id", "language", "word_count", "text", "human_tier_1_to_5", "notes"])
        for rec in sampled:
            writer.writerow([rec.id, rec.language, rec.word_count, rec.text, "", ""])
    print(f"Wrote {len(sampled)} stratified blind passages for human review to {out_path}")
    return 0


def cmd_audit_human_sheet(args: argparse.Namespace) -> int:
    """Evaluate single- or multi-rater human ratings in blind CSV sheet(s)."""
    from indicread.agreement import _evaluate_agreement_from_records, load_rating_sheets

    corpus_recs = _load_corpus_or_exit(args.corpus)
    by_id = {r.id: r for r in corpus_recs}
    sheet_paths = [Path(s) for s in args.sheet]
    weights_path = Path(args.weights) if args.weights else None
    report = _evaluate_agreement_from_records(
        sheet_paths,
        corpus_recs,
        weights_path=weights_path,
    )

    if args.json_out:
        out_path = Path(args.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps(report, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

    ratings, texts, _ = load_rating_sheets(sheet_paths)
    if report["status"] == "unvalidated":
        if args.json_out:
            print("Status: unvalidated (no human ratings populated).")
            return 0
        raise SystemExit(
            "Need at least 3 rated rows with `human_tier_1_to_5` populated."
        )

    human_vals: list[float] = []
    proxy_vals: list[float] = []
    model_vals: list[float] = []
    baseline_vals: list[float] = []
    rows_matched: list[tuple[str, float, int, float, str]] = []

    scorer = IndicReadScorer.load(args.weights)
    baseline = HindiReadabilityBaseline()
    for rid, items in sorted(ratings.items()):
        rec = by_id.get(rid)
        if rec is None:
            continue
        text = texts.get(rid) or rec.text
        h = float(np.mean([v for _, v in items]))
        m = scorer.score(text, language=rec.language).predicted_score
        b = baseline.score(text, language=rec.language).difficulty_score
        human_vals.append(h)
        proxy_vals.append(float(rec.difficulty_tier))
        model_vals.append(m)
        baseline_vals.append(b)
        rows_matched.append((rec.id, h, rec.difficulty_tier, m, text[:140]))

    if len(human_vals) < 3 and report["double_rated_items"] == 0 and not args.json_out:
        raise SystemExit(
            "Need at least 3 rated rows with `human_tier_1_to_5` populated."
        )

    if human_vals:
        yh = np.array(human_vals, dtype=np.float64)
        yp = np.array(proxy_vals, dtype=np.float64)
        ym = np.array(model_vals, dtype=np.float64)
        yb = np.array(baseline_vals, dtype=np.float64)

        print(f"Rated passages: {len(yh)}")
        print(
            f"Human vs. Proxy Label   : rho={spearman_rho(yh, yp):.3f}, "
            f"conc={pairwise_concordance(yh, yp):.3f}, "
            f"QWK={quadratic_weighted_kappa(np.rint(yh).astype(int), yp.astype(int)):.3f}"
        )
        print(
            f"Human vs. IndicRead     : rho={spearman_rho(yh, ym):.3f}, "
            f"conc={pairwise_concordance(yh, ym):.3f}, "
            f"QWK={quadratic_weighted_kappa(np.rint(yh).astype(int), np.clip(np.rint(ym), 1, 5).astype(int)):.3f}"
        )
        print(
            f"Human vs. HRS/HGL       : rho={spearman_rho(yh, yb):.3f}, "
            f"conc={pairwise_concordance(yh, yb):.3f}"
        )
        rows_matched.sort(key=lambda x: abs(x[1] - x[2]), reverse=True)
        print("\nLargest human-vs-proxy disagreements:")
        for rid, h, p, m, preview in rows_matched[:5]:
            print(f"  {rid}: human={h:.1f}, proxy={p}, model={m:.2f} | {preview}")

    if report["double_rated_items"] > 0:
        print(
            f"\nInter-rater reliability ({report['status']}): "
            f"double_rated={report['double_rated_items']}, "
            f"overlap_30={report['overlap_30_rated_items']}, "
            f"Krippendorff alpha (all paired)="
            f"{report['krippendorff_alpha_ordinal_all_paired']}, "
            f"overlap_30={report['krippendorff_alpha_ordinal_overlap_30']}"
        )
        for pair_key, stats in report["pairwise_rater_agreement"].items():
            print(
                f"  {pair_key}: n={stats['n_shared']}, "
                f"QWK={stats['qwk']:.3f}, LWK={stats['lwk']:.3f}"
            )
    return 0


def cmd_report(args: argparse.Namespace) -> int:
    """Generate a Markdown benchmark summary report from an audited corpus and calibrated weights."""
    all_recs = _load_corpus_or_exit(args.corpus)
    test_recs = [r for r in all_recs if r.split == "test"]
    scorer = IndicReadScorer.load(args.weights)
    baselines = [
        ("indicread_calibrated", lambda t, l: scorer.score(t, l).predicted_score, True),
        ("hindi_readability_hgl", lambda t, l: HindiReadabilityBaseline().score(t, l).difficulty_score, False),
        ("sinha_structural", lambda t, l: SinhaBaseline().score(t, l).difficulty_score, False),
        ("structural_formula", lambda t, l: StructuralFormulaBaseline().score(t, l).difficulty_score, False),
    ]
    win_baselines = [
        ("word_count_only", lambda t, l: extract_features(t, language=l)["word_count"]),
        ("mean_sentence_length", lambda t, l: extract_features(t, language=l)["avg_sentence_len_words"]),
        ("structural_formula", lambda t, l: StructuralFormulaBaseline().score(t, l).difficulty_score),
        ("sinha_structural", lambda t, l: SinhaBaseline().score(t, l).difficulty_score),
        ("indicread_calibrated", lambda t, l: scorer.score(t, l).predicted_score),
    ]

    lines: list[str] = [
        "# IndicRead Benchmark Evaluation Report",
        "",
        f"Total audited passages: **{len(all_recs)}** (`test` split: **{len(test_recs)}**). All languages are **`unvalidated`** against human ratings.",
        "",
        "## Corpus & Full-Passage Word Count Confound",
        "",
        "| Language | Code | Passages (Docs) | Tiers Present | Full T1–4 `rho(word_count, tier)` | Test T1–4 `rho(word_count, tier)` | Unwindowed T1–4 Tag |",
        "| --- | --- | ---: | --- | ---: | ---: | --- |",
    ]
    for lang in sorted({r.language for r in all_recs}):
        sub = [r for r in all_recs if r.language == lang]
        docs = len({r.source_doc_id for r in sub})
        tiers = sorted({r.difficulty_tier for r in sub})
        full_t14 = [r for r in sub if r.difficulty_tier <= 4]
        test_t14 = [r for r in test_recs if r.language == lang and r.difficulty_tier <= 4]
        full_wc_rho = (
            f"{spearman_rho(np.array([r.difficulty_tier for r in full_t14], float), np.array([r.word_count for r in full_t14], float)):.3f}"
            if len(full_t14) >= 20 and len({r.difficulty_tier for r in full_t14}) >= 3
            else "insufficient data"
        )
        test_wc_rho = (
            f"{spearman_rho(np.array([r.difficulty_tier for r in test_t14], float), np.array([r.word_count for r in test_t14], float)):.3f}"
            if len(test_t14) >= 20 and len({r.difficulty_tier for r in test_t14}) >= 3
            else "insufficient data"
        )
        lines.append(
            f"| {LANGUAGE_NAMES.get(lang, lang)} | `{lang}` | {len(sub)} ({docs}) | {', '.join(map(str, tiers))} | {full_wc_rho} | {test_wc_rho} | length-confounded |"
        )

    lines.extend([
        "",
        "## Primary Table: Length-Controlled Fixed-Window Evaluation (Tiers 1–4 Only, ~60w)",
        "",
        "| Language | Windows (Docs) | Scorer | Spearman rho (95% CI) | Concordance |",
        "| --- | ---: | --- | --- | ---: |",
    ])
    for lang in sorted({r.language for r in test_recs}):
        win_recs = [w for r in test_recs if r.language == lang and r.difficulty_tier <= 4 for w in extract_fixed_windows(r)]
        n_docs_w = len({(r.language, r.source_doc_id) for r in win_recs})
        if len(win_recs) < 20 or len({r.difficulty_tier for r in win_recs}) < 3:
            lines.append(f"| **{LANGUAGE_NAMES.get(lang, lang)} (`{lang}`)** | {len(win_recs)} ({n_docs_w}) | `all` | insufficient data | — |")
            continue
        for idx, (name, fn) in enumerate(win_baselines):
            lang_cell = f"**{LANGUAGE_NAMES.get(lang, lang)} (`{lang}`)**" if idx == 0 else ""
            n_cell = f"{len(win_recs)} ({n_docs_w})" if idx == 0 else ""
            m = evaluate_scorer(win_recs, fn, scorer_name=name, language=lang, compute_tier_errors=False)
            ci = f"[{m.spearman_ci95[0]:.3f}, {m.spearman_ci95[1]:.3f}]"
            lines.append(f"| {lang_cell} | {n_cell} | `{name}` | {m.spearman_rho:.3f} {ci} | {m.pairwise_concordance:.3f} |")

    lines.extend([
        "",
        "## Secondary (Unwindowed) Test Split: All Tiers & Tiers 1–4 Only (length-confounded)",
        "",
        "| Language | N (Docs) | Scorer | All Tiers rho (95% CI) | T1–4 Only (length-confounded) rho (95% CI) | QWK |",
        "| --- | ---: | --- | --- | --- | ---: |",
    ])
    for lang in sorted({r.language for r in test_recs}):
        sub_lang = [r for r in test_recs if r.language == lang]
        n_docs_lang = len({(r.language, r.source_doc_id) for r in sub_lang})
        n_tiers_lang = len({r.difficulty_tier for r in sub_lang})
        if len(sub_lang) < 20 or n_tiers_lang < 3:
            lines.append(
                f"| **{LANGUAGE_NAMES.get(lang, lang)} (`{lang}`)** | {len(sub_lang)} ({n_docs_lang}) | `all` | insufficient data | insufficient data | — |"
            )
            continue
        sub_t14 = [r for r in sub_lang if r.difficulty_tier <= 4]
        t14_ok = len(sub_t14) >= 20 and len({r.difficulty_tier for r in sub_t14}) >= 3
        for idx, (name, fn, tier_err) in enumerate(baselines):
            lang_cell = f"**{LANGUAGE_NAMES.get(lang, lang)} (`{lang}`)**" if idx == 0 else ""
            if name == "hindi_readability_hgl" and lang != "hi":
                lines.append(f"| {lang_cell} |  | `{name}` | not applicable | not applicable | — |")
                continue
            m = evaluate_scorer(sub_lang, fn, scorer_name=name, language=lang, compute_tier_errors=tier_err)
            ci = f"[{m.spearman_ci95[0]:.3f}, {m.spearman_ci95[1]:.3f}]"
            if t14_ok:
                m14 = evaluate_scorer(sub_t14, fn, scorer_name=name, language=lang, compute_tier_errors=False)
                t14_cell = f"{m14.spearman_rho:.3f} [{m14.spearman_ci95[0]:.3f}, {m14.spearman_ci95[1]:.3f}]"
            else:
                t14_cell = "insufficient data"
            qwk = f"{m.qwk:.3f}" if m.qwk is not None else "—"
            n_cell = f"{m.n_passages} ({m.n_documents})" if idx == 0 else ""
            lines.append(f"| {lang_cell} | {n_cell} | `{name}` | {m.spearman_rho:.3f} {ci} | {t14_cell} | {qwk} |")

    out_path = Path(args.out)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote Markdown benchmark report to {out_path}")
    return 0


def cmd_compare(args: argparse.Namespace) -> int:
    """Compare readability scores and structural drivers between two passages A and B."""
    text_a = args.text_a if args.text_a is not None else Path(args.file_a).read_text(encoding="utf-8")
    text_b = args.text_b if args.text_b is not None else Path(args.file_b).read_text(encoding="utf-8")
    scorer = IndicReadScorer.load(args.weights)
    ra = scorer.score(text_a, language=args.lang)
    rb = scorer.score(text_b, language=args.lang)
    delta = rb.predicted_score - ra.predicted_score
    ease_delta = rb.ease_score - ra.ease_score
    diffs = sorted(
        ((k, rb.contributions[k] - ra.contributions[k]) for k in ra.contributions if k in rb.contributions),
        key=lambda kv: abs(kv[1]),
        reverse=True,
    )[:5]
    if args.json:
        def passage(result):
            return {
                "predicted_score": result.predicted_score,
                "predicted_tier": result.predicted_tier,
                "ease_score": result.ease_score,
                "word_count": int(result.features["word_count"]),
            }

        payload = {
            "passage_a": passage(ra),
            "passage_b": passage(rb),
            "delta": {"score": delta, "ease": ease_delta},
            "top_drivers": [
                {
                    "feature": k,
                    "contribution_delta": dv,
                    "value_a": ra.features[k],
                    "value_b": rb.features[k],
                }
                for k, dv in diffs
            ],
        }
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        return 0
    print(f"Language : {args.lang}")
    print(f"Passage A: tier={ra.predicted_tier} ({ra.predicted_score:.2f}), ease={ra.ease_score:.1f}, words={int(ra.features['word_count'])}")
    print(f"Passage B: tier={rb.predicted_tier} ({rb.predicted_score:.2f}), ease={rb.ease_score:.1f}, words={int(rb.features['word_count'])}")
    print(f"Delta B-A: score={delta:+.2f}, ease={ease_delta:+.1f}")
    print("Top drivers of difference (B vs A):")
    for k, dv in diffs:
        print(f"  {k:30s} {dv:+.3f} (A={ra.features[k]:.3f} -> B={rb.features[k]:.3f})")
    return 0


def cmd_batch(args: argparse.Namespace) -> int:
    """Batch-score a JSONL or line-delimited UTF-8 text file."""
    scorer = IndicReadScorer.load(args.weights)
    in_path = Path(args.input)
    out_path = Path(args.out)
    scores: list[float] = []
    tiers: dict[int, int] = {}

    # Stage results on disk so a bad input row cannot truncate an existing
    # destination, without keeping the entire batch in memory.
    with tempfile.TemporaryFile(mode="w+", encoding="utf-8") as staged:
        try:
            with in_path.open("r", encoding="utf-8") as fin:
                for idx, raw_line in enumerate(fin, start=1):
                    stripped = raw_line.strip()
                    if not stripped:
                        continue
                    if in_path.suffix.lower() == ".jsonl":
                        try:
                            obj = json.loads(stripped)
                        except json.JSONDecodeError as exc:
                            print(f"Batch input line {idx}: invalid JSON ({exc.msg})", file=sys.stderr)
                            return 1
                        if not isinstance(obj, dict):
                            print(f"Batch input line {idx}: expected a JSON object", file=sys.stderr)
                            return 1
                        if args.text_field not in obj:
                            print(f"Batch input line {idx}: missing text field {args.text_field!r}", file=sys.stderr)
                            return 1
                        txt = obj[args.text_field]
                        if not isinstance(txt, str) or not txt.strip():
                            print(f"Batch input line {idx}: text field {args.text_field!r} must be a non-empty string",
                                  file=sys.stderr)
                            return 1
                        lang = obj.get("language")
                        if lang is None or lang == "":
                            lang = args.lang
                        if not isinstance(lang, str) or lang not in SUPPORTED_LANGUAGES:
                            print(f"Batch input line {idx}: unsupported language {lang!r}", file=sys.stderr)
                            return 1
                    else:
                        obj = {"line": idx, "text": stripped}
                        txt = stripped
                        lang = args.lang
                    res = scorer.score(txt, language=lang)
                    obj["indicread_score"] = res.predicted_score
                    obj["indicread_tier"] = res.predicted_tier
                    obj["indicread_ease"] = res.ease_score
                    staged.write(json.dumps(obj, ensure_ascii=False) + "\n")
                    scores.append(res.predicted_score)
                    tiers[res.predicted_tier] = tiers.get(res.predicted_tier, 0) + 1
        except (OSError, UnicodeError) as exc:
            print(f"Batch input error: {exc}", file=sys.stderr)
            return 1

        if not scores:
            print(f"Batch input {in_path}: no passages found", file=sys.stderr)
            return 1

        staged.seek(0)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", encoding="utf-8") as fout:
            shutil.copyfileobj(staged, fout)

    mean_s = float(np.mean(scores)) if scores else 0.0
    print(f"Scored {len(scores)} passages -> {out_path} (mean_score={mean_s:.3f}, tiers={dict(sorted(tiers.items()))})")
    return 0


def cmd_cross_lingual(args: argparse.Namespace) -> int:
    """Evaluate score consistency across parallel stories and Wikipedia topics."""
    records = _load_corpus_or_exit(args.corpus)
    scorer = IndicReadScorer.load(args.weights)
    res = evaluate_cross_lingual_parallel(
        records,
        lambda t, l: scorer.score(t, l).predicted_score,
        min_langs=args.min_langs,
    )
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0


def cmd_dashboard(args: argparse.Namespace) -> int:
    """Generate a standalone interactive HTML dashboard from corpus + calibration report."""
    records = _load_corpus_or_exit(args.corpus)
    report = json.loads(Path(args.report_json).read_text(encoding="utf-8"))
    out = render_dashboard_html(report, records, args.out)
    print(f"Wrote interactive HTML dashboard to {out}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="indicread", description="IndicRead readability benchmark and scorer")
    sub = parser.add_subparsers(dest="command", required=True)

    p_score = sub.add_parser("score", help="Score a passage")
    p_score.add_argument("--lang", required=True, choices=sorted(SUPPORTED_LANGUAGES))
    p_score.add_argument("--text", default=None)
    p_score.add_argument("--file", default=None)
    p_score.add_argument("--weights", default=None)
    p_score.add_argument("--explain", action="store_true", help="Include sentence breakdown and complex words")
    p_score.add_argument("--json", action="store_true")
    p_score.set_defaults(func=cmd_score)

    p_feats = sub.add_parser("features", help="Extract raw script-native features")
    p_feats.add_argument("--lang", required=True, choices=sorted(SUPPORTED_LANGUAGES))
    p_feats.add_argument("--text", default=None)
    p_feats.add_argument("--file", default=None)
    p_feats.set_defaults(func=cmd_features)

    default_corpora = [str(p) for p in DEFAULT_CORPUS_PATHS]
    p_audit = sub.add_parser("audit", help="Audit corpus schema, licensing, and split leakage")
    p_audit.add_argument("--corpus", nargs="+", default=default_corpora)
    p_audit.add_argument("--min-words", type=int, default=12)
    p_audit.add_argument("--min-purity", type=float, default=0.80)
    p_audit.add_argument("--release", action="store_true", help="Strict release gate: missing attribution/revision metadata fails as errors")
    p_audit.add_argument("--json", action="store_true", help="Print the audit report as JSON")
    p_audit.set_defaults(func=cmd_audit)

    p_train = sub.add_parser("train", help="Fit calibrated per-language ridge models on train/dev splits")
    p_train.add_argument("--corpus", nargs="+", default=default_corpora)
    p_train.add_argument("--out", default=None)
    p_train.add_argument("--fixed-windows", action="store_true", help="Fit experimental weights on 45–75-word sentence-aligned windows (requires separate --out)")
    p_train.set_defaults(func=cmd_train)

    p_eval = sub.add_parser("eval", help="Evaluate calibrated scorer and baselines on a split")
    p_eval.add_argument("--corpus", nargs="+", default=default_corpora)
    p_eval.add_argument("--split", default="test")
    p_eval.add_argument("--lang", default=None, choices=sorted(SUPPORTED_LANGUAGES))
    p_eval.add_argument("--weights", default=None)
    p_eval.add_argument("--json-out", default=None)
    p_eval.set_defaults(func=cmd_eval)

    p_err = sub.add_parser("inspect-errors", help="Inspect largest proxy-vs-prediction disagreements")
    p_err.add_argument("--corpus", nargs="+", default=default_corpora)
    p_err.add_argument("--lang", required=True, choices=sorted(SUPPORTED_LANGUAGES))
    p_err.add_argument("--split", default="test")
    p_err.add_argument("--weights", default=None)
    p_err.add_argument("--limit", type=int, default=10)
    p_err.add_argument("--tiers-1-to-4", action="store_true", help="Exclude Tier 5 prose")
    p_err.add_argument("--domain", action="append", help="Filter by exact corpus domain (repeat to allow multiple domains)")
    p_err.add_argument("--fixed-windows", action="store_true", help="Inspect sentence-aligned ~60-word windows instead of full passages")
    p_err.set_defaults(func=cmd_inspect_errors)

    p_blind = sub.add_parser("export-blind-sheet", help="Export stratified blind CSV for human verification")
    p_blind.add_argument("--corpus", nargs="+", default=default_corpora)
    p_blind.add_argument("--lang", required=True, choices=sorted(SUPPORTED_LANGUAGES))
    p_blind.add_argument("--split", default="test")
    p_blind.add_argument("--limit", type=int, default=40)
    p_blind.add_argument("--seed", type=int, default=42)
    p_blind.add_argument("--out", required=True)
    p_blind.set_defaults(func=cmd_export_blind_sheet)

    p_human = sub.add_parser(
        "audit-human-sheet",
        help="Score single- or multi-rater completed human-rating CSV sheet(s)",
    )
    p_human.add_argument("--corpus", nargs="+", default=default_corpora)
    p_human.add_argument("--sheet", nargs="+", required=True)
    p_human.add_argument("--weights", default=None)
    p_human.add_argument("--json-out", default=None)
    p_human.set_defaults(func=cmd_audit_human_sheet)

    p_report = sub.add_parser("report", help="Write a Markdown benchmark evaluation report")
    p_report.add_argument("--corpus", nargs="+", default=default_corpora)
    p_report.add_argument("--weights", default=None)
    p_report.add_argument("--out", default="BENCHMARK_REPORT.md")
    p_report.set_defaults(func=cmd_report)

    p_cmp = sub.add_parser("compare", help="Compare readability between two passages")
    p_cmp.add_argument("--lang", required=True, choices=sorted(SUPPORTED_LANGUAGES))
    p_cmp.add_argument("--text-a", default=None)
    p_cmp.add_argument("--text-b", default=None)
    p_cmp.add_argument("--file-a", default=None)
    p_cmp.add_argument("--file-b", default=None)
    p_cmp.add_argument("--weights", default=None)
    p_cmp.add_argument("--json", action="store_true", help="Print the passage comparison as JSON")
    p_cmp.set_defaults(func=cmd_compare)

    p_batch = sub.add_parser("batch", help="Batch-score a JSONL or UTF-8 line-delimited text file")
    p_batch.add_argument("--lang", default="hi", choices=sorted(SUPPORTED_LANGUAGES))
    p_batch.add_argument("--input", required=True)
    p_batch.add_argument("--out", required=True)
    p_batch.add_argument("--text-field", default="text")
    p_batch.add_argument("--weights", default=None)
    p_batch.set_defaults(func=cmd_batch)

    p_xl = sub.add_parser("cross-lingual", help="Evaluate parallel cross-lingual score consistency")
    p_xl.add_argument("--corpus", nargs="+", default=default_corpora)
    p_xl.add_argument("--weights", default=None)
    p_xl.add_argument("--min-langs", type=int, default=3)
    p_xl.set_defaults(func=cmd_cross_lingual)

    p_dash = sub.add_parser("dashboard", help="Build standalone interactive HTML dashboard")
    p_dash.add_argument("--corpus", nargs="+", default=default_corpora)
    p_dash.add_argument("--report-json", default="data/calibration_report.json")
    p_dash.add_argument("--out", default="BENCHMARK_DASHBOARD.html")
    p_dash.set_defaults(func=cmd_dashboard)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except _CorpusError as exc:
        print(
            f"Corpus error: data not bundled ({exc}); download the split dataset files "
            "(data/storyweaver.jsonl [CC BY 4.0] and data/wikipedia.jsonl [CC BY-SA 4.0]) "
            "from https://github.com/Dewolf1/LipiGrade and pass `--corpus <path>...`.",
            file=sys.stderr,
        )
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

