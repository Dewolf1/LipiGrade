"""Compute human inter-rater reliability (QWK, LWK, ordinal Krippendorff's alpha)
and rater-vs-scorer Spearman alignment on completed IndicRead blind rating sheets.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from indicread.baselines import SinhaBaseline, StructuralFormulaBaseline
from indicread.dataset import load_corpus
from indicread.eval import (
    bootstrap_ci,
    pairwise_concordance,
    quadratic_weighted_kappa,
    spearman_rho,
)
from indicread.features import extract_features
from indicread.scorer import IndicReadScorer


def linear_weighted_kappa(
    y_a: np.ndarray, y_b: np.ndarray, min_tier: int = 1, max_tier: int = 5
) -> float:
    """Compute Linear Weighted Kappa across ordinal tiers 1..5."""
    k = max_tier - min_tier + 1
    O = np.zeros((k, k), dtype=np.float64)
    for a, b in zip(y_a, y_b):
        ai = int(max(min_tier, min(max_tier, a))) - min_tier
        bi = int(max(min_tier, min(max_tier, b))) - min_tier
        O[ai, bi] += 1.0
    n = float(len(y_a))
    if n == 0:
        return 0.0
    E = np.outer(O.sum(axis=1), O.sum(axis=0)) / n
    idx = np.arange(k, dtype=np.float64)
    W = np.abs(idx[:, None] - idx[None, :]) / float(k - 1)
    denom = float(np.sum(W * E))
    return float(1.0 - np.sum(W * O) / denom) if denom >= 1e-12 else 0.0


def krippendorff_alpha_ordinal(
    ratings_by_unit: list[list[float]],
    categories: tuple[int, ...] = (1, 2, 3, 4, 5),
) -> float:
    """Compute Krippendorff's ordinal alpha supporting >=2 raters and missing ratings."""
    cat_to_idx = {c: i for i, c in enumerate(categories)}
    k = len(categories)
    o = np.zeros((k, k), dtype=np.float64)
    total_n = 0.0

    for vals in ratings_by_unit:
        clean = [int(round(v)) for v in vals if v is not None and int(round(v)) in cat_to_idx]
        m = len(clean)
        if m < 2:
            continue
        counts = np.zeros(k, dtype=np.float64)
        for v in clean:
            counts[cat_to_idx[v]] += 1.0
        for c in range(k):
            for col in range(k):
                if c == col:
                    o[c, col] += counts[c] * (counts[c] - 1.0) / float(m - 1)
                else:
                    o[c, col] += counts[c] * counts[col] / float(m - 1)
        total_n += float(m)

    if total_n < 2.0:
        return 0.0

    n_c = o.sum(axis=1)
    delta2 = np.zeros((k, k), dtype=np.float64)
    for c in range(k):
        for col in range(k):
            if c == col:
                continue
            lo, hi = min(c, col), max(c, col)
            span_sum = float(np.sum(n_c[lo : hi + 1]))
            diff = span_sum - 0.5 * (n_c[c] + n_c[col])
            delta2[c, col] = diff * diff

    d_o = float(np.sum(o * delta2)) / total_n
    expected = np.outer(n_c, n_c)
    d_e = float(np.sum(expected * delta2)) / (total_n * (total_n - 1.0))
    if d_e <= 1e-12:
        return 1.0 if d_o <= 1e-12 else 0.0
    return float(1.0 - (d_o / d_e))


def _load_sheets(sheet_paths: list[Path]) -> tuple[dict[str, list[tuple[str, int]]], dict[str, str], set[str]]:
    """Parse one or more completed CSV sheets; supports multi-file or `rater_1`/`rater_2` columns."""
    ratings: dict[str, list[tuple[str, int]]] = defaultdict(list)
    texts: dict[str, str] = {}
    overlap_ids: set[str] = set()

    for idx, path in enumerate(sheet_paths):
        with path.open("r", encoding="utf-8") as fh:
            reader = csv.DictReader(fh)
            fieldnames = reader.fieldnames or []
            multi_cols = [c for c in fieldnames if c.startswith("rater_") and c != "rater_id"]
            for row in reader:
                rid = (row.get("id") or "").strip()
                if not rid:
                    continue
                if row.get("text"):
                    texts[rid] = row["text"]
                if str(row.get("is_overlap_30", "")).strip().lower() in {"1", "true", "yes"}:
                    overlap_ids.add(rid)
                if multi_cols:
                    for col in multi_cols:
                        raw = (row.get(col) or "").strip()
                        if raw:
                            val = int(round(float(raw)))
                            if 1 <= val <= 5:
                                ratings[rid].append((col, val))
                else:
                    raw = (row.get("human_tier_1_to_5") or "").strip()
                    rater = (row.get("rater_id") or "").strip() or f"sheet_{idx + 1}_{path.stem}"
                    if raw:
                        val = int(round(float(raw)))
                        if 1 <= val <= 5:
                            ratings[rid].append((rater, val))
    return ratings, texts, overlap_ids


def _format_alignment(y_human: np.ndarray, y_pred: np.ndarray, n_boot: int = 400) -> dict:
    n = len(y_human)
    n_tiers = len({int(round(v)) for v in y_human})
    if n < 20 or n_tiers < 3:
        return {"status": "insufficient data", "n": n, "n_tiers": n_tiers}
    rho = spearman_rho(y_human, y_pred)
    ci = bootstrap_ci(y_human, y_pred, spearman_rho, n_boot=n_boot)
    conc = pairwise_concordance(y_human, y_pred)
    mae = float(np.mean(np.abs(y_pred - y_human)))
    qwk = quadratic_weighted_kappa(np.rint(y_human).astype(int), np.clip(np.rint(y_pred), 1, 5).astype(int))
    return {
        "status": "ok",
        "n": n,
        "n_tiers": n_tiers,
        "spearman_rho": round(rho, 4),
        "spearman_ci95": list(ci),
        "concordance": round(conc, 4),
        "mae": round(mae, 4),
        "qwk": round(qwk, 4),
    }


def evaluate_agreement(
    sheet_paths: list[Path],
    corpus_path: Path | list[Path],
    weights_path: Path | None = None,
) -> dict:
    ratings, texts, overlap_ids = _load_sheets(sheet_paths)
    by_id = {r.id: r for r in load_corpus(corpus_path)}
    base_dir = corpus_path[0].parent if isinstance(corpus_path, (list, tuple)) else corpus_path.parent
    for fname in ("fresh_holdout_storyweaver.jsonl", "fresh_holdout_wikipedia.jsonl", "fresh_holdout.jsonl"):
        fp = base_dir / fname
        if fp.exists():
            for r in load_corpus(fp):
                by_id.setdefault(r.id, r)

    scorer = IndicReadScorer.load(weights_path)
    struct_bl = StructuralFormulaBaseline()
    sinha_bl = SinhaBaseline()

    paired_units: list[list[float]] = []
    overlap_units: list[list[float]] = []
    pair_scores: dict[tuple[str, str], list[tuple[int, int]]] = defaultdict(list)

    for rid, items in sorted(ratings.items()):
        if len(items) >= 2:
            vals = [float(v) for _, v in items]
            paired_units.append(vals)
            if rid in overlap_ids:
                overlap_units.append(vals)
            for i in range(len(items)):
                for j in range(i + 1, len(items)):
                    r1, v1 = items[i]
                    r2, v2 = items[j]
                    if r1 > r2:
                        r1, r2, v1, v2 = r2, r1, v2, v1
                    pair_scores[(r1, r2)].append((v1, v2))

    if not ratings:
        return {
            "status": "unvalidated",
            "rated_items": 0,
            "double_rated_items": 0,
            "overlap_30_rated_items": 0,
            "note": "No human ratings filled in; sheets are unrated blind templates.",
        }

    pairwise_kappa = {}
    for (r1, r2), pairs in sorted(pair_scores.items()):
        ya = np.array([p[0] for p in pairs], dtype=int)
        yb = np.array([p[1] for p in pairs], dtype=int)
        pairwise_kappa[f"{r1}__vs__{r2}"] = {
            "n_shared": len(pairs),
            "qwk": round(quadratic_weighted_kappa(ya, yb), 4),
            "lwk": round(linear_weighted_kappa(ya, yb), 4),
            "exact_agree": round(float(np.mean(ya == yb)), 4),
            "within_1_agree": round(float(np.mean(np.abs(ya - yb) <= 1)), 4),
        }

    # Build human mean vs scorer arrays (score the exact excerpt text in sheet!)
    all_h, all_cal, all_struct, all_wc, all_msl, all_sin, all_proxy = [], [], [], [], [], [], []
    t14_h, t14_cal, t14_struct, t14_wc, t14_msl, t14_sin, t14_proxy = [], [], [], [], [], [], []
    for rid, items in sorted(ratings.items()):
        rec = by_id.get(rid)
        if rec is None:
            continue
        text = texts.get(rid) or rec.text
        h_mean = float(np.mean([v for _, v in items]))
        cal_s = scorer.score(text, rec.language).predicted_score
        struct_s = struct_bl.score(text, rec.language).difficulty_score
        feats = extract_features(text, language=rec.language)
        wc_s = feats["word_count"]
        msl_s = feats["avg_sentence_len_words"]
        sin_s = sinha_bl.score(text, rec.language).difficulty_score
        prx_s = float(rec.difficulty_tier)

        all_h.append(h_mean); all_cal.append(cal_s); all_struct.append(struct_s); all_wc.append(wc_s); all_msl.append(msl_s); all_sin.append(sin_s); all_proxy.append(prx_s)
        if rec.difficulty_tier <= 4:
            t14_h.append(h_mean); t14_cal.append(cal_s); t14_struct.append(struct_s); t14_wc.append(wc_s); t14_msl.append(msl_s); t14_sin.append(sin_s); t14_proxy.append(prx_s)

    return {
        "status": "validated" if len(paired_units) >= 20 else "partially_validated",
        "rated_items": len(ratings),
        "double_rated_items": len(paired_units),
        "overlap_30_rated_items": len(overlap_units),
        "krippendorff_alpha_ordinal_all_paired": round(krippendorff_alpha_ordinal(paired_units), 4) if paired_units else None,
        "krippendorff_alpha_ordinal_overlap_30": round(krippendorff_alpha_ordinal(overlap_units), 4) if overlap_units else None,
        "pairwise_rater_agreement": pairwise_kappa,
        "all_tiers_alignment": {
            "human_vs_indicread": _format_alignment(np.array(all_h), np.array(all_cal)),
            "human_vs_structural_formula": _format_alignment(np.array(all_h), np.array(all_struct)),
            "human_vs_word_count_only": _format_alignment(np.array(all_h), np.array(all_wc)),
            "human_vs_mean_sentence_length": _format_alignment(np.array(all_h), np.array(all_msl)),
            "human_vs_sinha": _format_alignment(np.array(all_h), np.array(all_sin)),
            "human_vs_proxy_tier": _format_alignment(np.array(all_h), np.array(all_proxy)),
        },
        "tiers_1_to_4_alignment": {
            "human_vs_indicread": _format_alignment(np.array(t14_h), np.array(t14_cal)),
            "human_vs_structural_formula": _format_alignment(np.array(t14_h), np.array(t14_struct)),
            "human_vs_word_count_only": _format_alignment(np.array(t14_h), np.array(t14_wc)),
            "human_vs_mean_sentence_length": _format_alignment(np.array(t14_h), np.array(t14_msl)),
            "human_vs_sinha": _format_alignment(np.array(t14_h), np.array(t14_sin)),
            "human_vs_proxy_tier": _format_alignment(np.array(t14_h), np.array(t14_proxy)),
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Compute human agreement & rater-vs-scorer metrics")
    parser.add_argument(
        "--corpus",
        nargs="+",
        default=[str(ROOT / "data" / "storyweaver.jsonl"), str(ROOT / "data" / "wikipedia.jsonl")],
    )
    parser.add_argument("--sheets", nargs="+", required=True, help="One or more completed blind CSV sheets")
    parser.add_argument("--weights", default=None)
    parser.add_argument("--json-out", default=None)
    args = parser.parse_args()

    res = evaluate_agreement(
        [Path(s) for s in args.sheets],
        [Path(c) for c in args.corpus],
        Path(args.weights) if args.weights else None,
    )
    print(json.dumps(res, indent=2, ensure_ascii=False))
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(res, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

