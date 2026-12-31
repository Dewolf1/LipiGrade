"""Evaluation metrics, bootstrap confidence intervals, and disagreement inspection."""

from __future__ import annotations

from dataclasses import dataclass, replace
import re
from typing import Callable, Hashable, Iterable, Sequence

import numpy as np

from indicread.dataset import BenchmarkRecord
from indicread.scripts import _SENTENCE_SPLIT_RE, SUPPORTED_LANGUAGES, normalize_text, tokenize_words



def split_sentences_preserve(text: str) -> list[str]:
    """Split text into sentences while retaining trailing sentence delimiters."""
    norm = normalize_text(text)
    out: list[str] = []
    start = 0
    spans = [m.end() for m in _SENTENCE_SPLIT_RE.finditer(norm)] + [len(norm)]
    for end in spans:
        sent = norm[start:end].strip()
        start = end
        if sent and any(ch.isalpha() for ch in sent):
            out.append(sent)
    return out


def extract_fixed_windows(
    rec: BenchmarkRecord,
    target_words: int = 60,
    min_words: int = 45,
    max_words: int = 75,
) -> list[BenchmarkRecord]:
    """Slice a passage into disjoint sentence-aligned windows within the word bounds.

    Prefer windows near target_words. Drop sentences longer than max_words
    and incomplete windows that cannot be extended without exceeding it.
    """
    spec = SUPPORTED_LANGUAGES[rec.language]
    sents = split_sentences_preserve(rec.text)
    if not sents:
        return []

    wins: list[tuple[str, int]] = []
    cur: list[str] = []
    cw = 0
    for s in sents:
        w = len(tokenize_words(s, spec))
        if cur and (
            cw + w > max_words
            or (cw >= min_words and abs(cw - target_words) <= abs(cw + w - target_words))
        ):
            if min_words <= cw <= max_words:
                wins.append((" ".join(cur), cw))
            cur = []
            cw = 0
        if w > max_words:
            continue
        cur.append(s)
        cw += w
    if cur and min_words <= cw <= max_words:
        wins.append((" ".join(cur), cw))

    return [
        replace(rec, id=f"{rec.id}#w{idx}", text=wtxt, word_count=wc)
        for idx, (wtxt, wc) in enumerate(wins)
    ]


def _rank_with_ties(values: np.ndarray) -> np.ndarray:
    """Compute average ranks (1-based) handling ties identically to standard Spearman rho."""
    n = len(values)
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and values[order[j + 1]] == values[order[i]]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg_rank
        i = j + 1
    return ranks


def pearson_r(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    if len(y_true) < 2:
        return 0.0
    yt = y_true - y_true.mean()
    yp = y_pred - y_pred.mean()
    denom = float(np.sqrt(np.sum(yt ** 2) * np.sum(yp ** 2)))
    return float(np.sum(yt * yp) / denom) if denom > 1e-12 else 0.0


def spearman_rho(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    if len(y_true) < 2:
        return 0.0
    return pearson_r(_rank_with_ties(y_true), _rank_with_ties(y_pred))


def pairwise_concordance(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Fraction of pairs (i, j) with y_true[i] < y_true[j] where y_pred[i] < y_pred[j] (+0.5 on ties)."""
    n = len(y_true)
    wins = 0.0
    total = 0
    for i in range(n):
        for j in range(i + 1, n):
            if y_true[i] == y_true[j]:
                continue
            total += 1
            ti, tj = y_true[i], y_true[j]
            pi, pj = y_pred[i], y_pred[j]
            if (ti < tj and pi < pj) or (ti > tj and pi > pj):
                wins += 1.0
            elif pi == pj:
                wins += 0.5
    return wins / total if total > 0 else 0.0


def quadratic_weighted_kappa(y_true_int: np.ndarray, y_pred_int: np.ndarray, min_tier: int = 1, max_tier: int = 5) -> float:
    """Compute Quadratic Weighted Kappa across ordinal tiers 1..5."""
    k = max_tier - min_tier + 1
    O = np.zeros((k, k), dtype=np.float64)
    for t, p in zip(y_true_int, y_pred_int):
        ti = int(max(min_tier, min(max_tier, t))) - min_tier
        pi = int(max(min_tier, min(max_tier, p))) - min_tier
        O[ti, pi] += 1.0
    n = float(len(y_true_int))
    if n == 0:
        return 0.0
    hist_t = O.sum(axis=1)
    hist_p = O.sum(axis=0)
    E = np.outer(hist_t, hist_p) / n

    idx = np.arange(k, dtype=np.float64)
    W = ((idx[:, None] - idx[None, :]) ** 2) / float((k - 1) ** 2)
    denom = float(np.sum(W * E))
    if denom < 1e-12:
        return 0.0
    return float(1.0 - np.sum(W * O) / denom)


def bootstrap_ci(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    metric_fn: Callable[[np.ndarray, np.ndarray], float],
    n_boot: int = 400,
    seed: int = 42,
    group_ids: Sequence[Hashable] | None = None,
) -> tuple[float, float]:
    """Compute a 95% percentile bootstrap confidence interval.

    If group_ids is provided, sample the original number of groups with
    replacement and retain every observation of each sampled group. Sample
    sizes may vary when groups have unequal sizes. Otherwise resample rows.
    """
    n = len(y_true)
    groups: list[np.ndarray] | None = None
    if group_ids is not None:
        if len(group_ids) != n:
            raise ValueError("group_ids must contain one ID per observation")
        by_group: dict[Hashable, list[int]] = {}
        for i, group_id in enumerate(group_ids):
            by_group.setdefault(group_id, []).append(i)
        groups = [np.array(indices, dtype=int) for indices in by_group.values()]
    if n < 5:
        val = metric_fn(y_true, y_pred)
        return (val, val)
    rng = np.random.default_rng(seed)
    vals: list[float] = []
    for _ in range(n_boot):
        if groups is None:
            idx = rng.integers(0, n, size=n)
        else:
            sampled = rng.integers(0, len(groups), size=len(groups))
            idx = np.concatenate([groups[i] for i in sampled])
        vals.append(metric_fn(y_true[idx], y_pred[idx]))
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return (round(float(lo), 4), round(float(hi), 4))


@dataclass(frozen=True)
class EvalMetrics:
    """Benchmark evaluation summary for one scorer on one language/split."""

    scorer_name: str
    language: str
    n_passages: int
    n_documents: int
    spearman_rho: float
    spearman_ci95: tuple[float, float]
    pearson_r: float
    pairwise_concordance: float
    concordance_ci95: tuple[float, float]
    mae: float | None
    rmse: float | None
    qwk: float | None
    tier_means: dict[int, float]

    def to_dict(self) -> dict:
        return {
            "scorer_name": self.scorer_name,
            "language": self.language,
            "n_passages": self.n_passages,
            "n_documents": self.n_documents,
            "spearman_rho": round(self.spearman_rho, 4),
            "spearman_ci95": list(self.spearman_ci95),
            "pearson_r": round(self.pearson_r, 4),
            "pairwise_concordance": round(self.pairwise_concordance, 4),
            "concordance_ci95": list(self.concordance_ci95),
            "mae": round(self.mae, 4) if self.mae is not None else None,
            "rmse": round(self.rmse, 4) if self.rmse is not None else None,
            "qwk": round(self.qwk, 4) if self.qwk is not None else None,
            "tier_means": {str(k): round(v, 4) for k, v in self.tier_means.items()},
        }


def evaluate_scorer(
    records: Iterable[BenchmarkRecord],
    score_fn: Callable[[str, str], float],
    scorer_name: str,
    language: str = "all",
    compute_tier_errors: bool = True,
    n_boot: int = 400,
) -> EvalMetrics:
    """Evaluate a scalar difficulty scorer `score_fn(text, language) -> float` on records."""
    rec_list = [r for r in records if language == "all" or r.language == language]
    if not rec_list:
        raise ValueError(f"No records found for language={language!r}")

    y_true = np.array([float(r.difficulty_tier) for r in rec_list], dtype=np.float64)
    y_pred = np.array([float(score_fn(r.text, r.language)) for r in rec_list], dtype=np.float64)
    group_ids = [(r.language, r.source_doc_id) for r in rec_list]
    n_docs = len(set(group_ids))

    rho = spearman_rho(y_true, y_pred)
    rho_ci = bootstrap_ci(y_true, y_pred, spearman_rho, n_boot=n_boot, group_ids=group_ids)
    r_val = pearson_r(y_true, y_pred)
    conc = pairwise_concordance(y_true, y_pred)
    conc_ci = bootstrap_ci(y_true, y_pred, pairwise_concordance, n_boot=n_boot, group_ids=group_ids)

    mae = rmse = qwk = None
    if compute_tier_errors:
        mae = float(np.mean(np.abs(y_pred - y_true)))
        rmse = float(np.sqrt(np.mean((y_pred - y_true) ** 2)))
        y_pred_int = np.clip(np.rint(y_pred), 1, 5).astype(int)
        qwk = quadratic_weighted_kappa(y_true.astype(int), y_pred_int)

    tier_means: dict[int, float] = {}
    for tier in sorted({int(t) for t in y_true}):
        tier_means[tier] = float(np.mean(y_pred[y_true == tier]))

    return EvalMetrics(
        scorer_name=scorer_name,
        language=language,
        n_passages=len(rec_list),
        n_documents=n_docs,
        spearman_rho=rho,
        spearman_ci95=rho_ci,
        pearson_r=r_val,
        pairwise_concordance=conc,
        concordance_ci95=conc_ci,
        mae=mae,
        rmse=rmse,
        qwk=qwk,
        tier_means=tier_means,
    )


def find_disagreements(
    records: Iterable[BenchmarkRecord],
    score_fn: Callable[[str, str], float],
    limit: int = 10,
) -> list[dict]:
    """Return passages with largest absolute error between proxy difficulty_tier and predicted score."""
    rows: list[dict] = []
    for rec in records:
        pred = float(score_fn(rec.text, rec.language))
        diff = pred - float(rec.difficulty_tier)
        rows.append(
            {
                "id": rec.id,
                "language": rec.language,
                "difficulty_tier": rec.difficulty_tier,
                "predicted_score": round(pred, 3),
                "abs_error": round(abs(diff), 3),
                "signed_error": round(diff, 3),
                "source_title": rec.source_title,
                "raw_source_level": rec.raw_source_level,
                "word_count": rec.word_count,
                "text_preview": rec.text[:220] + ("..." if len(rec.text) > 220 else ""),
            }
        )
    rows.sort(key=lambda item: item["abs_error"], reverse=True)
    return rows[:limit]


def evaluate_cross_lingual_parallel(
    records: Iterable[BenchmarkRecord],
    score_fn: Callable[[str, str], float],
    min_langs: int = 3,
) -> dict:
    """Measure cross-lingual score consistency across parallel stories and Wikipedia topics."""
    grouped: dict[str, dict[str, list[float]]] = {}
    for rec in records:
        if not rec.parallel_group_id:
            continue
        grouped.setdefault(rec.parallel_group_id, {}).setdefault(rec.language, []).append(
            float(score_fn(rec.text, rec.language))
        )

    multi_groups = {
        gid: {lang: float(np.mean(vals)) for lang, vals in lang_map.items()}
        for gid, lang_map in grouped.items()
        if len(lang_map) >= min_langs
    }
    if not multi_groups:
        return {"parallel_groups": 0, "mean_cross_lang_std": 0.0, "pair_correlations": {}}

    stds = [float(np.std(list(scores.values()))) for scores in multi_groups.values()]
    pb_stds = [float(np.std(list(s.values()))) for gid, s in multi_groups.items() if gid.startswith("pb:")]
    wp_stds = [float(np.std(list(s.values()))) for gid, s in multi_groups.items() if gid.startswith("wp:")]

    # Compute pairwise Spearman rank correlation between languages sharing >= 8 parallel groups
    langs = sorted({l for scores in multi_groups.values() for l in scores})
    pair_corrs: dict[str, float] = {}
    for i, l1 in enumerate(langs):
        for l2 in langs[i + 1 :]:
            shared = [(s[l1], s[l2]) for s in multi_groups.values() if l1 in s and l2 in s]
            if len(shared) >= 8:
                a1 = np.array([x[0] for x in shared], dtype=np.float64)
                a2 = np.array([x[1] for x in shared], dtype=np.float64)
                pair_corrs[f"{l1}-{l2}"] = round(spearman_rho(a1, a2), 4)

    return {
        "parallel_groups": len(multi_groups),
        "pb_parallel_groups": len(pb_stds),
        "wp_parallel_groups": len(wp_stds),
        "mean_cross_lang_std": round(float(np.mean(stds)), 4),
        "pb_cross_lang_std": round(float(np.mean(pb_stds)), 4) if pb_stds else None,
        "wp_cross_lang_std": round(float(np.mean(wp_stds)), 4) if wp_stds else None,
        "mean_pairwise_lang_rho": round(float(np.mean(list(pair_corrs.values()))), 4) if pair_corrs else None,
        "pair_correlations": pair_corrs,
    }

