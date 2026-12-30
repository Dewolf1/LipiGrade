"""Calibrated multi-language readability scorer with ridge regularization,
cross-lingual family fallbacks, and sentence/word explainability.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Iterable

import numpy as np

from indicread.dataset import BenchmarkRecord, TIER_TO_GRADE_BAND
from indicread.features import MODEL_FEATURE_NAMES, extract_features
from indicread.scripts import LANGUAGE_FAMILIES, analyze_text


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


@dataclass(frozen=True)
class LanguageModelParams:
    """Standardized linear/ridge model parameters for one language or fallback scope."""

    language: str
    feature_names: tuple[str, ...]
    means: list[float]
    stds: list[float]
    weights: list[float]
    intercept: float
    alpha: float
    train_size: int

    def to_dict(self) -> dict:
        return {
            "language": self.language,
            "feature_names": list(self.feature_names),
            "means": self.means,
            "stds": self.stds,
            "weights": self.weights,
            "intercept": self.intercept,
            "alpha": self.alpha,
            "train_size": self.train_size,
        }

    @classmethod
    def from_dict(cls, data: dict) -> LanguageModelParams:
        return cls(
            language=str(data["language"]),
            feature_names=tuple(data["feature_names"]),
            means=[float(x) for x in data["means"]],
            stds=[float(x) for x in data["stds"]],
            weights=[float(x) for x in data["weights"]],
            intercept=float(data["intercept"]),
            alpha=float(data["alpha"]),
            train_size=int(data["train_size"]),
        )


@dataclass(frozen=True)
class ScoreResult:
    """Interpretable readability prediction for a single passage."""

    language: str
    predicted_score: float       # Continuous calibrated score in [1.0, 5.0]
    predicted_tier: int          # Nearest discrete tier in 1..5
    ease_score: float            # 0..100 scale (100 = easiest, 0 = hardest)
    approx_grade_band: str
    features: dict[str, float]
    contributions: dict[str, float]  # Feature contributions relative to model mean
    calibrated: bool
    model_scope: str = "language"    # "language" | "family:<name>" | "universal" | "heuristic"
    valid: bool = True               # False when text has no (or almost no) target-script words
    warning: str = ""


@dataclass(frozen=True)
class SentenceDiagnostic:
    """Readability diagnostics for a single sentence inside a passage."""

    index: int
    text: str
    word_count: int
    conjunct_count: int
    predicted_score: float
    predicted_tier: int


@dataclass(frozen=True)
class WordDiagnostic:
    """Lexical/orthographic complexity profile for a complex word in a passage."""

    word: str
    syllables: int
    aksharas: int
    conjuncts: int
    chars: int


@dataclass(frozen=True)
class ExplainResult:
    """Full passage score plus sentence-by-sentence breakdown and hardest vocabulary."""

    overall: ScoreResult
    sentences: list[SentenceDiagnostic]
    hardest_words: list[WordDiagnostic]


class IndicReadScorer:
    """Script-aware, ridge-calibrated readability scorer across Indic languages."""

    def __init__(
        self,
        models: dict[str, LanguageModelParams] | None = None,
        fallback_models: dict[str, LanguageModelParams] | None = None,
    ) -> None:
        self.models: dict[str, LanguageModelParams] = dict(models or {})
        self.fallback_models: dict[str, LanguageModelParams] = dict(fallback_models or {})

    @classmethod
    def default_weights_path(cls) -> Path:
        return Path(__file__).resolve().parent / "models" / "default_weights.json"

    @classmethod
    def load(cls, path: str | Path | None = None) -> IndicReadScorer:
        target = Path(path) if path is not None else cls.default_weights_path()
        if not target.exists():
            return cls()
        payload = json.loads(target.read_text(encoding="utf-8"))
        models = {
            lang: LanguageModelParams.from_dict(params)
            for lang, params in payload.get("models", {}).items()
        }
        fallbacks = {
            scope: LanguageModelParams.from_dict(params)
            for scope, params in payload.get("fallback_models", {}).items()
        }
        return cls(models=models, fallback_models=fallbacks)

    def save(self, path: str | Path | None = None, metadata: dict | None = None) -> Path:
        target = Path(path) if path is not None else self.default_weights_path()
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": "0.2.0",
            "metadata": metadata or {},
            "models": {lang: m.to_dict() for lang, m in sorted(self.models.items())},
            "fallback_models": {k: m.to_dict() for k, m in sorted(self.fallback_models.items())},
        }
        target.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        return target

    @staticmethod
    def _feature_vector(feats: dict[str, float], feature_names: tuple[str, ...]) -> np.ndarray:
        return np.array([float(feats.get(name, 0.0)) for name in feature_names], dtype=np.float64)

    @classmethod
    def _fit_ridge(
        cls,
        X: np.ndarray,
        y: np.ndarray,
        language: str,
        feature_names: tuple[str, ...],
        alpha: float,
    ) -> LanguageModelParams:
        means = X.mean(axis=0)
        stds = X.std(axis=0)
        stds_safe = np.where(stds < 1e-8, 1.0, stds)
        X_std = (X - means) / stds_safe

        y_mean = float(y.mean())
        y_centered = y - y_mean

        n_features = X_std.shape[1]
        gram = X_std.T @ X_std + alpha * np.eye(n_features, dtype=np.float64)
        rhs = X_std.T @ y_centered
        weights = np.linalg.solve(gram, rhs)

        return LanguageModelParams(
            language=language,
            feature_names=feature_names,
            means=[round(float(v), 6) for v in means],
            stds=[round(float(v), 6) for v in stds_safe],
            weights=[round(float(v), 6) for v in weights],
            intercept=round(y_mean, 6),
            alpha=float(alpha),
            train_size=int(X.shape[0]),
        )

    @classmethod
    def _grouped_cv_mse(
        cls,
        items: list[BenchmarkRecord],
        X: np.ndarray,
        y: np.ndarray,
        lang: str,
        feature_names: tuple[str, ...],
        alpha: float,
        n_folds: int = 5,
    ) -> float:
        """Compute out-of-fold MSE across document-grouped folds so books never leak across folds."""
        unique_docs = sorted({f"{r.language}:{r.source_doc_id}" for r in items})
        if len(unique_docs) < 2:
            return float("inf")
        k = min(n_folds, len(unique_docs))
        doc_to_fold = {doc_id: idx % k for idx, doc_id in enumerate(unique_docs)}
        folds = np.array([doc_to_fold[f"{r.language}:{r.source_doc_id}"] for r in items], dtype=int)

        sq_errors: list[float] = []
        for fold in range(k):
            val_mask = folds == fold
            tr_mask = ~val_mask
            if not np.any(tr_mask) or not np.any(val_mask):
                continue
            model = cls._fit_ridge(X[tr_mask], y[tr_mask], lang, feature_names, alpha)
            preds = cls._predict_matrix(X[val_mask], model)
            sq_errors.extend(((preds - y[val_mask]) ** 2).tolist())
        return float(np.mean(sq_errors)) if sq_errors else float("inf")

    @classmethod
    def _fit_scope(
        cls,
        scope_name: str,
        train_items: list[BenchmarkRecord],
        dev_items: list[BenchmarkRecord],
        feature_names: tuple[str, ...],
        alpha_grid: tuple[float, ...],
    ) -> LanguageModelParams:
        X_train = np.vstack([
            cls._feature_vector(extract_features(r.text, language=r.language), feature_names)
            for r in train_items
        ])
        y_train = np.array([float(r.difficulty_tier) for r in train_items], dtype=np.float64)

        unique_docs = {f"{r.language}:{r.source_doc_id}" for r in train_items}
        has_dev = len(dev_items) >= 8
        if has_dev:
            X_dev = np.vstack([
                cls._feature_vector(extract_features(r.text, language=r.language), feature_names)
                for r in dev_items
            ])
            y_dev = np.array([float(r.difficulty_tier) for r in dev_items], dtype=np.float64)

        if len(unique_docs) >= 6 or has_dev:
            best_alpha = alpha_grid[0]
            best_score = float("inf")
            for alpha in alpha_grid:
                losses: list[float] = []
                if len(unique_docs) >= 6:
                    losses.append(cls._grouped_cv_mse(train_items, X_train, y_train, scope_name, feature_names, alpha))
                if has_dev:
                    cand = cls._fit_ridge(X_train, y_train, scope_name, feature_names, alpha)
                    dev_mse = float(np.mean((cls._predict_matrix(X_dev, cand) - y_dev) ** 2))
                    losses.append(dev_mse)
                avg_loss = float(np.mean(losses))
                if avg_loss < best_score:
                    best_score = avg_loss
                    best_alpha = alpha
            return cls._fit_ridge(X_train, y_train, scope_name, feature_names, best_alpha)
        return cls._fit_ridge(X_train, y_train, scope_name, feature_names, alpha=10.0)

    @classmethod
    def fit_corpus(
        cls,
        train_records: Iterable[BenchmarkRecord],
        dev_records: Iterable[BenchmarkRecord] | None = None,
        alpha_grid: tuple[float, ...] = (5.0, 10.0, 25.0, 50.0, 100.0, 200.0),
        feature_names: tuple[str, ...] = MODEL_FEATURE_NAMES,
    ) -> IndicReadScorer:
        """Fit per-language ridge models plus family and universal transfer fallback models."""
        train_list = list(train_records)
        dev_list = list(dev_records) if dev_records is not None else []

        by_lang_train: dict[str, list[BenchmarkRecord]] = {}
        for rec in train_list:
            by_lang_train.setdefault(rec.language, []).append(rec)

        by_lang_dev: dict[str, list[BenchmarkRecord]] = {}
        for rec in dev_list:
            by_lang_dev.setdefault(rec.language, []).append(rec)

        models: dict[str, LanguageModelParams] = {}
        for lang, items in sorted(by_lang_train.items()):
            models[lang] = cls._fit_scope(
                lang, items, by_lang_dev.get(lang, []), feature_names, alpha_grid
            )

        fallback_models: dict[str, LanguageModelParams] = {}
        if len(train_list) >= 6:
            fallback_models["universal"] = cls._fit_scope(
                "universal", train_list, dev_list, feature_names, alpha_grid
            )
            for family in sorted(set(LANGUAGE_FAMILIES.values())):
                fam_tr = [r for r in train_list if LANGUAGE_FAMILIES.get(r.language) == family]
                fam_dv = [r for r in dev_list if LANGUAGE_FAMILIES.get(r.language) == family]
                if len(fam_tr) >= 6:
                    fallback_models[f"family:{family}"] = cls._fit_scope(
                        f"family:{family}", fam_tr, fam_dv, feature_names, alpha_grid
                    )

        return cls(models=models, fallback_models=fallback_models)

    @staticmethod
    def _predict_matrix(X: np.ndarray, params: LanguageModelParams) -> np.ndarray:
        means = np.array(params.means, dtype=np.float64)
        stds = np.array(params.stds, dtype=np.float64)
        weights = np.array(params.weights, dtype=np.float64)
        X_std = (X - means) / stds
        raw = params.intercept + (X_std @ weights)
        return np.clip(raw, 1.0, 5.0)

    def _resolve_model(self, language: str) -> tuple[LanguageModelParams | None, str]:
        if language in self.models:
            return self.models[language], "language"
        family = LANGUAGE_FAMILIES.get(language)
        if family and f"family:{family}" in self.fallback_models:
            return self.fallback_models[f"family:{family}"], f"family:{family}"
        if "universal" in self.fallback_models:
            return self.fallback_models["universal"], "universal"
        return None, "heuristic"

    def score(self, text: str, language: str = "hi") -> ScoreResult:
        """Predict readability tier (1-5), continuous score, ease (0-100), and feature attributions."""
        feats = extract_features(text, language=language)
        params, scope = self._resolve_model(language)
        if params is not None:
            vec = self._feature_vector(feats, params.feature_names)
            means = np.array(params.means, dtype=np.float64)
            stds = np.array(params.stds, dtype=np.float64)
            weights = np.array(params.weights, dtype=np.float64)
            z = (vec - means) / stds
            contrib_arr = z * weights
            raw_pred = params.intercept + float(np.sum(contrib_arr))
            pred = _clamp(raw_pred, 1.0, 5.0)
            contributions = {
                name: round(float(c), 4)
                for name, c in zip(params.feature_names, contrib_arr)
            }
            calibrated = True
        else:
            asl = feats["avg_sentence_len_words"]
            aw_chars = feats["avg_word_len_chars"]
            conj = feats["conjunct_per_100_aksharas"]
            poly = feats["polysyllabic_word_ratio_3plus"]
            raw_pred = 1.0 + 0.08 * max(asl - 5.0, 0.0) + 0.25 * max(aw_chars - 3.5, 0.0) + 0.04 * conj + 1.8 * poly
            pred = _clamp(raw_pred, 1.0, 5.0)
            contributions = {
                "avg_sentence_len_words": round(0.08 * max(asl - 5.0, 0.0), 4),
                "avg_word_len_chars": round(0.25 * max(aw_chars - 3.5, 0.0), 4),
                "conjunct_per_100_aksharas": round(0.04 * conj, 4),
                "polysyllabic_word_ratio_3plus": round(1.8 * poly, 4),
            }
            calibrated = False

        tier = int(_clamp(round(pred), 1, 5))
        ease = _clamp(100.0 - ((pred - 1.0) * 25.0), 0.0, 100.0)
        invalid = feats["word_count"] == 0 or feats["script_purity"] < 0.25
        warning = ""
        if invalid:
            warning = f"no/low target-script text for '{language}' (word_count={feats['word_count']:.0f}, script_purity={feats['script_purity']:.2f}); score is unreliable"
        return ScoreResult(
            valid=not invalid,
            warning=warning,
            language=language,
            predicted_score=round(pred, 4),
            predicted_tier=tier,
            ease_score=round(ease, 2),
            approx_grade_band=TIER_TO_GRADE_BAND[tier],
            features=feats,
            contributions=contributions,
            calibrated=calibrated,
            model_scope=scope,
        )

    def explain(self, text: str, language: str = "hi", max_words: int = 8) -> ExplainResult:
        """Score a passage alongside per-sentence diagnostics and hardest unique words."""
        overall = self.score(text, language=language)
        analysis = analyze_text(text, language=language)

        sent_diags: list[SentenceDiagnostic] = []
        for idx, sent in enumerate(analysis.sentences, start=1):
            sa = analyze_text(sent, language=language)
            sr = self.score(sent, language=language)
            sent_diags.append(
                SentenceDiagnostic(
                    index=idx,
                    text=sent,
                    word_count=sa.word_count,
                    conjunct_count=sa.conjunct_count,
                    predicted_score=sr.predicted_score,
                    predicted_tier=sr.predicted_tier,
                )
            )

        by_word: dict[str, WordDiagnostic] = {}
        for w in analysis.words:
            prev = by_word.get(w.word)
            cand = WordDiagnostic(
                word=w.word,
                syllables=w.syllable_count,
                aksharas=w.akshara_count,
                conjuncts=w.conjunct_count,
                chars=w.char_count,
            )
            if prev is None or (cand.conjuncts, cand.syllables, cand.chars) > (prev.conjuncts, prev.syllables, prev.chars):
                by_word[w.word] = cand

        hardest_words = sorted(
            by_word.values(),
            key=lambda wd: (wd.conjuncts * 2 + wd.syllables, wd.chars),
            reverse=True,
        )[:max_words]

        return ExplainResult(
            overall=overall,
            sentences=sent_diags,
            hardest_words=hardest_words,
        )
