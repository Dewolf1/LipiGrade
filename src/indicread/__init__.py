"""IndicRead: Open-licensed readability benchmark resource, human-rating protocol, and baseline suite for Indian languages."""

from indicread.baselines import HindiReadabilityBaseline, SinhaBaseline
from indicread.dashboard import render_dashboard_html
from indicread.dataset import BenchmarkRecord, audit_corpus, load_corpus
from indicread.eval import EvalMetrics, evaluate_cross_lingual_parallel, evaluate_scorer
from indicread.features import extract_features
from indicread.scorer import ExplainResult, IndicReadScorer, ScoreResult
from indicread.scripts import LANGUAGE_NAMES, SUPPORTED_LANGUAGES, analyze_text

__all__ = [
    "BenchmarkRecord",
    "EvalMetrics",
    "ExplainResult",
    "HindiReadabilityBaseline",
    "IndicReadScorer",
    "LANGUAGE_NAMES",
    "ScoreResult",
    "SinhaBaseline",
    "SUPPORTED_LANGUAGES",
    "analyze_text",
    "audit_corpus",
    "evaluate_cross_lingual_parallel",
    "evaluate_scorer",
    "extract_features",
    "load_corpus",
    "render_dashboard_html",
]

__version__ = "0.1.0"

