"""Private local textbook evaluation helper (zero textbook redistribution).

Allows researchers who independently download official NCERT, Balbharati, or state-board
textbooks and extract clean chapter `.txt` files locally to evaluate IndicRead and baselines
against local class-level labels (1..12) without copying or committing copyrighted text.

Expected directory structure:
  <root>/
    class_1/  (or `1/`, `grade_01/`, `class_ix/`, `grade_x/`, etc. — 1..12 or I..XII)
      chapter1.txt
    class_2/
      ...
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from collections.abc import Callable
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from indicread.baselines import (
    HindiReadabilityBaseline,
    SinhaBaseline,
    StructuralFormulaBaseline,
)
from indicread.dataset import BenchmarkRecord
from indicread.eval import (
    bootstrap_ci,
    extract_fixed_windows,
    pairwise_concordance,
    pearson_r,
    spearman_rho,
)
from indicread.features import extract_features
from indicread.scorer import IndicReadScorer
from indicread.scripts import SUPPORTED_LANGUAGES, analyze_text

MIN_EVAL_N = 20
MIN_EVAL_TIERS = 3

_ROMAN_TO_INT: dict[str, int] = {
    "i": 1,
    "ii": 2,
    "iii": 3,
    "iv": 4,
    "v": 5,
    "vi": 6,
    "vii": 7,
    "viii": 8,
    "ix": 9,
    "x": 10,
    "xi": 11,
    "xii": 12,
}
_ROMAN_ALT = "|".join(sorted(_ROMAN_TO_INT.keys(), key=len, reverse=True))
_CLASS_RE = re.compile(
    rf"(?:class|grade|std)[_\-\s]*({_ROMAN_ALT}|\d{{1,2}})(?![a-z0-9])"
    rf"|^(?:({_ROMAN_ALT}|\d{{1,2}}))$",
    re.IGNORECASE,
)


def _infer_class_level(path: Path, root: Path) -> int | None:
    for part in path.relative_to(root).parts:
        m = _CLASS_RE.search(part)
        if not m:
            continue
        token = (m.group(1) or m.group(2)).lower()
        val = _ROMAN_TO_INT[token] if token in _ROMAN_TO_INT else int(token)
        if 1 <= val <= 12:
            return val
    return None


def _build_local_record(
    txt_path: Path, root: Path, grade: int, lang: str
) -> BenchmarkRecord | None:
    text = txt_path.read_text(encoding="utf-8", errors="ignore")
    stats = analyze_text(text, language=lang)
    rel_path = str(txt_path.relative_to(root))
    return BenchmarkRecord(
        id=rel_path,
        language=lang,
        script=SUPPORTED_LANGUAGES[lang].name,
        text=text,
        difficulty_tier=grade,
        raw_source_level=f"class_{grade}",
        label_basis="local_textbook",
        approx_grade_band=f"Class {grade}",
        domain="local_textbook",
        source_name="local",
        source_doc_id=rel_path,
        source_title=txt_path.stem,
        source_url="",
        author="",
        license="local",
        attribution="",
        split="test",
        word_count=stats.word_count,
        sentence_count=stats.sentence_count,
        script_purity=stats.script_purity,
    )


def _format_ci(ci: tuple[float, float]) -> str:
    return f"[{ci[0]:.3f}, {ci[1]:.3f}]"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Evaluate IndicRead privately on local textbook .txt files."
    )
    parser.add_argument(
        "--dir",
        required=True,
        help="Local directory containing class_1/ .. class_12/ (or class_i/ .. class_xii/) .txt files",
    )
    parser.add_argument("--lang", required=True, choices=sorted(SUPPORTED_LANGUAGES))
    parser.add_argument("--weights", default=None)
    parser.add_argument("--min-words", type=int, default=20)
    parser.add_argument(
        "--fixed-windows",
        action="store_true",
        help="Slice chapters into ~60-word sentence-aligned windows via extract_fixed_windows().",
    )
    parser.add_argument(
        "--n-boot",
        type=int,
        default=400,
        help="Number of document-cluster bootstrap resamples for 95%% CIs.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for deterministic bootstrap CIs.",
    )
    parser.add_argument(
        "--json-out",
        default=None,
        help="Optional output path for structured JSON evaluation results.",
    )
    args = parser.parse_args(argv)

    root = Path(args.dir)
    if not root.exists():
        raise SystemExit(f"Directory not found: {root}")

    doc_records: list[BenchmarkRecord] = []
    for txt_path in sorted(root.rglob("*.txt")):
        grade = _infer_class_level(txt_path, root)
        if grade is None:
            continue
        rec = _build_local_record(txt_path, root, grade, args.lang)
        if rec is None:
            continue
        if rec.word_count >= args.min_words and rec.script_purity >= 0.70:
            doc_records.append(rec)

    if len(doc_records) < 5:
        raise SystemExit(
            f"Found only {len(doc_records)} valid class-labeled .txt files under {root} (need >= 5)."
        )

    if args.fixed_windows:
        eval_records: list[BenchmarkRecord] = []
        for rec in doc_records:
            eval_records.extend(extract_fixed_windows(rec))
        if len(eval_records) < 5:
            raise SystemExit(
                f"Extracted only {len(eval_records)} valid fixed windows under {root} (need >= 5)."
            )
    else:
        eval_records = doc_records

    classes = sorted({r.difficulty_tier for r in eval_records})
    n_documents = len({r.source_doc_id for r in eval_records})
    sufficient = len(eval_records) >= MIN_EVAL_N and len(classes) >= MIN_EVAL_TIERS
    overall_status = "ok" if sufficient else "insufficient data"

    scorer = IndicReadScorer.load(args.weights)
    hgl_bl = HindiReadabilityBaseline()
    sinha_bl = SinhaBaseline()
    struct_bl = StructuralFormulaBaseline()
    baselines: list[tuple[str, Callable[[str], float]]] = [
        ("indicread_calibrated", lambda t: scorer.score(t, args.lang).predicted_score),
        ("hindi_readability_hgl", lambda t: hgl_bl.score(t, args.lang).difficulty_score),
        ("sinha_structural", lambda t: sinha_bl.score(t, args.lang).difficulty_score),
        ("structural_formula", lambda t: struct_bl.score(t, args.lang).difficulty_score),
        ("word_count_only", lambda t: extract_features(t, language=args.lang)["word_count"]),
        (
            "mean_sentence_length",
            lambda t: extract_features(t, language=args.lang)["avg_sentence_len_words"],
        ),
    ]

    y_true = np.array([float(r.difficulty_tier) for r in eval_records], dtype=np.float64)
    group_ids = [r.source_doc_id for r in eval_records]

    mode_label = "fixed windows" if args.fixed_windows else "full passages"
    print(
        f"Evaluated {len(eval_records)} local {mode_label} "
        f"({n_documents} documents) across classes {classes}:"
    )
    if not sufficient:
        print(
            f"Rule 3 guard: insufficient data for 95% CIs "
            f"(need N >= {MIN_EVAL_N} and >= {MIN_EVAL_TIERS} classes)."
        )
    print(
        f"{'Scorer':24s} {'Spearman':>9s} {'95% CI':>16s} "
        f"{'Pearson':>9s} {'Conc.':>8s} {'95% CI':>16s}"
    )

    scorer_results: dict[str, dict] = {}
    for name, fn in baselines:
        if name == "hindi_readability_hgl" and args.lang != "hi":
            print(f"{name:24s} {'not applicable':>9s}")
            scorer_results[name] = {"status": "not applicable"}
            continue
        if not sufficient:
            print(f"{name:24s} {'insufficient data':>17s}")
            scorer_results[name] = {
                "status": "insufficient data",
                "spearman_rho": None,
                "spearman_ci95": None,
                "pearson_r": None,
                "pairwise_concordance": None,
                "concordance_ci95": None,
            }
            continue

        y_pred = np.array([float(fn(r.text)) for r in eval_records], dtype=np.float64)
        rho = spearman_rho(y_true, y_pred)
        rho_ci = bootstrap_ci(
            y_true,
            y_pred,
            spearman_rho,
            n_boot=args.n_boot,
            seed=args.seed,
            group_ids=group_ids,
        )
        r_val = pearson_r(y_true, y_pred)
        conc = pairwise_concordance(y_true, y_pred)
        conc_ci = bootstrap_ci(
            y_true,
            y_pred,
            pairwise_concordance,
            n_boot=args.n_boot,
            seed=args.seed,
            group_ids=group_ids,
        )
        print(
            f"{name:24s} {rho:9.3f} {_format_ci(rho_ci):>16s} "
            f"{r_val:9.3f} {conc:8.3f} {_format_ci(conc_ci):>16s}"
        )
        scorer_results[name] = {
            "status": "ok",
            "spearman_rho": round(rho, 4),
            "spearman_ci95": list(rho_ci),
            "pearson_r": round(r_val, 4),
            "pairwise_concordance": round(conc, 4),
            "concordance_ci95": list(conc_ci),
        }

    if args.json_out:
        out_path = Path(args.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "status": overall_status,
            "language": args.lang,
            "fixed_windows": bool(args.fixed_windows),
            "n_passages": len(eval_records),
            "n_documents": n_documents,
            "classes": classes,
            "class_counts": {
                str(k): v
                for k, v in sorted(Counter(r.difficulty_tier for r in eval_records).items())
            },
            "n_boot": args.n_boot,
            "seed": args.seed,
            "scorers": scorer_results,
        }
        out_path.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
