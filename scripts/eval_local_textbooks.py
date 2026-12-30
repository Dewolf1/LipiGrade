"""Private local textbook evaluation helper (zero textbook redistribution).

Allows researchers who independently download official NCERT, Balbharati, or state-board
textbooks and extract clean chapter `.txt` files locally to evaluate IndicRead and baselines
against local class-level labels (1..12) without copying or committing copyrighted text.

Expected directory structure:
  <root>/
    class_1/  (or `1/`, `grade_01/`, etc. — any trailing integer 1..12 in dir or filename)
      chapter1.txt
    class_2/
      ...
"""

from __future__ import annotations

import argparse
from pathlib import Path
import re
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from indicread.baselines import HindiReadabilityBaseline, SinhaBaseline, StructuralFormulaBaseline
from indicread.eval import pairwise_concordance, pearson_r, spearman_rho
from indicread.scorer import IndicReadScorer
from indicread.scripts import SUPPORTED_LANGUAGES, analyze_text

_CLASS_RE = re.compile(r"(?:class|grade|std)[_\-\s]*(\d{1,2})|^(\d{1,2})$", re.IGNORECASE)


def _infer_class_level(path: Path, root: Path) -> int | None:
    for part in path.relative_to(root).parts:
        m = _CLASS_RE.search(part)
        if m:
            val = int(m.group(1) or m.group(2))
            if 1 <= val <= 12:
                return val
    return None


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate IndicRead privately on local textbook .txt files.")
    parser.add_argument("--dir", required=True, help="Local directory containing class_1/ .. class_12/ .txt files")
    parser.add_argument("--lang", required=True, choices=sorted(SUPPORTED_LANGUAGES))
    parser.add_argument("--weights", default=None)
    parser.add_argument("--min-words", type=int, default=20)
    args = parser.parse_args()

    root = Path(args.dir)
    if not root.exists():
        raise SystemExit(f"Directory not found: {root}")

    items: list[tuple[int, str, str]] = []
    for txt_path in sorted(root.rglob("*.txt")):
        grade = _infer_class_level(txt_path, root)
        if grade is None:
            continue
        text = txt_path.read_text(encoding="utf-8", errors="ignore")
        stats = analyze_text(text, language=args.lang)
        if stats.word_count >= args.min_words and stats.script_purity >= 0.70:
            items.append((grade, str(txt_path.relative_to(root)), text))

    if len(items) < 5:
        raise SystemExit(f"Found only {len(items)} valid class-labeled .txt files under {root} (need >= 5).")

    scorer = IndicReadScorer.load(args.weights)
    baselines = [
        ("indicread_calibrated", lambda t: scorer.score(t, args.lang).predicted_score),
        ("hindi_readability_hgl", lambda t: HindiReadabilityBaseline().score(t, args.lang).difficulty_score),
        ("sinha_structural", lambda t: SinhaBaseline().score(t, args.lang).difficulty_score),
        ("structural_formula", lambda t: StructuralFormulaBaseline().score(t, args.lang).difficulty_score),
    ]

    y_true = np.array([float(x[0]) for x in items], dtype=np.float64)
    print(f"Evaluated {len(items)} local passages across classes {sorted({x[0] for x in items})}:")
    print(f"{'Scorer':24s} {'Spearman':>9s} {'Pearson':>9s} {'Conc.':>8s}")
    for name, fn in baselines:
        if name == "hindi_readability_hgl" and args.lang != "hi":
            print(f"{name:24s} {'not applicable':>9s}")
            continue
        y_pred = np.array([float(fn(txt)) for _, _, txt in items], dtype=np.float64)
        print(
            f"{name:24s} {spearman_rho(y_true, y_pred):9.3f} "
            f"{pearson_r(y_true, y_pred):9.3f} {pairwise_concordance(y_true, y_pred):8.3f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

