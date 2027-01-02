"""Compute human inter-rater reliability (QWK, LWK, ordinal Krippendorff's alpha)
and rater-vs-scorer Spearman alignment on completed IndicRead blind rating sheets.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from indicread.agreement import (
    evaluate_agreement,
    krippendorff_alpha_ordinal,
    linear_weighted_kappa,
)
from indicread.agreement import format_alignment as _format_alignment
from indicread.agreement import load_rating_sheets as _load_sheets

__all__ = [
    "_format_alignment",
    "_load_sheets",
    "evaluate_agreement",
    "krippendorff_alpha_ordinal",
    "linear_weighted_kappa",
]


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Compute human agreement & rater-vs-scorer metrics"
    )
    parser.add_argument(
        "--corpus",
        nargs="+",
        default=[
            str(ROOT / "data" / "storyweaver.jsonl"),
            str(ROOT / "data" / "wikipedia.jsonl"),
        ],
    )
    parser.add_argument(
        "--sheets",
        nargs="+",
        required=True,
        help="One or more completed blind CSV sheets",
    )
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
        out_path = Path(args.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps(res, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
