"""StoryWeaver bulk-export schema validator, strict CC-BY gate, 5-stage dedupe engine,
and parallel_group_id assignment pipeline.

Strictly offline: makes NO network calls and NEVER modifies frozen v0.1 corpora or weights.
Intended for validating and staging future official Pratham Books StoryWeaver JSONL exports.
"""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
import sys
import unicodedata

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from indicread.dataset import (
    BenchmarkRecord,
    assign_grouped_splits,
    audit_corpus,
    build_record,
    load_corpus,
    save_corpus,
)
from indicread.scripts import LANGUAGE_NAMES, SUPPORTED_LANGUAGES, analyze_text

LANG_NAME_TO_CODE = {name.lower(): code for code, name in LANGUAGE_NAMES.items()}
LANG_NAME_TO_CODE.update({
    "oriya": "or",
    "odia": "or",
    "panjabi": "pa",
    "bangla": "bn",
    "english": "en",
})

_ORIGIN_PRATHAM_RE = re.compile(r"pratham\s*books|storyweaver\.org\.in", re.IGNORECASE)
_ZWJ_ZWNJ_RE = re.compile(r"[\u200c\u200d]")


def normalize_for_hash(text: str) -> str:
    """Normalize text for exact SHA-256 duplicate detection across exports."""
    nfkc = unicodedata.normalize("NFKC", text or "").lower()
    stripped = _ZWJ_ZWNJ_RE.sub("", nfkc)
    kept = [ch if (ch.isalpha() or ch.isdigit()) else " " for ch in stripped]
    return " ".join("".join(kept).split())


def sha256_normalized(text: str) -> str:
    norm = normalize_for_hash(text)
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()


def normalize_title(title: str) -> str:
    nfkc = unicodedata.normalize("NFKC", title or "").lower()
    kept = [ch if ch.isalpha() else " " for ch in nfkc]
    return " ".join("".join(kept).split())


def _shingles(text: str, k: int = 5) -> set[str]:
    words = normalize_for_hash(text).split()
    if len(words) >= k:
        return {" ".join(words[i : i + k]) for i in range(len(words) - k + 1)}
    chars = normalize_for_hash(text).replace(" ", "")
    n = 8
    if len(chars) < n:
        return {chars} if chars else set()
    return {chars[i : i + n] for i in range(len(chars) - n + 1)}


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / float(len(a | b))


def normalize_language_code(raw_lang: str) -> str | None:
    s = (raw_lang or "").strip().lower()
    if s in SUPPORTED_LANGUAGES:
        return s
    return LANG_NAME_TO_CODE.get(s)


def check_cc_by_40(raw_license: str) -> bool:
    """Strict CC BY 4.0 check: excludes Public Domain, CC0, -NC, -ND, -SA, or missing."""
    norm = re.sub(r"[\s_\-]+", " ", (raw_license or "").upper()).strip()
    if not norm:
        return False
    if any(bad in norm for bad in ("NC", "ND", "SA", "PUBLIC DOMAIN", "CC0", "ALL RIGHTS RESERVED")):
        return False
    return norm in {"CC BY 4.0", "CC BY 4", "CC BY"}


def validate_export_record(raw: dict) -> list[str]:
    """Validate one StoryWeaver bulk-export JSON record against strict ingest schema."""
    errs: list[str] = []
    if not isinstance(raw, dict):
        return ["record is not a JSON object"]

    for req in ("story_id", "slug", "language", "reading_level", "title", "license_type", "source_url", "pages"):
        val = raw.get(req)
        if val is None or (isinstance(val, str) and not val.strip()):
            errs.append(f"missing required field `{req}`")

    lang = normalize_language_code(str(raw.get("language", "")))
    if lang not in SUPPORTED_LANGUAGES:
        errs.append(f"unsupported or unrecognized language: {raw.get('language')!r}")

    try:
        lvl = int(raw.get("reading_level", 0))
        if lvl not in {1, 2, 3, 4}:
            errs.append(f"reading_level must be in 1..4, got {raw.get('reading_level')!r}")
    except (TypeError, ValueError):
        errs.append(f"non-integer reading_level: {raw.get('reading_level')!r}")

    if not check_cc_by_40(str(raw.get("license_type", ""))):
        errs.append(f"license_type rejected (must be strict CC BY 4.0): {raw.get('license_type')!r}")

    url = str(raw.get("source_url", ""))
    if url and not url.startswith(("https://", "http://")):
        errs.append(f"invalid source_url: {url!r}")

    authors = raw.get("authors")
    if isinstance(authors, list):
        has_author = any(str(a).strip() for a in authors)
    else:
        has_author = bool(str(authors or "").strip())
    if not has_author:
        errs.append("missing non-empty `authors` for CC BY attribution")

    pages = raw.get("pages")
    if not isinstance(pages, list) or not pages:
        errs.append("`pages` must be a non-empty list")

    return errs


def build_attribution(raw: dict) -> tuple[str, str, str]:
    """Return `(author, source_url, full_attribution_string)` for a StoryWeaver record."""
    authors_raw = raw.get("authors", [])
    if isinstance(authors_raw, list):
        author_str = ", ".join(str(a).strip() for a in authors_raw if str(a).strip())
    else:
        author_str = str(authors_raw).strip()

    translators_raw = raw.get("translators", [])
    if isinstance(translators_raw, list):
        tr_str = ", ".join(str(t).strip() for t in translators_raw if str(t).strip())
    else:
        tr_str = str(translators_raw or "").strip()

    title = str(raw.get("title", "")).strip()
    source_url = str(raw.get("source_url", "")).strip()
    publisher = str(raw.get("publisher", "") or "Pratham Books StoryWeaver").strip()
    tr_clause = f" (translated by {tr_str})" if tr_str else ""
    attr = f'"{title}" by {author_str}{tr_clause}, {publisher}, {source_url}, licensed under CC BY 4.0.'
    return author_str, source_url, attr


@dataclass
class DedupeDecision:
    duplicate: bool
    stage: str | None
    matched_ref: str | None
    resolved_parallel_group_id: str | None


class DedupeIndex:
    """5-stage Bloom vs. StoryWeaver / existing-corpus deduplication & parallel-group linker."""

    def __init__(self, existing_records: list[BenchmarkRecord] | None = None) -> None:
        self.seen_doc_ids: set[tuple[str, str]] = set()
        self.norm_title_to_ref: dict[tuple[str, str], tuple[str, str]] = {}
        self.en_title_to_pgid: dict[str, str] = {}
        self.root_id_to_pgid: dict[str, str] = {}
        self.body_sha256: dict[str, str] = {}
        self.lang_shingles: dict[str, list[tuple[str, set[str]]]] = {}

        # Index existing benchmark / Bloom records cleanly
        by_doc_texts: dict[tuple[str, str], list[str]] = {}
        by_doc_meta: dict[tuple[str, str], BenchmarkRecord] = {}
        for rec in existing_records or []:
            key = (rec.language, rec.source_doc_id)
            self.seen_doc_ids.add(key)
            by_doc_texts.setdefault(key, []).append(rec.text)
            by_doc_meta.setdefault(key, rec)
            if rec.parallel_group_id:
                self.root_id_to_pgid.setdefault(rec.source_doc_id, rec.parallel_group_id)
            nt = normalize_title(rec.source_title)
            if nt:
                self.norm_title_to_ref.setdefault((rec.language, nt), (rec.id, rec.parallel_group_id))

        for (lang, doc_id), parts in by_doc_texts.items():
            full = " ".join(parts)
            self.body_sha256[sha256_normalized(full)] = f"{lang}:{doc_id}"
            sh = _shingles(full)
            if sh:
                self.lang_shingles.setdefault(lang, []).append((f"{lang}:{doc_id}", sh))

    @staticmethod
    def detect_bloom_pratham_origin(copyright_text: str, contributions_text: str = "", publisher: str = "") -> bool:
        """Stage 1: flag Bloom Library HTML entries originating from Pratham Books / StoryWeaver."""
        combined = " ".join([copyright_text or "", contributions_text or "", publisher or ""])
        return bool(_ORIGIN_PRATHAM_RE.search(combined))

    def check_and_register(
        self,
        lang: str,
        doc_id: str,
        title: str,
        full_text: str,
        en_title: str = "",
        root_story_id: str = "",
        origin_copyright: str = "",
        origin_contributions: str = "",
        source_platform: str = "storyweaver",
    ) -> DedupeDecision:
        root_key = str(root_story_id or doc_id).strip()
        pgid = self.root_id_to_pgid.get(root_key)
        if not pgid and en_title:
            pgid = self.en_title_to_pgid.get(normalize_title(en_title))
        if not pgid:
            pgid = f"pb:{root_key}"

        # Stage 1: Bloom vs. StoryWeaver attribution origin check (for Bloom candidates)
        if source_platform == "bloom" and self.detect_bloom_pratham_origin(origin_copyright, origin_contributions):
            return DedupeDecision(True, "stage_1_origin_pratham", f"pratham_origin:{doc_id}", pgid)

        # Stage 2: Exact doc_id or normalized title + language match (with token Jaccard >= 0.85)
        if (lang, doc_id) in self.seen_doc_ids:
            return DedupeDecision(True, "stage_2_doc_id", f"{lang}:{doc_id}", pgid)

        nt = normalize_title(title)
        if nt and (lang, nt) in self.norm_title_to_ref:
            ref_id, ref_pg = self.norm_title_to_ref[(lang, nt)]
            return DedupeDecision(True, "stage_2_title_exact", ref_id, ref_pg or pgid)

        title_tokens = set(nt.split())
        if len(title_tokens) >= 2:
            for (cand_lang, cand_nt), (ref_id, ref_pg) in self.norm_title_to_ref.items():
                if cand_lang == lang and _jaccard(title_tokens, set(cand_nt.split())) >= 0.85:
                    return DedupeDecision(True, "stage_2_title_fuzzy", ref_id, ref_pg or pgid)

        # Stage 3: Exact normalized SHA-256 hash
        h = sha256_normalized(full_text)
        if h in self.body_sha256:
            return DedupeDecision(True, "stage_3_sha256", self.body_sha256[h], pgid)

        # Stage 4: Near-duplicate shingle Jaccard >= 0.80
        cand_sh = _shingles(full_text)
        for ref_id, ref_sh in self.lang_shingles.get(lang, []):
            if _jaccard(cand_sh, ref_sh) >= 0.80:
                return DedupeDecision(True, "stage_4_near_dup_shingle", ref_id, pgid)

        # Stage 5: Register accepted work and bind parallel_group_id
        self.seen_doc_ids.add((lang, doc_id))
        if nt:
            self.norm_title_to_ref[(lang, nt)] = (f"{lang}:{doc_id}", pgid)
        if en_title:
            self.en_title_to_pgid.setdefault(normalize_title(en_title), pgid)
        self.root_id_to_pgid.setdefault(root_key, pgid)
        self.body_sha256[h] = f"{lang}:{doc_id}"
        if cand_sh:
            self.lang_shingles.setdefault(lang, []).append((f"{lang}:{doc_id}", cand_sh))

        return DedupeDecision(False, None, None, pgid)


def _extract_pages_text(raw: dict) -> list[str]:
    out: list[str] = []
    for p in raw.get("pages", []):
        txt = p.get("text", "") if isinstance(p, dict) else str(p)
        clean = " ".join(str(txt).split())
        if clean:
            out.append(clean)
    return out


def process_bulk_export(
    export_jsonl: Path,
    existing_corpus: Path | list[Path] | None = None,
    min_words: int = 12,
    min_purity: float = 0.80,
) -> tuple[list[BenchmarkRecord], dict]:
    """Validate, license-check, dedupe, group, and stage StoryWeaver export records (no live mutation)."""
    if existing_corpus is None:
        existing = []
    elif isinstance(existing_corpus, (list, tuple)):
        pts = [Path(p) for p in existing_corpus if Path(p).exists()]
        existing = load_corpus(pts) if pts else []
    else:
        existing = load_corpus(existing_corpus) if Path(existing_corpus).exists() else []
    dedupe = DedupeIndex(existing)

    accepted_records: list[BenchmarkRecord] = []
    rejected_schema: list[dict] = []
    rejected_dedupe: list[dict] = []
    rejected_quality: list[dict] = []
    doc_counter = 0

    for line_no, raw_line in enumerate(export_jsonl.read_text(encoding="utf-8").splitlines(), start=1):
        if not raw_line.strip():
            continue
        raw = json.loads(raw_line)
        errs = validate_export_record(raw)
        if errs:
            rejected_schema.append({"line": line_no, "story_id": raw.get("story_id"), "errors": errs})
            continue

        lang = normalize_language_code(str(raw["language"]))
        assert lang is not None
        tier = int(raw["reading_level"])
        doc_id = f"sw_{raw['story_id']}"
        pages = _extract_pages_text(raw)
        full_text = " ".join(pages)
        root_id = str(raw.get("original_story_id") or raw.get("derivation_root_id") or raw["story_id"])
        en_title = str(raw.get("english_title") or raw.get("original_title") or (raw["title"] if lang == "en" else ""))

        decision = dedupe.check_and_register(
            lang=lang,
            doc_id=doc_id,
            title=str(raw["title"]),
            full_text=full_text,
            en_title=en_title,
            root_story_id=root_id,
            source_platform=str(raw.get("source_platform", "storyweaver")),
        )
        if decision.duplicate:
            rejected_dedupe.append({
                "line": line_no,
                "story_id": raw["story_id"],
                "stage": decision.stage,
                "matched_ref": decision.matched_ref,
            })
            continue

        author_str, source_url, attribution = build_attribution(raw)
        stats = analyze_text(full_text, language=lang)
        if stats.word_count < min_words or stats.script_purity < min_purity:
            rejected_quality.append({
                "line": line_no,
                "story_id": raw["story_id"],
                "word_count": stats.word_count,
                "script_purity": round(stats.script_purity, 3),
            })
            continue

        doc_counter += 1
        rec = build_record(
            record_id=f"{lang}-sw-export-{raw['story_id']}-p01",
            language=lang,
            text=full_text,
            difficulty_tier=tier,
            raw_source_level=f"level_{tier}",
            label_basis="pratham_reading_level",
            domain="children_fiction",
            source_name="Pratham Books StoryWeaver (bulk export)",
            source_doc_id=doc_id,
            source_title=str(raw["title"]).strip(),
            source_url=source_url,
            author=author_str,
            license_name="CC BY 4.0",
            attribution=attribution,
            parallel_group_id=decision.resolved_parallel_group_id or f"pb:{root_id}",
        )
        accepted_records.append(rec)

    if accepted_records:
        accepted_records = assign_grouped_splits(accepted_records, seed=42)

    audit_res = audit_corpus(accepted_records, min_words=min_words, min_purity=min_purity) if accepted_records else None
    summary = {
        "accepted_records": len(accepted_records),
        "accepted_docs": doc_counter,
        "accepted_by_lang": dict(sorted(Counter(r.language for r in accepted_records).items())),
        "rejected_schema_or_license": len(rejected_schema),
        "rejected_dedupe": len(rejected_dedupe),
        "rejected_quality": len(rejected_quality),
        "audit_passed": audit_res.passed if audit_res else True,
        "audit_errors": audit_res.errors if audit_res else [],
        "rejected_details": {
            "schema_or_license": rejected_schema,
            "dedupe": rejected_dedupe,
            "quality": rejected_quality,
        },
    }
    return accepted_records, summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate & dry-run a StoryWeaver CC-BY bulk export JSONL")
    parser.add_argument("--export-jsonl", required=True)
    parser.add_argument(
        "--existing-corpus",
        nargs="+",
        default=[str(ROOT / "data" / "storyweaver.jsonl"), str(ROOT / "data" / "wikipedia.jsonl")],
    )
    parser.add_argument("--out-staged-jsonl", default=None, help="Optional staging output path (never mutates shipped data)")
    args = parser.parse_args()

    recs, summary = process_bulk_export(
        Path(args.export_jsonl),
        [Path(p) for p in args.existing_corpus] if args.existing_corpus else None,
    )
    if args.out_staged_jsonl and recs:
        save_corpus(recs, args.out_staged_jsonl)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0 if summary["audit_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

