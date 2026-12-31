"""StoryWeaver bulk-export schema validator, strict CC-BY gate, 5-stage dedupe engine,
and parallel_group_id assignment pipeline.

Strictly offline: makes NO network calls and NEVER modifies frozen v0.1 corpora or weights.
Intended for validating and staging future official Pratham Books StoryWeaver JSONL exports.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import hashlib
from html.parser import HTMLParser
import json
from pathlib import Path
import re
import sys
import unicodedata
from urllib.parse import urlsplit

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
class BloomBook:
    """Offline candidate for deduplication, not a StoryWeaver export or release record."""

    language: str
    title: str
    en_title: str
    full_text: str
    reading_level: int
    doc_id: str
    source_url: str
    origin_copyright: str
    origin_contributions: str
    publisher: str
    license_type: str

    def dedupe_kwargs(self) -> dict[str, str]:
        """Pass all origin evidence to DedupeIndex.check_and_register, including publisher."""
        evidence = (self.origin_contributions, self.publisher, self.source_url)
        return dict(
            lang=self.language, doc_id=self.doc_id, title=self.title, en_title=self.en_title,
            full_text=self.full_text, source_platform="bloom", origin_copyright=self.origin_copyright,
            origin_contributions=" ".join(filter(None, evidence)),
        )


@dataclass
class _BloomScope:
    tag: str
    lang: str = ""
    story_page: bool = False
    field: str = ""
    parts: list[str] | None = None
    in_image: bool = False


class _BloomHTML(HTMLParser):
    """Collect book fields separately from target-language editables on story pages."""

    _VOID = set("area base br col embed hr img input link meta param source track wbr".split())
    _MATTER = {"bloom-frontmatter", "bloom-backmatter", "frontmatter", "backmatter",
               "frontcover", "backcover", "cover"}
    LICENSE_FIELDS = ("license", "licenseurl", "licensedescription")
    CREDIT_FIELDS = ("contributions", "originalcontributions", "credits", "author", "authors",
                     "translator", "translators", "illustrator", "acknowledgments")

    def __init__(self, lang: str) -> None:
        super().__init__()
        self.lang = lang
        self.stack = [_BloomScope("")]
        self.fields: dict[str, list[str]] = defaultdict(list)
        self.body: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        a = {key: value or "" for key, value in attrs}
        parent = self.stack[-1]
        if tag in {"script", "style", "template"} or parent.field == "skip":
            if tag not in self._VOID:
                self.stack.append(_BloomScope(tag, field="skip"))
            return
        if len(a) != len(attrs):
            raise ValueError("duplicate Bloom HTML attribute")
        lang = a.get("lang", parent.lang).lower()
        classes = set(a.get("class", "").lower().split())
        in_image = parent.in_image or tag in {"figure", "img"} or "bloom-imagecontainer" in classes
        story = parent.story_page
        if "bloom-page" in classes:
            story = not classes.intersection(self._MATTER)

        field, parts = parent.field, parent.parts
        if tag in {"div", "p", "br", "li"} and parts is not None:
            parts.append(" ")
        if "data-book" in a:
            field, parts = a["data-book"].lower(), []
            if in_image and field in {"copyright", "originalcopyright"}:
                field = "imagecopyright"
        elif field == "booktitle" and lang != parent.lang:
            parts = []
        elif not field and story and "bloom-editable" in classes and a.get("lang", "").lower() == self.lang:
            parts = self.body
            parts.append(" ")
        if "data-copyright" in a:
            self.fields["imagecopyright" if in_image else "copyright"].append(a["data-copyright"])
        self._record_metadata(tag, a, field)
        if tag not in self._VOID:
            self.stack.append(_BloomScope(tag, lang, story, field, parts, in_image))

    def _record_metadata(self, tag: str, a: dict[str, str], field: str) -> None:
        if tag == "meta" and self.stack[-1].tag in {"head", "html", ""}:
            name = a.get("name", "").lower()
            if name in {"reading-level", "reading_level"}:
                name = "readinglevel"
            self.fields[name].append(a.get("content", ""))
        if tag in {"html", "body"} or a.get("id") == "bloomDataDiv":
            for attr, key in (("data-leveledreaderlevel", "readinglevel"),
                              ("data-reading-level", "readinglevel"), ("data-license", "license")):
                if attr in a:
                    self.fields[key].append(a[attr])

        if tag in {"a", "link"} and a.get("href"):
            if field in self.LICENSE_FIELDS:
                self.fields["licenseurl"].append(a["href"])
            elif "license" in a.get("rel", "").lower().split():
                # A link outside a book license field cannot grant rights on its own.
                self.fields["licenselink"].append(a["href"])
            elif field in self.CREDIT_FIELDS or field in {
                "copyright", "originalcopyright", "imagecopyright", "publisher", "originalpublisher"
            }:
                self.fields["creditlink"].append(a["href"])

    def handle_data(self, data: str) -> None:
        scope = self.stack[-1]
        if scope.parts is not None and (scope.field or scope.lang == self.lang):
            scope.parts.append(data)

    def handle_endtag(self, tag: str) -> None:
        if tag in self._VOID:
            return
        if len(self.stack) == 1 or self.stack[-1].tag != tag:
            raise ValueError("unbalanced Bloom HTML")
        scope = self.stack.pop()
        if scope.parts is not None:
            if tag in {"div", "p", "li"}:
                scope.parts.append(" ")
            if scope.field and scope.parts is not self.stack[-1].parts:
                key = "title:" + scope.lang if scope.field == "booktitle" else scope.field
                self.fields[key].append("".join(scope.parts))


def parse_bloom_html_book(path: Path, lang: str) -> BloomBook:
    """Read one UTF-8 Bloom .htm with balanced tags, offline.

    Use bookTitle and .bloom-editable[lang] for the requested language.
    Require a CC BY 4.0 label or canonical URL in book license metadata and
    one readingLevel (1..4 or Level 1..4, including data-leveledreaderlevel).
    Raise ValueError for missing or conflicting evidence. Free-form license
    notes require manual review. Without bookId or sourceUrl, the file path
    identifies this local candidate only. Never synthesize a public URL.
    """
    language = normalize_language_code(lang)
    if language not in SUPPORTED_LANGUAGES:
        raise ValueError("unsupported Bloom language")
    parser = _BloomHTML(language)
    parser.feed(path.read_text(encoding="utf-8-sig"))
    parser.close()
    if len(parser.stack) != 1:
        raise ValueError("unclosed Bloom HTML tags")

    def values(*keys: str) -> list[str]:
        items = (" ".join(v.split()) for k in keys for v in parser.fields[k])
        return list(dict.fromkeys(v for v in items if v))

    def single(key: str) -> str:
        items = values(key)
        if len(items) > 1:
            raise ValueError(f"conflicting Bloom {key}")
        return items[0] if items else ""

    by_40 = r"(?i:CC[ _-]BY[ _-]4\.0)|https?://creativecommons\.org/licenses/by/4\.0/?"
    licenses = values(*parser.LICENSE_FIELDS)
    if not licenses or not all(
        re.fullmatch(by_40, value)
        for value in licenses + values("licenselink")
    ):
        raise ValueError("Bloom license must be explicit CC BY 4.0")

    # Supplemental notices may contradict a valid URL. They never grant a license.
    notices = values("copyright", "originalcopyright", *parser.CREDIT_FIELDS)
    # Allow a matching declaration at the end of a notice. Any other license
    # marker, including one in a credit link, needs manual review.
    matching = re.compile(r"(?:^|[.,;:(]\s*)(?i:(?:book )?licen[cs]e:?\s+)?(?:" + by_40 + r")[.)]?$")
    marker = re.compile(
        r"\ball rights reserved\b|\bpublic domain\b|\bCC(?:0|BY|\b|_)|creative\s*commons|\blicen[cs]e", re.I
    )
    if values("licensenotes") or any(
        marker.search(matching.sub("", value)) for value in notices + values("creditlink")
    ):
        raise ValueError("Bloom notices require review before accepting CC BY 4.0")

    levels = set()
    for value in values("readinglevel"):
        match = re.fullmatch(r"(?:level[ _-])?([1-4])", value, re.I)
        if not match:
            raise ValueError("invalid Bloom reading_level")
        levels.add(int(match[1]))
    if len(levels) != 1:
        raise ValueError("missing or conflicting Bloom reading_level")

    title = single("title:" + language)
    text = " ".join("".join(parser.body).split())
    if not title or not text:
        raise ValueError("missing target-language Bloom title or story text")
    if not notices:
        raise ValueError("missing Bloom attribution")
    url = single("sourceurl")
    if url:
        source = urlsplit(url)
        if (source.scheme not in {"http", "https"} or not source.hostname
                or " " in url or source.username is not None):
            raise ValueError("invalid Bloom source URL")
    return BloomBook(
        language=language, title=title, en_title=single("title:en"), full_text=text,
        reading_level=levels.pop(), license_type="CC BY 4.0",
        doc_id=single("bookid") or url or str(path), source_url=url,
        origin_copyright=" ".join(values("copyright", "originalcopyright", "imagecopyright")),
        origin_contributions=" ".join(values(*parser.CREDIT_FIELDS, "creditlink")),
        publisher=" ".join(values("publisher", "originalpublisher")),
    )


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

