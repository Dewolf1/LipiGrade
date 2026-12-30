"""Benchmark dataset schema, anti-leakage grouped splitting, and quality/licensing audits."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import random
from typing import Iterable, Sequence

from indicread.scripts import SUPPORTED_LANGUAGES, analyze_text, normalize_text

DEFAULT_CORPUS_PATHS: tuple[Path, ...] = (
    Path("data/storyweaver.jsonl"),
    Path("data/wikipedia.jsonl"),
)

_LEGACY_SPLIT_FILENAMES: dict[str, tuple[str, ...]] = {
    "benchmark.jsonl": ("storyweaver.jsonl", "wikipedia.jsonl"),
    "fresh_holdout.jsonl": ("fresh_holdout_storyweaver.jsonl", "fresh_holdout_wikipedia.jsonl"),
}

ALLOWED_LICENSES: frozenset[str] = frozenset(
    {
        "CC BY 4.0",
        "CC-BY-4.0",
        "CC BY-SA 4.0",
        "CC-BY-SA-4.0",
        "CC BY-SA 3.0",
    }
)

VALID_SPLITS: frozenset[str] = frozenset({"train", "dev", "test"})

TIER_TO_GRADE_BAND: dict[int, str] = {
    1: "Foundational / Emergent (approx. Class 1-2)",
    2: "Early Primary (approx. Class 3-4)",
    3: "Upper Primary / Independent (approx. Class 5-6)",
    4: "Middle / Proficient (approx. Class 7-8)",
    5: "Secondary & Formal Prose (approx. Class 9-12+)",
}


@dataclass(frozen=True)
class BenchmarkRecord:
    """One validated, openly licensed passage in the IndicRead benchmark."""

    id: str
    language: str
    script: str
    text: str
    difficulty_tier: int
    raw_source_level: str
    label_basis: str
    approx_grade_band: str
    domain: str
    source_name: str
    source_doc_id: str
    source_title: str
    source_url: str
    author: str
    license: str
    attribution: str
    split: str
    word_count: int
    sentence_count: int
    script_purity: float
    parallel_group_id: str | None = None
    revision_id: str | None = None
    page_history_url: str | None = None
    retrieved_at: str | None = None

    def to_dict(self) -> dict:
        d = asdict(self)
        for opt_k in ("revision_id", "page_history_url", "retrieved_at"):
            if d.get(opt_k) is None:
                d.pop(opt_k, None)
        return d

    @classmethod
    def from_dict(cls, data: dict) -> BenchmarkRecord:
        rev = data.get("revision_id")
        hist = data.get("page_history_url")
        ret = data.get("retrieved_at")
        return cls(
            id=str(data["id"]),
            language=str(data["language"]),
            script=str(data["script"]),
            text=str(data["text"]),
            difficulty_tier=int(data["difficulty_tier"]),
            raw_source_level=str(data["raw_source_level"]),
            label_basis=str(data["label_basis"]),
            approx_grade_band=str(data["approx_grade_band"]),
            domain=str(data["domain"]),
            source_name=str(data["source_name"]),
            source_doc_id=str(data["source_doc_id"]),
            source_title=str(data["source_title"]),
            source_url=str(data["source_url"]),
            author=str(data["author"]),
            license=str(data["license"]),
            attribution=str(data["attribution"]),
            split=str(data["split"]),
            word_count=int(data["word_count"]),
            sentence_count=int(data["sentence_count"]),
            script_purity=float(data["script_purity"]),
            parallel_group_id=data.get("parallel_group_id"),
            revision_id=str(rev).strip() if rev is not None and str(rev).strip() else None,
            page_history_url=str(hist).strip() if hist is not None and str(hist).strip() else None,
            retrieved_at=str(ret).strip() if ret is not None and str(ret).strip() else None,
        )


def build_record(
    *,
    record_id: str,
    language: str,
    text: str,
    difficulty_tier: int,
    raw_source_level: str,
    label_basis: str,
    domain: str,
    source_name: str,
    source_doc_id: str,
    source_title: str,
    source_url: str,
    author: str,
    license_name: str,
    attribution: str,
    split: str = "train",
    parallel_group_id: str | None = None,
) -> BenchmarkRecord:
    """Create a normalized BenchmarkRecord with computed structural counts."""
    if language not in SUPPORTED_LANGUAGES:
        raise ValueError(f"Unsupported language {language!r}")
    if difficulty_tier not in TIER_TO_GRADE_BAND:
        raise ValueError(f"difficulty_tier must be 1..5, got {difficulty_tier}")
    norm_text = normalize_text(text)
    analysis = analyze_text(norm_text, language=language)
    return BenchmarkRecord(
        id=record_id,
        language=language,
        script=analysis.script_name,
        text=norm_text,
        difficulty_tier=difficulty_tier,
        raw_source_level=raw_source_level,
        label_basis=label_basis,
        approx_grade_band=TIER_TO_GRADE_BAND[difficulty_tier],
        domain=domain,
        source_name=source_name,
        source_doc_id=source_doc_id,
        source_title=source_title,
        source_url=source_url,
        author=author or "Unknown / Community contributors",
        license=license_name,
        attribution=attribution,
        split=split,
        word_count=analysis.word_count,
        sentence_count=analysis.sentence_count,
        script_purity=round(analysis.script_purity, 4),
        parallel_group_id=parallel_group_id,
    )


def assign_grouped_splits(
    records: Iterable[BenchmarkRecord],
    train_ratio: float = 0.60,
    dev_ratio: float = 0.15,
    seed: int = 42,
) -> list[BenchmarkRecord]:
    """Assign train/dev/test splits grouped strictly by (language, source_doc_id).

    Stratifies within each (language, difficulty_tier) bucket while guaranteeing that
    all passages sharing a source_doc_id land in the exact same split.
    """
    rec_list = list(records)
    # First map each (language, source_doc_id) to its primary tier so doc groups stay intact
    doc_buckets: dict[tuple[str, str], list[BenchmarkRecord]] = defaultdict(list)
    for rec in rec_list:
        doc_buckets[(rec.language, rec.source_doc_id)].append(rec)

    stratified_docs: dict[tuple[str, int], list[tuple[str, str]]] = defaultdict(list)
    for doc_key, items in doc_buckets.items():
        tier_counts = Counter(item.difficulty_tier for item in items)
        primary_tier = tier_counts.most_common(1)[0][0]
        stratified_docs[(doc_key[0], primary_tier)].append(doc_key)

    rng = random.Random(seed)
    doc_to_split: dict[tuple[str, str], str] = {}
    for _stratum, doc_keys in sorted(stratified_docs.items()):
        # Deterministic ordering before seeded shuffle
        ordered = sorted(doc_keys)
        rng.shuffle(ordered)
        n = len(ordered)
        if n == 1:
            doc_to_split[ordered[0]] = "train"
            continue
        if n == 2:
            doc_to_split[ordered[0]] = "train"
            doc_to_split[ordered[1]] = "test"
            continue
        n_test = max(1, round(n * (1.0 - train_ratio - dev_ratio)))
        n_dev = max(1, round(n * dev_ratio)) if n >= 5 else 0
        n_train = max(1, n - n_test - n_dev)
        if n_train + n_dev + n_test > n:
            n_train = max(1, n - n_test)
            n_dev = 0
        for idx, dk in enumerate(ordered):
            if idx < n_train:
                doc_to_split[dk] = "train"
            elif idx < n_train + n_dev:
                doc_to_split[dk] = "dev"
            else:
                doc_to_split[dk] = "test"

    updated: list[BenchmarkRecord] = []
    for rec in rec_list:
        split = doc_to_split[(rec.language, rec.source_doc_id)]
        data = rec.to_dict()
        data["split"] = split
        updated.append(BenchmarkRecord.from_dict(data))
    return updated


def resolve_corpus_paths(path: str | Path | Sequence[str | Path] | None = None) -> list[Path]:
    """Resolve a corpus path, directory, legacy split alias, or path sequence into JSONL files."""
    if path is None:
        raw_items: list[str | Path] = list(DEFAULT_CORPUS_PATHS)
    elif isinstance(path, (str, Path)):
        raw_items = [path]
    else:
        raw_items = list(path)

    resolved: list[Path] = []
    seen: set[Path] = set()
    for item in raw_items:
        p = Path(item)
        if p.is_dir():
            sw = p / "storyweaver.jsonl"
            wp = p / "wikipedia.jsonl"
            candidates = [sw, wp] if (sw.exists() and wp.exists()) else sorted(p.glob("*.jsonl"))
        elif p.exists():
            candidates = [p]
        elif p.name in _LEGACY_SPLIT_FILENAMES:
            siblings = [p.parent / name for name in _LEGACY_SPLIT_FILENAMES[p.name] if (p.parent / name).exists()]
            if not siblings:
                raise FileNotFoundError(f"Corpus file not found: {p}")
            candidates = siblings
        else:
            raise FileNotFoundError(f"Corpus file not found: {p}")

        for c in candidates:
            key = c.resolve()
            if key not in seen:
                seen.add(key)
                resolved.append(c)
    return resolved


def load_corpus(
    path: str | Path | Sequence[str | Path] | None = None,
    language: str | None = None,
    split: str | None = None,
) -> list[BenchmarkRecord]:
    """Load BenchmarkRecord entries from one or more JSONL files (default: split SW + Wikipedia)."""
    records: list[BenchmarkRecord] = []
    for file_path in resolve_corpus_paths(path):
        with file_path.open("r", encoding="utf-8") as fh:
            for line_no, line in enumerate(fh, start=1):
                stripped = line.strip()
                if not stripped:
                    continue
                try:
                    rec = BenchmarkRecord.from_dict(json.loads(stripped))
                except Exception as exc:
                    raise ValueError(f"Invalid record at {file_path}:{line_no}: {exc}") from exc
                if language is not None and rec.language != language:
                    continue
                if split is not None and rec.split != split:
                    continue
                records.append(rec)
    return records


def save_corpus(records: Iterable[BenchmarkRecord], path: str | Path) -> None:
    """Write BenchmarkRecord entries to a UTF-8 JSONL file."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec.to_dict(), ensure_ascii=False) + "\n")


def is_wikipedia_record(rec: BenchmarkRecord) -> bool:
    """Return True if record originates from Wikipedia / CC BY-SA encyclopedic tier."""
    return (
        rec.domain == "encyclopedic_informational"
        or "wikipedia" in rec.source_name.lower()
        or "CC BY-SA" in rec.license
    )


def check_wikipedia_attribution(records: Iterable[BenchmarkRecord]) -> dict:
    """Verify title, URL, revision_id, page_history_url, and retrieved_at across Wikipedia records."""
    missing_title: list[str] = []
    missing_url: list[str] = []
    missing_revision_id: list[str] = []
    missing_page_history_url: list[str] = []
    missing_retrieved_at: list[str] = []
    by_lang: dict[str, dict[str, int]] = {}
    total = 0
    complete = 0

    for rec in records:
        if not is_wikipedia_record(rec):
            continue
        total += 1
        lang_bucket = by_lang.setdefault(
            rec.language,
            {
                "total": 0,
                "missing_title": 0,
                "missing_url": 0,
                "missing_revision_id": 0,
                "missing_page_history_url": 0,
                "missing_retrieved_at": 0,
            },
        )
        lang_bucket["total"] += 1

        has_title = bool(rec.source_title.strip())
        has_url = bool(rec.source_url.strip()) and rec.source_url.startswith(("http://", "https://"))
        has_rev = bool(rec.revision_id and rec.revision_id.strip())
        has_hist = bool(
            (rec.page_history_url and rec.page_history_url.strip() and "action=history" in rec.page_history_url)
            or "action=history" in rec.attribution
        )
        has_ret = bool(rec.retrieved_at and rec.retrieved_at.strip())
        if not has_title:
            missing_title.append(rec.id)
            lang_bucket["missing_title"] += 1
        if not has_url:
            missing_url.append(rec.id)
            lang_bucket["missing_url"] += 1
        if not has_rev:
            missing_revision_id.append(rec.id)
            lang_bucket["missing_revision_id"] += 1
        if not has_hist:
            missing_page_history_url.append(rec.id)
            lang_bucket["missing_page_history_url"] += 1
        if not has_ret:
            missing_retrieved_at.append(rec.id)
            lang_bucket["missing_retrieved_at"] += 1
        if has_title and has_url and has_rev and has_hist and has_ret:
            complete += 1

    return {
        "total_wikipedia_records": total,
        "complete_records": complete,
        "missing_title": missing_title,
        "missing_url": missing_url,
        "missing_revision_id": missing_revision_id,
        "missing_page_history_url": missing_page_history_url,
        "missing_retrieved_at": missing_retrieved_at,
        "missing_counts_by_lang": dict(sorted(by_lang.items())),
    }


@dataclass(frozen=True)
class AuditReport:
    """Results of running quality, licensing, attribution, and split-leakage checks on a corpus."""

    total_records: int
    languages: dict[str, int]
    splits: dict[str, int]
    tiers_by_language: dict[str, dict[int, int]]
    errors: list[str]
    warnings: list[str]
    licenses: dict[str, int] | None = None
    wikipedia_audit: dict | None = None

    @property
    def passed(self) -> bool:
        return len(self.errors) == 0


def audit_corpus(
    records: Iterable[BenchmarkRecord],
    min_words: int = 12,
    min_purity: float = 0.80,
    expected_license: str | None = None,
    release: bool = False,
) -> AuditReport:
    """Verify open licenses, attributions, Wikipedia metadata, and zero split leakage."""
    rec_list = list(records)
    errors: list[str] = []
    warnings: list[str] = []
    seen_ids: set[str] = set()
    doc_splits: dict[tuple[str, str], set[str]] = defaultdict(set)
    text_splits: dict[str, set[str]] = defaultdict(set)

    lang_counts: Counter[str] = Counter()
    split_counts: Counter[str] = Counter()
    license_counts: Counter[str] = Counter()
    tiers_by_lang: dict[str, Counter[int]] = defaultdict(Counter)

    for rec in rec_list:
        if rec.id in seen_ids:
            errors.append(f"Duplicate record id: {rec.id}")
        seen_ids.add(rec.id)

        if rec.language not in SUPPORTED_LANGUAGES:
            errors.append(f"{rec.id}: unsupported language {rec.language!r}")
        if rec.difficulty_tier not in TIER_TO_GRADE_BAND:
            errors.append(f"{rec.id}: invalid difficulty_tier {rec.difficulty_tier}")
        if rec.split not in VALID_SPLITS:
            errors.append(f"{rec.id}: invalid split {rec.split!r}")
        if rec.license not in ALLOWED_LICENSES:
            errors.append(f"{rec.id}: non-open or unrecognized license {rec.license!r}")
        if expected_license is not None and rec.license != expected_license:
            errors.append(f"{rec.id}: mixed license {rec.license!r} inside file requiring {expected_license!r}")
        if not rec.attribution.strip() or not rec.source_url.strip():
            errors.append(f"{rec.id}: missing attribution or source_url")
        if release and (not rec.author.strip() or not rec.source_title.strip() or not rec.source_doc_id.strip()):
            errors.append(f"{rec.id}: release audit requires author, source_title, and source_doc_id")
        if rec.word_count < min_words:
            warnings.append(f"{rec.id}: short passage ({rec.word_count} words < {min_words})")
        if rec.script_purity < min_purity:
            errors.append(f"{rec.id}: low script purity {rec.script_purity:.3f} < {min_purity:.2f}")

        doc_splits[(rec.language, rec.source_doc_id)].add(rec.split)
        text_hash = hashlib.sha256(normalize_text(rec.text).encode("utf-8")).hexdigest()
        text_splits[text_hash].add(f"{rec.language}:{rec.split}")

        lang_counts[rec.language] += 1
        split_counts[rec.split] += 1
        license_counts[rec.license] += 1
        tiers_by_lang[rec.language][rec.difficulty_tier] += 1

    for (lang, doc_id), splits in doc_splits.items():
        if len(splits) > 1:
            errors.append(f"Document leakage: ({lang}, {doc_id}) appears in multiple splits {sorted(splits)}")

    for digest, tag_set in text_splits.items():
        splits_only = {t.split(":", 1)[1] for t in tag_set}
        if len(splits_only) > 1:
            errors.append(f"Duplicate text leakage across splits (sha256={digest[:10]}): {sorted(tag_set)}")

    wiki_audit = check_wikipedia_attribution(rec_list)
    if wiki_audit["total_wikipedia_records"] > 0:
        for rid in wiki_audit["missing_title"]:
            errors.append(f"{rid}: Wikipedia record missing source_title")
        for rid in wiki_audit["missing_url"]:
            errors.append(f"{rid}: Wikipedia record missing valid source_url")
        n_wp = wiki_audit["total_wikipedia_records"]
        n_rev = len(wiki_audit["missing_revision_id"])
        n_hist = len(wiki_audit["missing_page_history_url"])
        n_ret = len(wiki_audit["missing_retrieved_at"])
        if n_rev or n_hist or n_ret:
            msg = (
                f"Wikipedia attribution incomplete: {n_rev}/{n_wp} missing revision_id, "
                f"{n_hist}/{n_wp} missing page_history_url, {n_ret}/{n_wp} missing retrieved_at"
            )
            if release:
                errors.append(msg)
                for rid in wiki_audit["missing_revision_id"][:10]:
                    errors.append(f"{rid}: missing revision_id")
                for rid in wiki_audit["missing_page_history_url"][:10]:
                    errors.append(f"{rid}: missing page_history_url")
                for rid in wiki_audit["missing_retrieved_at"][:10]:
                    errors.append(f"{rid}: missing retrieved_at")
            else:
                warnings.append(msg)

    return AuditReport(
        total_records=len(rec_list),
        languages=dict(sorted(lang_counts.items())),
        splits=dict(sorted(split_counts.items())),
        tiers_by_language={lang: dict(sorted(cnt.items())) for lang, cnt in sorted(tiers_by_lang.items())},
        errors=errors,
        warnings=warnings,
        licenses=dict(sorted(license_counts.items())),
        wikipedia_audit=wiki_audit,
    )


def audit_corpus_files(
    paths: str | Path | Sequence[str | Path] | None = None,
    min_words: int = 12,
    min_purity: float = 0.80,
    release: bool = False,
) -> AuditReport:
    """Audit split corpus files for per-file license isolation plus combined split/attribution integrity."""
    resolved = resolve_corpus_paths(paths)
    all_records: list[BenchmarkRecord] = []
    per_file_errors: list[str] = []

    for fp in resolved:
        recs = load_corpus(fp)
        all_records.extend(recs)
        lname = fp.name.lower()
        expected: str | None = None
        if "storyweaver" in lname:
            expected = "CC BY 4.0"
        elif "wikipedia" in lname:
            expected = "CC BY-SA 4.0"
        if expected is not None:
            for r in recs:
                if r.license != expected:
                    per_file_errors.append(f"{fp.name}:{r.id}: expected {expected!r}, found {r.license!r}")

    combined = audit_corpus(all_records, min_words=min_words, min_purity=min_purity, release=release)
    return AuditReport(
        total_records=combined.total_records,
        languages=combined.languages,
        splits=combined.splits,
        tiers_by_language=combined.tiers_by_language,
        errors=per_file_errors + combined.errors,
        warnings=combined.warnings,
        licenses=combined.licenses,
        wikipedia_audit=combined.wikipedia_audit,
    )

