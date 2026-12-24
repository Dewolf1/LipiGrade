"""Benchmark dataset schema, anti-leakage grouped splitting, and quality/licensing audits."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import random
from typing import Iterable

from indicread.scripts import SUPPORTED_LANGUAGES, analyze_text, normalize_text

ALLOWED_LICENSES: frozenset[str] = frozenset(
    {
        "CC BY 4.0",
        "CC-BY-4.0",
        "CC BY-SA 4.0",
        "CC-BY-SA-4.0",
        "CC BY-SA 3.0",
        "Public Domain",
        "CC0 1.0",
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

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> BenchmarkRecord:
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


def load_corpus(path: str | Path, language: str | None = None, split: str | None = None) -> list[BenchmarkRecord]:
    """Load BenchmarkRecord entries from a JSONL file, optionally filtering by language/split."""
    records: list[BenchmarkRecord] = []
    with Path(path).open("r", encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                rec = BenchmarkRecord.from_dict(json.loads(stripped))
            except Exception as exc:
                raise ValueError(f"Invalid record at {path}:{line_no}: {exc}") from exc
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


@dataclass(frozen=True)
class AuditReport:
    """Results of running quality, licensing, and split-leakage checks on a corpus."""

    total_records: int
    languages: dict[str, int]
    splits: dict[str, int]
    tiers_by_language: dict[str, dict[int, int]]
    errors: list[str]
    warnings: list[str]

    @property
    def passed(self) -> bool:
        return len(self.errors) == 0


def audit_corpus(
    records: Iterable[BenchmarkRecord],
    min_words: int = 12,
    min_purity: float = 0.80,
) -> AuditReport:
    """Verify open licenses, attributions, passage bounds, and zero doc/text leakage across splits."""
    rec_list = list(records)
    errors: list[str] = []
    warnings: list[str] = []
    seen_ids: set[str] = set()
    doc_splits: dict[tuple[str, str], set[str]] = defaultdict(set)
    text_splits: dict[str, set[str]] = defaultdict(set)

    lang_counts: Counter[str] = Counter()
    split_counts: Counter[str] = Counter()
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
        if not rec.attribution.strip() or not rec.source_url.strip():
            errors.append(f"{rec.id}: missing attribution or source_url")
        if rec.word_count < min_words:
            warnings.append(f"{rec.id}: short passage ({rec.word_count} words < {min_words})")
        if rec.script_purity < min_purity:
            errors.append(f"{rec.id}: low script purity {rec.script_purity:.3f} < {min_purity:.2f}")

        doc_splits[(rec.language, rec.source_doc_id)].add(rec.split)
        text_hash = hashlib.sha256(normalize_text(rec.text).encode("utf-8")).hexdigest()
        text_splits[text_hash].add(f"{rec.language}:{rec.split}")

        lang_counts[rec.language] += 1
        split_counts[rec.split] += 1
        tiers_by_lang[rec.language][rec.difficulty_tier] += 1

    for (lang, doc_id), splits in doc_splits.items():
        if len(splits) > 1:
            errors.append(f"Document leakage: ({lang}, {doc_id}) appears in multiple splits {sorted(splits)}")

    for digest, tag_set in text_splits.items():
        splits_only = {t.split(":", 1)[1] for t in tag_set}
        if len(splits_only) > 1:
            errors.append(f"Duplicate text leakage across splits (sha256={digest[:10]}): {sorted(tag_set)}")

    return AuditReport(
        total_records=len(rec_list),
        languages=dict(sorted(lang_counts.items())),
        splits=dict(sorted(split_counts.items())),
        tiers_by_language={lang: dict(sorted(cnt.items())) for lang, cnt in sorted(tiers_by_lang.items())},
        errors=errors,
        warnings=warnings,
    )

