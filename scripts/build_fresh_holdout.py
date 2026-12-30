"""Build a strictly disjoint fresh holdout corpus (`data/fresh_holdout.jsonl`).

Includes ONLY:
1. Remaining `[CC-BY]` Pratham Books StoryWeaver stories in `global-asp/pb-source` NOT in
   `data/benchmark.jsonl`, verified with strict slug/title matching against StoryWeaver's
   official level metadata (excluding `[Public Domain]`, `CC-BY-NC`, `CC-BY-ND`).
2. Brand-new canonical Wikipedia topics (`CC BY-SA 4.0`) disjoint from `data/benchmark.jsonl`
   by pageid, `parallel_group_id`, and normalized text SHA-256.
"""

from __future__ import annotations

from collections import Counter
from difflib import SequenceMatcher
import hashlib
import json
from pathlib import Path
import re
import sys
import time
import unicodedata

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import build_corpus as bc
from indicread.dataset import audit_corpus, build_record, load_corpus, save_corpus
from indicread.scripts import normalize_text

FRESH_WIKI_TOPICS = [
    "Osmosis",
    "Cellular_respiration",
    "Digestion",
    "Circulatory_system",
    "Kidney",
    "Liver",
    "Skeleton",
    "Nervous_system",
    "Genetics",
    "Chromosome",
    "Polymer",
    "Catalysis",
    "Electrolysis",
    "Refraction",
    "Electromagnetism",
    "Radioactive_decay",
    "Telescope",
    "Microscope",
    "Penicillin",
    "Biotechnology",
    "Nanotechnology",
    "Robotics",
    "Machine_learning",
    "Lunar_eclipse",
    "Comet",
    "Asteroid",
    "Milky_Way",
    "Black_hole",
    "Tide",
    "Deforestation",
    "Ozone_layer",
    "Soil_erosion",
    "Coral_reef",
    "Sovereignty",
    "Secularism",
    "Social_justice",
    "World_Health_Organization",
    "UNESCO",
    "Chola_dynasty",
    "Vijayanagara_Empire",
    "Subhas_Chandra_Bose",
    "Vallabhbhai_Patel",
    "Jawaharlal_Nehru",
    "Kalidasa",
    "Kabir",
    "Thiruvalluvar",
]


def _norm_title(s: str) -> str:
    s = unicodedata.normalize("NFC", s or "").lower()
    return re.sub(r"[\s_\-:;,.!?।\'\"“”‘’()\[\]]+", "", s)


def _match_unmatched_storyweaver(
    lang_code: str,
    title: str,
    pb_slug: str,
    author: str,
) -> dict | None:
    """Strictly verify a StoryWeaver match by slug or high-confidence title similarity."""
    candidates: list[dict] = []
    for sw_lang in bc.LANG_TO_STORYWEAVER[lang_code]:
        for q in (pb_slug.replace("-", " "), title):
            if not q:
                continue
            resp = bc.SESSION.get(
                "https://storyweaver.org.in/api/v1/books-search",
                params={"languages[]": sw_lang, "query": q, "per_page": 15},
                timeout=15,
            )
            if resp.status_code == 200:
                candidates.extend(resp.json().get("data", []))
            time.sleep(0.08)

    best_item = None
    best_score = 0.0
    for item in candidates:
        if str(item.get("level", "")) not in {"1", "2", "3", "4"}:
            continue
        sw_slug = (item.get("slug") or "").split("-", 1)[1] if "-" in (item.get("slug") or "") else ""
        s_slug = SequenceMatcher(None, pb_slug, sw_slug).ratio() if sw_slug else 0.0
        s_title = SequenceMatcher(None, _norm_title(title), _norm_title(item.get("title", ""))).ratio()
        score = max(s_slug, s_title)
        # Strict match: avoid false hits from partial word overlap
        if (s_slug >= 0.85 or s_title >= 0.85 or (s_slug >= 0.78 and s_title >= 0.72)) and score > best_score:
            best_score = score
            best_item = item
    return best_item


def main() -> int:
    existing_records = load_corpus(ROOT / "data" / "benchmark.jsonl")
    existing_doc_ids = {(r.language, r.source_doc_id) for r in existing_records}
    existing_parallel = {r.parallel_group_id for r in existing_records if r.parallel_group_id}
    existing_hashes = {hashlib.sha256(normalize_text(r.text).encode("utf-8")).hexdigest() for r in existing_records}

    cache_dir = ROOT / ".cache" / "indicread"
    pb_dir = bc.download_pb_source(cache_dir)

    fresh_records = []
    seen_hashes = set(existing_hashes)
    sw_counts: dict[str, dict[int, int]] = {}
    excluded_non_ccby: list[str] = []

    # 1. Fresh StoryWeaver books from pb-source (strict CC-BY only, strictly disjoint doc_id)
    for lang_code in bc.TARGET_LANGUAGES:
        lang_dir = pb_dir / lang_code
        if not lang_dir.exists():
            continue
        tier_cnt: Counter[int] = Counter()
        files = sorted(f for f in lang_dir.glob("*.md") if f.name.lower() != "readme.md")
        for md_path in files:
            doc_id = f"sw_{lang_code}_{md_path.stem}"
            if (lang_code, doc_id) in existing_doc_ids:
                continue
            raw_md = md_path.read_text(encoding="utf-8")
            m_lic = re.search(r"^[*-]\s*License\s*:\s*(.+)$", raw_md, flags=re.I | re.M)
            lic_raw = m_lic.group(1).strip() if m_lic else ""
            if "CC-BY" not in lic_raw.upper() or "NC" in lic_raw.upper() or "ND" in lic_raw.upper():
                excluded_non_ccby.append(f"{lang_code}/{md_path.name}: {lic_raw}")
                continue
            parsed = bc.parse_pb_markdown(raw_md)
            if not parsed:
                continue
            pb_slug = md_path.stem.split("_", 1)[1] if "_" in md_path.stem else md_path.stem
            sw_item = _match_unmatched_storyweaver(lang_code, parsed["title"], pb_slug, parsed["author"])
            if sw_item is None:
                continue

            level = int(sw_item["level"])
            slug = sw_item.get("slug") or str(sw_item.get("id"))
            source_url = f"https://storyweaver.org.in/en/stories/{slug}"
            authors_meta = sw_item.get("authors") or []
            author_names = ", ".join(a.get("name", "") for a in authors_meta if a.get("name")) or parsed["author"]
            attribution = (
                f"'{parsed['title']}' by {author_names}, published by Pratham Books on StoryWeaver "
                f"({source_url}), licensed under CC BY 4.0."
            )
            prefix = md_path.stem.split("_", 1)[0]
            parallel_id = f"pb:{prefix}" if prefix.isdigit() else None
            passages = bc.chunk_story_pages(parsed["pages"], language=lang_code, tier=level, max_passages=3)
            for idx, text in enumerate(passages, start=1):
                digest = hashlib.sha256(normalize_text(text).encode("utf-8")).hexdigest()
                if digest in seen_hashes:
                    continue
                rec = build_record(
                    record_id=f"fh-{lang_code}-sw-{md_path.stem}-p{idx:02d}",
                    language=lang_code,
                    text=text,
                    difficulty_tier=level,
                    raw_source_level=f"storyweaver_level_{level}",
                    label_basis="pratham_reading_level",
                    domain="children_fiction",
                    source_name="Pratham Books StoryWeaver (pb-source)",
                    source_doc_id=doc_id,
                    source_title=parsed["title"],
                    source_url=source_url,
                    author=author_names,
                    license_name="CC BY 4.0",
                    attribution=attribution,
                    split="test",
                    parallel_group_id=parallel_id,
                )
                if rec.script_purity < 0.82:
                    continue
                seen_hashes.add(digest)
                fresh_records.append(rec)
                tier_cnt[level] += 1
        sw_counts[lang_code] = dict(sorted(tier_cnt.items()))

    # 2. Fresh Wikipedia Tier 5 topics (disjoint from benchmark.jsonl)
    fresh_cache_ll = cache_dir / "fresh_wiki_langlinks.json"
    if fresh_cache_ll.exists():
        ll_payload = json.loads(fresh_cache_ll.read_text(encoding="utf-8"))
        titles_by_lang = ll_payload["titles"]
        en_map_by_lang = ll_payload["en_map"]
    else:
        titles_by_lang = {}
        en_map_by_lang = {}
        for lang in bc.TARGET_LANGUAGES:
            titles_by_lang[lang] = []
            en_map_by_lang[lang] = {}
            for start in range(0, len(FRESH_WIKI_TOPICS), 20):
                batch = FRESH_WIKI_TOPICS[start : start + 20]
                data = bc._get_json_with_retry(
                    "https://en.wikipedia.org/w/api.php",
                    params={
                        "action": "query",
                        "titles": "|".join(batch),
                        "prop": "langlinks",
                        "lllang": lang,
                        "lllimit": 500,
                        "format": "json",
                    },
                    timeout=20,
                )
                for page in data.get("query", {}).get("pages", {}).values():
                    en_title = page.get("title", "").replace(" ", "_")
                    if f"wp:{en_title}" in existing_parallel:
                        continue
                    for link in page.get("langlinks", []):
                        if link.get("lang") == lang:
                            local_title = link["*"]
                            titles_by_lang[lang].append(local_title)
                            en_map_by_lang[lang][local_title] = en_title
                time.sleep(0.4)
            titles_by_lang[lang] = list(dict.fromkeys(titles_by_lang[lang]))
        fresh_cache_ll.write_text(
            json.dumps({"titles": titles_by_lang, "en_map": en_map_by_lang}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    wp_counts: dict[str, int] = {}
    for lang_code in bc.TARGET_LANGUAGES:
        cache_ext = cache_dir / f"fresh_wiki_extracts_{lang_code}.json"
        if cache_ext.exists():
            pages_data = json.loads(cache_ext.read_text(encoding="utf-8"))
        else:
            pages_data = []
            titles = titles_by_lang.get(lang_code, [])
            for start in range(0, len(titles), 20):
                batch = titles[start : start + 20]
                data = bc._get_json_with_retry(
                    f"https://{lang_code}.wikipedia.org/w/api.php",
                    params={
                        "action": "query",
                        "titles": "|".join(batch),
                        "prop": "extracts|info|pageprops",
                        "ppprop": "disambiguation",
                        "exintro": 1,
                        "exlimit": 20,
                        "explaintext": 1,
                        "inprop": "url",
                        "redirects": 1,
                        "format": "json",
                    },
                    timeout=25,
                )
                for page in data.get("query", {}).get("pages", {}).values():
                    if "missing" not in page and "disambiguation" not in page.get("pageprops", {}) and page.get("extract"):
                        pages_data.append({
                            "pageid": page["pageid"],
                            "title": page["title"],
                            "fullurl": page.get("fullurl", f"https://{lang_code}.wikipedia.org/?curid={page['pageid']}"),
                            "extract": page["extract"],
                        })
                time.sleep(0.4)
            cache_ext.write_text(json.dumps(pages_data, ensure_ascii=False), encoding="utf-8")

        cnt = 0
        for page in pages_data:
            if cnt >= 30:
                break
            doc_id = f"wp_{lang_code}_{page['pageid']}"
            if (lang_code, doc_id) in existing_doc_ids:
                continue
            en_topic = en_map_by_lang.get(lang_code, {}).get(page["title"])
            parallel_id = f"wp:{en_topic}" if en_topic else None
            if parallel_id and parallel_id in existing_parallel:
                continue
            for idx, text in enumerate(bc._clean_wiki_paragraphs(page["extract"], language=lang_code, max_passages=2), start=1):
                if cnt >= 30:
                    break
                digest = hashlib.sha256(normalize_text(text).encode("utf-8")).hexdigest()
                if digest in seen_hashes:
                    continue
                url = page["fullurl"]
                attribution = (
                    f"Wikipedia article '{page['title']}' ({url}) by Wikipedia contributors, "
                    "licensed under CC BY-SA 4.0."
                )
                rec = build_record(
                    record_id=f"fh-{lang_code}-wp-{page['pageid']}-p{idx:02d}",
                    language=lang_code,
                    text=text,
                    difficulty_tier=5,
                    raw_source_level="wikipedia_encyclopedic",
                    label_basis="wikimedia_encyclopedic_prose",
                    domain="encyclopedic_informational",
                    source_name="Wikipedia",
                    source_doc_id=doc_id,
                    source_title=page["title"],
                    source_url=url,
                    author="Wikipedia contributors",
                    license_name="CC BY-SA 4.0",
                    attribution=attribution,
                    split="test",
                    parallel_group_id=parallel_id,
                )
                seen_hashes.add(digest)
                fresh_records.append(rec)
                cnt += 1
        wp_counts[lang_code] = cnt

    out_path = ROOT / "data" / "fresh_holdout.jsonl"
    save_corpus(fresh_records, out_path)
    report = audit_corpus(fresh_records, min_words=12, min_purity=0.80)
    if not report.passed:
        raise SystemExit(f"Fresh holdout audit failed: {report.errors[:10]}")

    summary = {
        "total_passages": report.total_records,
        "languages": report.languages,
        "tiers_by_language": report.tiers_by_language,
        "storyweaver_fresh_by_tier": sw_counts,
        "wikipedia_fresh_tier5": wp_counts,
        "excluded_non_ccby": excluded_non_ccby,
        "licenses": dict(Counter(r.license for r in fresh_records)),
        "overlap_with_benchmark_docs": len({(r.language, r.source_doc_id) for r in fresh_records} & existing_doc_ids),
    }
    (ROOT / "data" / "fresh_holdout_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

