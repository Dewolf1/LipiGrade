"""Build the openly licensed IndicRead benchmark corpus across 10 Indian languages.

Languages: hi, mr, bn, gu, pa, or, ta, te, kn, ml.

Sources (strictly open-licensed and redistributable):
1. Tiers 1-4: Pratham Books StoryWeaver stories via `global-asp/pb-source` (CC BY 4.0)
   matched against StoryWeaver's official reading level metadata (`level` 1..4).
2. Tier 5: Substantive encyclopedic informational prose from Wikipedia (`{lang}.wikipedia.org`,
   CC BY-SA 4.0), discovered via canonical cross-lingual `langlinks` across science, civics,
   history, geography, economics, and technology.

Copyrighted NCERT / state-board textbooks are intentionally NOT redistributed here.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import replace
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path
import re
import sys
import time
import unicodedata
from urllib.parse import quote
import zipfile

import requests

# Ensure `src` is importable when invoked as a standalone script
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from indicread.dataset import BenchmarkRecord, assign_grouped_splits, audit_corpus, build_record, save_corpus
from indicread.scripts import SUPPORTED_LANGUAGES, analyze_text, normalize_text, split_sentences

HEADERS = {
    "User-Agent": "LipiGrade-IndicRead/0.1.0 (https://github.com/Dewolf1/LipiGrade) python-requests"
}
SESSION = requests.Session()
SESSION.headers.update(HEADERS)


def _get_json_with_retry(url: str, params: dict | None = None, timeout: int = 25, max_retries: int = 5) -> dict:
    """Perform a polite GET request with exponential backoff on HTTP 429/5xx."""
    delay = 2.0
    for attempt in range(max_retries):
        resp = SESSION.get(url, params=params, timeout=timeout)
        if resp.status_code in (429, 502, 503, 504):
            retry_after = resp.headers.get("Retry-After")
            wait_s = float(retry_after) if retry_after and retry_after.isdigit() else delay
            time.sleep(min(wait_s, 30.0))
            delay *= 2.0
            continue
        resp.raise_for_status()
        return resp.json()
    resp.raise_for_status()
    return {}

LANG_TO_STORYWEAVER: dict[str, tuple[str, ...]] = {
    "hi": ("Hindi",),
    "mr": ("Marathi",),
    "bn": ("Bengali",),
    "gu": ("Gujarati",),
    "pa": ("Punjabi",),
    "or": ("Odia", "Oriya"),
    "ta": ("Tamil",),
    "te": ("Telugu",),
    "kn": ("Kannada",),
    "ml": ("Malayalam",),
}
TARGET_LANGUAGES: tuple[str, ...] = tuple(LANG_TO_STORYWEAVER.keys())

WIKI_SEED_TOPICS = [
    # Science & Biology
    "Photosynthesis",
    "Gravity",
    "Solar_System",
    "Cell_(biology)",
    "DNA",
    "Water_cycle",
    "Plate_tectonics",
    "Evolution",
    "Electricity",
    "Atom",
    "Climate_change",
    "Biodiversity",
    "Microorganism",
    "Human_brain",
    "Thermodynamics",
    "Light",
    "Magnetic_field",
    "Ecosystem",
    "Nitrogen_cycle",
    "Periodic_table",
    "Immune_system",
    "Enzyme",
    "Atmosphere_of_Earth",
    "Nuclear_fission",
    # Civics, Constitution, Economics
    "Constitution_of_India",
    "Democracy",
    "Economics",
    "Inflation",
    "Gross_domestic_product",
    "United_Nations",
    "Human_rights",
    "Parliament_of_India",
    "Supreme_Court_of_India",
    "Reserve_Bank_of_India",
    "Federalism",
    "Fundamental_rights_in_India",
    "Panchayati_raj",
    "Public_administration",
    "Monetary_policy",
    "International_trade",
    # History & Geography
    "Indian_independence_movement",
    "Indus_Valley_Civilisation",
    "Maurya_Empire",
    "Gupta_Empire",
    "Himalayas",
    "Ganges",
    "Indian_Ocean",
    "Monsoon",
    "Green_Revolution_in_India",
    "Renaissance",
    "Industrial_Revolution",
    "Mughal_Empire",
    "Vedic_period",
    "Deccan_Plateau",
    # Technology, Agriculture & Humanities
    "Artificial_intelligence",
    "Computer",
    "Internet",
    "Printing_press",
    "Agriculture",
    "Literature",
    "Mathematics",
    "Astronomy",
    "Medicine",
    "Public_health",
    "Renewable_energy",
    "Space_exploration",
    "Satellite",
    "Semiconductor",
    "Solar_energy",
    "Forest",
    "River",
    "Volcano",
    "Earthquake",
    "Nutrition",
    "Vaccination",
    "Antibiotic",
    "Ecology",
    "Linguistics",
    "Philosophy",
    "Astronomy",
    "Chemistry",
    "Physics",
    "Biology",
    "Geology",
    "Meteorology",
    "Oxygen",
    "Carbon_dioxide",
    "Heart",
    "Human_eye",
    "Brain",
    "Vitamin",
    "Protein",
    "Carbohydrate",
    "Ocean",
    "Glacier",
    "Desert",
    "Soil",
    "Seed",
    "Pollination",
    "Sound",
    "Heat",
    "Energy",
    "Force",
    "Motion",
    "Solar_eclipse",
    "Buddhism",
    "Jainism",
    "Ashoka",
    "Maratha_Empire",
    "Mahatma_Gandhi",
    "B._R._Ambedkar",
    "Rabindranath_Tagore",
    "C._V._Raman",
    "Srinivasa_Ramanujan",
    "A._P._J._Abdul_Kalam",
    "Indian_Space_Research_Organisation",
    "Lok_Sabha",
    "Indian_Railways",
    "Hydroelectricity",
    "Wind_power",
]


def _norm_title(title: str) -> str:
    txt = unicodedata.normalize("NFC", title or "").strip().lower()
    txt = re.sub(r"[\s_\-:;,.!?।\'\"“”‘’()\[\]]+", "", txt)
    return txt


def parse_pb_markdown(md_text: str) -> dict | None:
    """Parse a pb-source markdown story into title, clean pages, license, and author."""
    lines = md_text.splitlines()
    title = ""
    body_lines: list[str] = []
    meta_lines: list[str] = []
    in_meta = False

    for raw in lines:
        line = raw.replace("\u2028", " ").replace("\u2029", " ").strip()
        if not title and line.startswith("# "):
            title = normalize_text(line[2:])
            continue
        if line.startswith("* License:") or line.startswith("- License:"):
            in_meta = True
        if in_meta:
            meta_lines.append(line)
        else:
            body_lines.append(line)

    meta_text = "\n".join(meta_lines)
    upper_meta = meta_text.upper()
    if "CC-BY" not in upper_meta or "CC-BY-NC" in upper_meta or "CC-BY-ND" in upper_meta:
        return None
    license_name = "CC BY-SA 4.0" if "CC-BY-SA" in upper_meta else "CC BY 4.0"

    author = ""
    for line in meta_lines:
        m = re.match(r"^[*-]\s*Text\s*:\s*(.+)$", line, flags=re.IGNORECASE)
        if m:
            author = normalize_text(m.group(1))
            break

    # Split body into page blocks on `##` markers
    pages: list[str] = []
    current: list[str] = []
    for line in body_lines:
        if line == "##" or line.startswith("## "):
            if current:
                page_txt = normalize_text(" ".join(current))
                if page_txt:
                    pages.append(page_txt)
                current = []
        elif line.startswith("![") or line.startswith("---"):
            continue
        elif line:
            # Strip simple markdown emphasis/links
            cleaned = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", line)
            cleaned = cleaned.replace("*", "").replace("_", "")
            cleaned = normalize_text(cleaned)
            if cleaned:
                current.append(cleaned)
    if current:
        page_txt = normalize_text(" ".join(current))
        if page_txt:
            pages.append(page_txt)

    if not title or not pages:
        return None

    return {
        "title": title,
        "pages": pages,
        "author": author or "Pratham Books contributor",
        "license": license_name,
    }


def download_pb_source(cache_dir: Path) -> Path:
    """Download and extract global-asp/pb-source zip archive if not already cached."""
    extracted_dir = cache_dir / "pb-source"
    if extracted_dir.exists() and any(extracted_dir.iterdir()):
        return extracted_dir

    cache_dir.mkdir(parents=True, exist_ok=True)
    for branch in ("master", "main"):
        url = f"https://github.com/global-asp/pb-source/archive/refs/heads/{branch}.zip"
        resp = SESSION.get(url, timeout=60)
        if resp.status_code == 200:
            with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
                zf.extractall(cache_dir)
            unpacked = cache_dir / f"pb-source-{branch}"
            if unpacked.exists():
                unpacked.rename(extracted_dir)
                return extracted_dir
    raise RuntimeError("Could not download global-asp/pb-source archive.")


def fetch_storyweaver_catalog(lang_code: str, cache_dir: Path) -> dict[str, dict]:
    """Fetch Pratham Books StoryWeaver metadata for a language if filtered catalog is small."""
    cache_file = cache_dir / f"storyweaver_{lang_code}.json"
    if cache_file.exists():
        items = json.loads(cache_file.read_text(encoding="utf-8"))
    else:
        items = []
        for sw_lang in LANG_TO_STORYWEAVER[lang_code]:
            probe = _get_json_with_retry(
                "https://storyweaver.org.in/api/v1/books-search",
                params={"languages[]": sw_lang, "publishers[]": "Pratham Books", "per_page": 100, "page": 1},
                timeout=20,
            )
            hits = int(probe.get("metadata", {}).get("hits", 0))
            total_pages = int(probe.get("metadata", {}).get("totalPages", 1))
            if hits == 0:
                continue
            if total_pages <= 12:
                items.extend(probe.get("data", []))
                for page in range(2, total_pages + 1):
                    payload = _get_json_with_retry(
                        "https://storyweaver.org.in/api/v1/books-search",
                        params={"languages[]": sw_lang, "publishers[]": "Pratham Books", "per_page": 100, "page": page},
                        timeout=20,
                    )
                    batch = payload.get("data", [])
                    if not batch:
                        break
                    items.extend(batch)
                    time.sleep(0.1)
            break
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache_file.write_text(json.dumps(items, ensure_ascii=False), encoding="utf-8")

    by_title: dict[str, dict] = {}
    for item in items:
        nt = _norm_title(item.get("title", ""))
        if nt and nt not in by_title:
            by_title[nt] = item
    return by_title


def query_storyweaver_title(lang_code: str, title: str) -> dict | None:
    """Single-title lookup on StoryWeaver when not present in cached catalog."""
    target_norm = _norm_title(title)
    for sw_lang in LANG_TO_STORYWEAVER[lang_code]:
        resp = SESSION.get(
            "https://storyweaver.org.in/api/v1/books-search",
            params={"languages[]": sw_lang, "query": title, "per_page": 10},
            timeout=15,
        )
        if resp.status_code != 200:
            continue
        for item in resp.json().get("data", []):
            if _norm_title(item.get("title", "")) == target_norm:
                return item
    return None


def chunk_story_pages(pages: list[str], language: str, tier: int, max_passages: int = 3) -> list[str]:
    """Group consecutive storybook pages into clean, natural-length passages."""
    full_text = normalize_text(" ".join(pages))
    full_stats = analyze_text(full_text, language=language)
    min_words = 14 if tier <= 2 else 30

    if full_stats.word_count < min_words:
        return []
    if full_stats.word_count <= 130:
        return [full_text] if full_stats.sentence_count >= 2 else []

    target_words = 75 if tier <= 2 else 110
    passages: list[str] = []
    buf: list[str] = []
    buf_words = 0

    for page in pages:
        p_words = analyze_text(page, language=language).word_count
        if buf and buf_words + p_words > 155:
            cand = normalize_text(" ".join(buf))
            c_stats = analyze_text(cand, language=language)
            if c_stats.word_count >= min_words and c_stats.sentence_count >= 2:
                passages.append(cand)
            buf = [page]
            buf_words = p_words
        else:
            buf.append(page)
            buf_words += p_words
            if buf_words >= target_words:
                cand = normalize_text(" ".join(buf))
                c_stats = analyze_text(cand, language=language)
                if c_stats.word_count >= min_words and c_stats.sentence_count >= 2:
                    passages.append(cand)
                    buf = []
                    buf_words = 0

    if buf:
        cand = normalize_text(" ".join(buf))
        c_stats = analyze_text(cand, language=language)
        if c_stats.word_count >= min_words and c_stats.sentence_count >= 2:
            passages.append(cand)

    return passages[:max_passages]


def build_storyweaver_records(pb_dir: Path, cache_dir: Path) -> tuple[list[BenchmarkRecord], dict]:
    """Ingest CC-BY 4.0 leveled passages from pb-source matched against StoryWeaver levels."""
    records: list[BenchmarkRecord] = []
    seen_hashes: set[str] = set()
    stats: dict[str, dict] = {}
    fallback_cache_path = cache_dir / "sw_title_fallbacks.json"
    fallback_cache: dict[str, dict | None] = (
        json.loads(fallback_cache_path.read_text(encoding="utf-8"))
        if fallback_cache_path.exists()
        else {}
    )

    for lang_code in TARGET_LANGUAGES:
        lang_dir = pb_dir / lang_code
        if not lang_dir.exists():
            continue
        catalog = fetch_storyweaver_catalog(lang_code, cache_dir)
        slug_suffix_map = {
            item["slug"].split("-", 1)[1]: item
            for item in catalog.values()
            if isinstance(item.get("slug"), str) and "-" in item["slug"]
        }
        files = sorted(f for f in lang_dir.glob("*.md") if f.name.lower() != "readme.md")
        matched_books = 0
        unmatched_books = 0
        level_counts: Counter[int] = Counter()

        for md_path in files:
            parsed = parse_pb_markdown(md_path.read_text(encoding="utf-8"))
            if not parsed:
                continue

            nt = _norm_title(parsed["title"])
            slug_suffix = md_path.stem.split("_", 1)[1] if "_" in md_path.stem else md_path.stem
            sw_item = catalog.get(nt) or slug_suffix_map.get(slug_suffix)
            if sw_item is None:
                cache_key = f"{lang_code}:{nt}"
                if cache_key not in fallback_cache:
                    fallback_cache[cache_key] = query_storyweaver_title(lang_code, parsed["title"])
                    time.sleep(0.1)
                sw_item = fallback_cache[cache_key]

            if sw_item is None or str(sw_item.get("level", "")) not in {"1", "2", "3", "4"}:
                unmatched_books += 1
                continue

            level = int(sw_item["level"])
            matched_books += 1
            slug = sw_item.get("slug") or f"{sw_item.get('id')}"
            source_url = f"https://storyweaver.org.in/en/stories/{slug}"
            doc_id = f"sw_{lang_code}_{md_path.stem}"
            authors_meta = sw_item.get("authors") or []
            author_names = ", ".join(a.get("name", "") for a in authors_meta if a.get("name")) or parsed["author"]
            attribution = (
                f"'{parsed['title']}' by {author_names}, published by Pratham Books on StoryWeaver "
                f"({source_url}), licensed under CC BY 4.0."
            )

            passages = chunk_story_pages(parsed["pages"], language=lang_code, tier=level, max_passages=3)
            prefix = md_path.stem.split("_", 1)[0]
            parallel_id = f"pb:{prefix}" if prefix.isdigit() else None
            for idx, text in enumerate(passages, start=1):
                digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
                if digest in seen_hashes:
                    continue
                rec = build_record(
                    record_id=f"{lang_code}-sw-{md_path.stem}-p{idx:02d}",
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
                    license_name=parsed["license"],
                    attribution=attribution,
                    parallel_group_id=parallel_id,
                )
                if rec.script_purity < 0.82:
                    continue
                seen_hashes.add(digest)
                records.append(rec)
                level_counts[level] += 1

        stats[lang_code] = {
            "pb_files": len(files),
            "matched_books": matched_books,
            "unmatched_books": unmatched_books,
            "passages_by_tier": dict(sorted(level_counts.items())),
        }

    fallback_cache_path.write_text(json.dumps(fallback_cache, ensure_ascii=False), encoding="utf-8")
    return records, stats


def fetch_wiki_langlinks(cache_dir: Path) -> tuple[dict[str, list[str]], dict[str, dict[str, str]]]:
    """Map canonical English encyclopedic topics to target-language Wikipedia titles + parallel IDs."""
    cache_file = cache_dir / "wiki_langlinks_v2.json"
    legacy_file = cache_dir / "wiki_langlinks.json"
    payload = (
        json.loads(cache_file.read_text(encoding="utf-8"))
        if cache_file.exists()
        else {"seeds": [], "titles": {}, "en_map": {}}
    )
    existing_seeds = set(payload.get("seeds", []))
    unique_seeds = list(dict.fromkeys(WIKI_SEED_TOPICS))
    missing_seeds = [s for s in unique_seeds if s not in existing_seeds]
    titles_by_lang: dict[str, list[str]] = payload.get("titles", {})
    en_map_by_lang: dict[str, dict[str, str]] = payload.get("en_map", {})

    # Determine which (lang, seed_batch) actually need querying
    langs_needing_full = [lang for lang in TARGET_LANGUAGES if not titles_by_lang.get(lang)]
    if missing_seeds or langs_needing_full:
        for lang in TARGET_LANGUAGES:
            titles_by_lang.setdefault(lang, [])
            en_map_by_lang.setdefault(lang, {})
            seeds_to_fetch = unique_seeds if lang in langs_needing_full else missing_seeds
            for start in range(0, len(seeds_to_fetch), 20):
                batch = seeds_to_fetch[start : start + 20]
                data = _get_json_with_retry(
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
                pages = data.get("query", {}).get("pages", {})
                for page in pages.values():
                    en_title = page.get("title", "").replace(" ", "_")
                    for link in page.get("langlinks", []):
                        if link.get("lang") == lang:
                            local_title = link["*"]
                            titles_by_lang[lang].append(local_title)
                            en_map_by_lang[lang][local_title] = en_title
                time.sleep(0.4)
            titles_by_lang[lang] = list(dict.fromkeys(titles_by_lang[lang]))

        payload = {"seeds": unique_seeds, "titles": titles_by_lang, "en_map": en_map_by_lang}
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache_file.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        # Also remove extract caches for languages that received newly discovered titles if under target
        if missing_seeds:
            for lang in ("or", "gu", "ml"):
                ext_cache = cache_dir / f"wiki_extracts_{lang}.json"
                if ext_cache.exists():
                    ext_cache.unlink()

    return titles_by_lang, en_map_by_lang


def build_history_url(lang: str, title: str, fullurl: str | None = None) -> str:
    """Construct the canonical MediaWiki page-history URL for CC BY-SA attribution."""
    if fullurl and "/wiki/" in fullurl:
        slug = fullurl.split("/wiki/", 1)[1].split("#", 1)[0].split("?", 1)[0]
        if slug:
            return f"https://{lang}.wikipedia.org/w/index.php?title={slug}&action=history"
    slug = quote((title or "").strip().replace(" ", "_"), safe="")
    return f"https://{lang}.wikipedia.org/w/index.php?title={slug}&action=history"


def _clean_wiki_paragraphs(extract: str, language: str, max_passages: int = 2) -> list[str]:
    """Extract clean, substantive formal prose paragraphs from a Wikipedia plain-text extract."""
    candidates: list[str] = []
    for raw_para in re.split(r"\n+", extract):
        p = normalize_text(raw_para)
        if not p or p.startswith("==") or len(p) < 120:
            continue
        # Remove bracketed citation remnants and empty pronunciation parentheses left by TextExtracts
        p = re.sub(r"\[\d+\]", "", p)
        p = re.sub(r"\(\s*\)", "", p)
        p = normalize_text(p)
        st = analyze_text(p, language=language)
        if st.script_purity < 0.85 or st.sentence_count < 2:
            continue
        if 45 <= st.word_count <= 175:
            candidates.append(p)
        elif st.word_count > 175:
            # Slice first ~120 words on sentence boundaries
            sents = split_sentences(p)
            buf: list[str] = []
            w_sum = 0
            for sent in sents:
                sw = analyze_text(sent, language=language).word_count
                if w_sum + sw > 150 and buf:
                    break
                buf.append(sent)
                w_sum += sw
            if len(buf) >= 2 and w_sum >= 45:
                # Re-attach danda/period safely
                punct = "।" if language in ("hi", "bn", "or", "pa") else "."
                candidates.append(normalize_text((punct + " ").join(buf) + punct))
        if len(candidates) >= max_passages:
            break
    return candidates


def build_wikipedia_tier5_records(
    langlinks: dict[str, list[str]],
    en_map: dict[str, dict[str, str]],
    cache_dir: Path,
    target_per_lang: int = 75,
) -> tuple[list[BenchmarkRecord], dict]:
    """Fetch CC BY-SA 4.0 encyclopedic passages (Tier 5) across all target languages."""
    records: list[BenchmarkRecord] = []
    seen_hashes: set[str] = set()
    stats: dict[str, int] = {}

    for lang_code in TARGET_LANGUAGES:
        titles = langlinks.get(lang_code, [])
        cache_file = cache_dir / f"wiki_extracts_{lang_code}.json"
        if cache_file.exists():
            pages_data = json.loads(cache_file.read_text(encoding="utf-8"))
        else:
            pages_data = []
            for start in range(0, len(titles), 20):
                batch = titles[start : start + 20]
                fetched_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
                data = _get_json_with_retry(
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
                pages = data.get("query", {}).get("pages", {})
                for page in pages.values():
                    if (
                        "missing" not in page
                        and "disambiguation" not in page.get("pageprops", {})
                        and page.get("extract")
                    ):
                        fullurl = page.get("fullurl", f"https://{lang_code}.wikipedia.org/?curid={page['pageid']}")
                        rev_raw = page.get("lastrevid")
                        rev_id = str(rev_raw).strip() if rev_raw is not None and str(rev_raw).strip() else None
                        pages_data.append(
                            {
                                "pageid": page["pageid"],
                                "title": page["title"],
                                "fullurl": fullurl,
                                "revision_id": rev_id,
                                "page_history_url": build_history_url(lang_code, page["title"], fullurl),
                                "retrieved_at": fetched_at,
                                "extract": page["extract"],
                            }
                        )
                time.sleep(0.5)
            # If intro extracts yield too few long paragraphs, fetch full extracts for up to 35 articles
            intro_passages = sum(len(_clean_wiki_paragraphs(p["extract"], language=lang_code, max_passages=2)) for p in pages_data)
            if intro_passages < 65:
                existing_ids = {p["pageid"] for p in pages_data}
                for p_entry in list(pages_data)[:35]:
                    full_fetched_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
                    full_data = _get_json_with_retry(
                        f"https://{lang_code}.wikipedia.org/w/api.php",
                        params={
                            "action": "query",
                            "pageids": p_entry["pageid"],
                            "prop": "extracts|info",
                            "inprop": "url",
                            "explaintext": 1,
                            "exsectionformat": "plain",
                            "format": "json",
                        },
                        timeout=25,
                    )
                    full_page = full_data.get("query", {}).get("pages", {}).get(str(p_entry["pageid"]), {})
                    if full_page.get("extract") and p_entry["pageid"] in existing_ids:
                        p_entry["extract"] = full_page["extract"]
                        if full_page.get("title"):
                            p_entry["title"] = full_page["title"]
                        if full_page.get("fullurl"):
                            p_entry["fullurl"] = full_page["fullurl"]
                        full_rev_raw = full_page.get("lastrevid")
                        p_entry["revision_id"] = (
                            str(full_rev_raw).strip()
                            if full_rev_raw is not None and str(full_rev_raw).strip()
                            else None
                        )
                        p_entry["page_history_url"] = build_history_url(
                            lang_code, p_entry["title"], p_entry["fullurl"]
                        )
                        p_entry["retrieved_at"] = full_fetched_at
                    time.sleep(0.4)
            cache_file.write_text(json.dumps(pages_data, ensure_ascii=False), encoding="utf-8")

        lang_count = 0
        for page in pages_data:
            if lang_count >= target_per_lang:
                break
            paras = _clean_wiki_paragraphs(page["extract"], language=lang_code, max_passages=2)
            for idx, text in enumerate(paras, start=1):
                if lang_count >= target_per_lang:
                    break
                digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
                if digest in seen_hashes:
                    continue
                doc_id = f"wp_{lang_code}_{page['pageid']}"
                url = page["fullurl"]
                raw_rev = page.get("revision_id") or page.get("lastrevid")
                revision_id = str(raw_rev).strip() if raw_rev is not None and str(raw_rev).strip() else None
                page_history_url = (
                    str(page.get("page_history_url") or build_history_url(lang_code, page["title"], url)).strip()
                    or None
                )
                raw_ret = page.get("retrieved_at")
                retrieved_at = str(raw_ret).strip() if raw_ret is not None and str(raw_ret).strip() else None
                meta_parts = [url]
                if revision_id:
                    meta_parts.append(f"rev. {revision_id}")
                if page_history_url:
                    meta_parts.append(f"history: {page_history_url}")
                if retrieved_at:
                    meta_parts.append(f"retrieved {retrieved_at}")
                attribution = (
                    f"Wikipedia article '{page['title']}' ({', '.join(meta_parts)}) by Wikipedia contributors, "
                    "licensed under CC BY-SA 4.0."
                )
                en_topic = en_map.get(lang_code, {}).get(page["title"])
                parallel_id = f"wp:{en_topic}" if en_topic else None
                rec = replace(
                    build_record(
                        record_id=f"{lang_code}-wp-{page['pageid']}-p{idx:02d}",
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
                        parallel_group_id=parallel_id,
                    ),
                    revision_id=revision_id,
                    page_history_url=page_history_url,
                    retrieved_at=retrieved_at,
                )
                seen_hashes.add(digest)
                records.append(rec)
                lang_count += 1
        stats[lang_code] = lang_count

    return records, stats


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build the openly licensed IndicRead benchmark corpus.")
    parser.add_argument(
        "--out-dir",
        default=str(ROOT / "data"),
        help="Directory to write split storyweaver.jsonl (CC BY 4.0) and wikipedia.jsonl (CC BY-SA 4.0) files.",
    )
    parser.add_argument(
        "--summary-out",
        default=None,
        help="Path for summary JSON (defaults to <out-dir>/summary.json).",
    )
    parser.add_argument("--cache-dir", default=str(ROOT / ".cache" / "indicread"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    out_dir = Path(args.out_dir)
    cache_dir = Path(args.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    print("1/4 Downloading/reading global-asp/pb-source (CC BY 4.0)...")
    pb_dir = download_pb_source(cache_dir)

    print("2/4 Matching pb-source stories to StoryWeaver official reading levels...")
    sw_records, sw_stats = build_storyweaver_records(pb_dir, cache_dir)
    print("    StoryWeaver summary:", json.dumps(sw_stats, ensure_ascii=False))

    print("3/4 Fetching Wikipedia Tier 5 formal prose via cross-wiki langlinks (CC BY-SA 4.0)...")
    langlinks, en_map = fetch_wiki_langlinks(cache_dir)
    wp_records, wp_stats = build_wikipedia_tier5_records(langlinks, en_map, cache_dir, target_per_lang=75)
    print("    Wikipedia Tier 5 summary:", json.dumps(wp_stats, ensure_ascii=False))

    all_records = sw_records + wp_records
    sw_ids = {r.id for r in sw_records}
    # Deduplicate across sources if needed and assign grouped train/dev/test splits
    split_records = assign_grouped_splits(all_records, train_ratio=0.60, dev_ratio=0.15, seed=args.seed)
    storyweaver_split = [r for r in split_records if r.id in sw_ids]
    wikipedia_split = [r for r in split_records if r.id not in sw_ids]

    license_errors = [
        f"{r.id}: expected 'CC BY 4.0' in storyweaver.jsonl, found {r.license!r}"
        for r in storyweaver_split
        if r.license != "CC BY 4.0"
    ] + [
        f"{r.id}: expected 'CC BY-SA 4.0' in wikipedia.jsonl, found {r.license!r}"
        for r in wikipedia_split
        if r.license != "CC BY-SA 4.0"
    ]
    report = audit_corpus(split_records, min_words=12, min_purity=0.80, release=True)
    all_errors = license_errors + report.errors
    if all_errors:
        print("AUDIT FAILED:")
        for err in all_errors[:20]:
            print(" ", err)
        return 1

    sw_out_path = out_dir / "storyweaver.jsonl"
    wp_out_path = out_dir / "wikipedia.jsonl"
    save_corpus(storyweaver_split, sw_out_path)
    save_corpus(wikipedia_split, wp_out_path)

    summary = {
        "total_passages": report.total_records,
        "languages": report.languages,
        "splits": report.splits,
        "tiers_by_language": report.tiers_by_language,
        "storyweaver_stats": sw_stats,
        "wikipedia_tier5_stats": wp_stats,
        "licenses": dict(Counter(r.license for r in split_records)),
        "audit_passed": report.passed,
        "audit_warnings": len(report.warnings),
    }
    summary_path = Path(args.summary_out) if args.summary_out else out_dir / "summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(
        f"4/4 Saved {len(storyweaver_split)} StoryWeaver passages to {sw_out_path} "
        f"and {len(wikipedia_split)} Wikipedia passages to {wp_out_path}"
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
