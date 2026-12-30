"""Verify Wikipedia records against live MediaWiki API revisions, construct page_history_url,
record revision_id & retrieved_at, and verify or re-extract verbatim passages (or drop non-matching).

Updates BOTH `data/wikipedia.jsonl` and `data/fresh_holdout_wikipedia.jsonl` and saves a full
per-language audit log to `data/wikipedia_attribution_audit.json`.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import sys
import time
from urllib.parse import quote, urlparse

import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from indicread.dataset import BenchmarkRecord, load_corpus, save_corpus
from indicread.scripts import analyze_text, normalize_text

SESSION = requests.Session()
SESSION.headers.update({"User-Agent": "LipiGrade-IndicRead/0.1.0 (https://github.com/Dewolf1/LipiGrade; research audit bot) requests"})

SENT_END_RE = re.compile(r"[।\.\?!]+(?:\s+|$)")


def _api_get(lang: str, params: dict) -> dict:
    url = f"https://{lang}.wikipedia.org/w/api.php"
    for attempt in range(7):
        try:
            resp = SESSION.get(url, params=params, timeout=30)
            if resp.status_code == 429:
                retry_after = float(resp.headers.get("Retry-After", 0) or 0)
                wait_s = max(retry_after, min(60.0, 5.0 * (1.6 ** attempt)))
                time.sleep(wait_s)
                continue
            resp.raise_for_status()
            return resp.json()
        except Exception:
            if attempt == 6:
                raise
            time.sleep(min(45.0, 3.0 * (attempt + 1)))
    return {}


def build_history_url(lang: str, title: str, fullurl: str | None = None) -> str:
    if fullurl and "/wiki/" in fullurl:
        slug = fullurl.split("/wiki/", 1)[1].split("#", 1)[0].split("?", 1)[0]
        if slug:
            return f"https://{lang}.wikipedia.org/w/index.php?title={slug}&action=history"
    slug = quote((title or "").strip().replace(" ", "_"), safe="")
    return f"https://{lang}.wikipedia.org/w/index.php?title={slug}&action=history"


def _extract_verbatim_candidates(raw_extract: str, language: str, exclude_hashes: set[str]) -> list[str]:
    """Extract candidate passages that appear strictly verbatim in normalize_text(raw_extract)."""
    if not raw_extract:
        return []
    full_norm = normalize_text(raw_extract)
    out: list[str] = []
    for raw_para in re.split(r"\n+", raw_extract):
        p = normalize_text(raw_para)
        if not p or p.startswith("==") or len(p) < 80:
            continue
        if p not in full_norm:
            continue
        st = analyze_text(p, language=language)
        if st.script_purity < 0.80:
            continue
        cand: str | None = None
        if 12 <= st.word_count <= 175 and st.sentence_count >= 1:
            cand = p
        elif st.word_count > 175:
            # Slice verbatim prefix cleanly along original character offsets so cand stays exact substring
            best_prefix = ""
            for m in SENT_END_RE.finditer(p):
                prefix = p[: m.end()].strip()
                pw = analyze_text(prefix, language=language).word_count
                if pw > 165 and best_prefix:
                    break
                best_prefix = prefix
                if pw >= 65:
                    # Keep growing up to ~150 words if next sentence still fits
                    continue
            if best_prefix:
                bw = analyze_text(best_prefix, language=language).word_count
                bs = analyze_text(best_prefix, language=language).script_purity
                if 12 <= bw <= 175 and bs >= 0.80 and best_prefix in full_norm:
                    cand = best_prefix
        if cand is not None:
            if "()" in cand or "( )" in cand:
                continue
            h = hashlib.sha256(cand.encode("utf-8")).hexdigest()
            if h not in exclude_hashes:
                exclude_hashes.add(h)
                out.append(cand)
    return out


def fetch_pages_by_lang(records: list[BenchmarkRecord], cache_tag: str = "main") -> dict[tuple[str, str], dict]:
    """Fetch current revision_id, url, title, retrieved_at, and extracts per (lang, source_doc_id)."""
    docs_by_lang: dict[str, dict[str, list[BenchmarkRecord]]] = defaultdict(lambda: defaultdict(list))
    for r in records:
        docs_by_lang[r.language][r.source_doc_id].append(r)

    cache_path = ROOT / ".cache" / "indicread" / f"wiki_verify_{cache_tag}.json"
    cached_raw: dict[str, dict] = {}
    if cache_path.exists():
        cached_raw = json.loads(cache_path.read_text(encoding="utf-8"))

    page_info: dict[tuple[str, str], dict] = {
        tuple(k.split("::", 1)): v for k, v in cached_raw.items()
    }
    for lang, doc_map in sorted(docs_by_lang.items()):
        if all((lang, doc_id) in page_info for doc_id in doc_map):
            print(f"[{cache_tag}] {lang}: loaded {len(doc_map)} docs from verify cache", flush=True)
            continue
        # Batch by title first (prop=info|extracts exintro=1 inprop=url)
        doc_items = list(doc_map.items())
        for start in range(0, len(doc_items), 20):
            batch = doc_items[start : start + 20]
            titles = [recs[0].source_title for _, recs in batch]
            now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            data = _api_get(
                lang,
                {
                    "action": "query",
                    "titles": "|".join(titles),
                    "prop": "info|extracts",
                    "inprop": "url",
                    "exintro": 1,
                    "exlimit": 20,
                    "explaintext": 1,
                    "exsectionformat": "plain",
                    "redirects": 1,
                    "format": "json",
                },
            )
            pages = data.get("query", {}).get("pages", {})
            by_pid: dict[int, dict] = {}
            by_title: dict[str, dict] = {}
            for p in pages.values():
                if "missing" in p:
                    continue
                by_pid[int(p["pageid"])] = p
                by_title[p.get("title", "")] = p

            need_full: list[tuple[str, int, str]] = []
            for doc_id, recs in batch:
                if (lang, doc_id) in page_info:
                    continue
                pid_match = re.search(r"_(\d+)$", doc_id)
                pid = int(pid_match.group(1)) if pid_match else None
                p = (by_pid.get(pid) if pid else None) or by_title.get(recs[0].source_title)
                if p is None:
                    continue
                intro_ext = normalize_text(p.get("extract", ""))
                all_match = bool(intro_ext) and all(normalize_text(r.text) in intro_ext for r in recs)
                rev_id = str(p.get("lastrevid", "")).strip()
                fullurl = str(p.get("fullurl") or recs[0].source_url)
                canonical_title = str(p.get("title") or recs[0].source_title)
                if all_match and rev_id:
                    page_info[(lang, doc_id)] = {
                        "pageid": int(p["pageid"]),
                        "title": canonical_title,
                        "fullurl": fullurl,
                        "history_url": build_history_url(lang, canonical_title, fullurl),
                        "revision_id": rev_id,
                        "retrieved_at": now_iso,
                        "extract": p.get("extract", ""),
                    }
                else:
                    need_full.append((doc_id, int(p["pageid"]), canonical_title))

            # Fetch full plain extract individually where lead extract did not match every stored passage
            for doc_id, pid, _ct in need_full:
                t_now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
                fdata = _api_get(
                    lang,
                    {
                        "action": "query",
                        "pageids": pid,
                        "prop": "info|extracts",
                        "inprop": "url",
                        "explaintext": 1,
                        "exsectionformat": "plain",
                        "format": "json",
                    },
                )
                fp = fdata.get("query", {}).get("pages", {}).get(str(pid), {})
                if "missing" in fp or not fp.get("lastrevid"):
                    continue
                ftitle = str(fp.get("title") or "")
                furl = str(fp.get("fullurl") or "")
                page_info[(lang, doc_id)] = {
                    "pageid": pid,
                    "title": ftitle,
                    "fullurl": furl,
                    "history_url": build_history_url(lang, ftitle, furl),
                    "revision_id": str(fp["lastrevid"]),
                    "retrieved_at": t_now,
                    "extract": fp.get("extract", ""),
                }
                time.sleep(0.55)
            time.sleep(0.5)

        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(
            json.dumps({f"{k[0]}::{k[1]}": v for k, v in page_info.items()}, ensure_ascii=False),
            encoding="utf-8",
        )
        print(f"[{cache_tag}] {lang}: fetched & cached ({sum(1 for d in doc_map if (lang, d) in page_info)}/{len(doc_map)} docs)", flush=True)

    return page_info


def verify_and_update_file(
    wiki_path: Path,
    exclude_other_splits_hashes: set[str],
    cache_tag: str,
    dry_run: bool = False,
) -> dict:
    records = load_corpus(wiki_path)
    page_info = fetch_pages_by_lang(records, cache_tag=cache_tag)

    # Pre-seed hashes of records that match verbatim cleanly so re-extracted passages never collide
    doc_candidates_cache: dict[tuple[str, str], list[str]] = {}
    used_hashes: set[str] = set(exclude_other_splits_hashes)
    matched_flags: list[bool] = []
    for r in records:
        info = page_info.get((r.language, r.source_doc_id))
        if info and normalize_text(r.text) in normalize_text(info["extract"]):
            matched_flags.append(True)
            used_hashes.add(hashlib.sha256(normalize_text(r.text).encode("utf-8")).hexdigest())
        else:
            matched_flags.append(False)

    updated: list[BenchmarkRecord] = []
    stats_by_lang: dict[str, dict[str, int]] = {}
    reextracted_ids: list[str] = []
    dropped_ids: list[str] = []

    for r, is_exact in zip(records, matched_flags):
        bucket = stats_by_lang.setdefault(
            r.language,
            {"input": 0, "matched_verbatim": 0, "reextracted_verbatim": 0, "dropped": 0, "kept_total": 0},
        )
        bucket["input"] += 1
        info = page_info.get((r.language, r.source_doc_id))
        if not info or not info.get("revision_id"):
            bucket["dropped"] += 1
            dropped_ids.append(r.id)
            continue

        rev_id = info["revision_id"]
        hist_url = info["history_url"]
        ret_at = info["retrieved_at"]
        src_title = info["title"] or r.source_title
        src_url = info["fullurl"] or r.source_url
        new_text = normalize_text(r.text)

        if is_exact:
            bucket["matched_verbatim"] += 1
        else:
            key = (r.language, r.source_doc_id)
            if key not in doc_candidates_cache:
                doc_candidates_cache[key] = _extract_verbatim_candidates(info["extract"], r.language, used_hashes)
            cands = doc_candidates_cache[key]
            if not cands:
                bucket["dropped"] += 1
                dropped_ids.append(r.id)
                continue
            new_text = cands.pop(0)
            # Final assertion: re-extracted text MUST appear verbatim inside normalize_text(info["extract"])
            assert new_text in normalize_text(info["extract"])
            bucket["reextracted_verbatim"] += 1
            reextracted_ids.append(r.id)

        st = analyze_text(new_text, language=r.language)
        attr = (
            f"Wikipedia article '{src_title}' ({src_url}, rev. {rev_id}, "
            f"history: {hist_url}, retrieved {ret_at}) by Wikipedia contributors, "
            "licensed under CC BY-SA 4.0."
        )
        d = r.to_dict()
        d["text"] = new_text
        d["source_title"] = src_title
        d["source_url"] = src_url
        d["word_count"] = st.word_count
        d["sentence_count"] = st.sentence_count
        d["script_purity"] = round(st.script_purity, 4)
        d["revision_id"] = rev_id
        d["page_history_url"] = hist_url
        d["retrieved_at"] = ret_at
        d["attribution"] = attr
        updated.append(BenchmarkRecord.from_dict(d))
        bucket["kept_total"] += 1

    if not dry_run:
        save_corpus(updated, wiki_path)

    totals = Counter()
    for b in stats_by_lang.values():
        for k, v in b.items():
            totals[k] += v

    return {
        "file": str(wiki_path.relative_to(ROOT)),
        "totals": dict(totals),
        "by_language": dict(sorted(stats_by_lang.items())),
        "reextracted_ids": reextracted_ids,
        "dropped_ids": dropped_ids,
    }


def main() -> int:
    sw_main_hashes = {
        hashlib.sha256(normalize_text(r.text).encode("utf-8")).hexdigest()
        for r in load_corpus(ROOT / "data" / "storyweaver.jsonl")
    }
    sw_hold_hashes = {
        hashlib.sha256(normalize_text(r.text).encode("utf-8")).hexdigest()
        for r in load_corpus(ROOT / "data" / "fresh_holdout_storyweaver.jsonl")
    }
    main_res = verify_and_update_file(ROOT / "data" / "wikipedia.jsonl", sw_main_hashes, cache_tag="main")
    hold_res = verify_and_update_file(ROOT / "data" / "fresh_holdout_wikipedia.jsonl", sw_hold_hashes, cache_tag="holdout")

    # Refresh global Wikipedia attribution audit report
    from indicread.dataset import audit_corpus_files, check_wikipedia_attribution

    wp_main_audit = check_wikipedia_attribution(load_corpus(ROOT / "data" / "wikipedia.jsonl"))
    wp_hold_audit = check_wikipedia_attribution(load_corpus(ROOT / "data" / "fresh_holdout_wikipedia.jsonl"))
    release_audit = audit_corpus_files(
        [ROOT / "data" / "storyweaver.jsonl", ROOT / "data" / "wikipedia.jsonl"],
        release=True,
    )
    hold_release_audit = audit_corpus_files(
        [ROOT / "data" / "fresh_holdout_storyweaver.jsonl", ROOT / "data" / "fresh_holdout_wikipedia.jsonl"],
        release=True,
    )

    out_audit = {
        "policy": "Every Wikipedia (CC BY-SA 4.0) record requires title, URL, revision_id, page_history_url, and retrieved_at.",
        "verification": {
            "wikipedia_jsonl": main_res,
            "fresh_holdout_wikipedia_jsonl": hold_res,
        },
        "wikipedia_jsonl": wp_main_audit,
        "fresh_holdout_wikipedia_jsonl": wp_hold_audit,
        "release_audit_main": {
            "passed": release_audit.passed,
            "errors": release_audit.errors,
            "warnings": release_audit.warnings,
        },
        "release_audit_holdout": {
            "passed": hold_release_audit.passed,
            "errors": hold_release_audit.errors,
            "warnings": hold_release_audit.warnings,
        },
    }
    audit_path = ROOT / "data" / "wikipedia_attribution_audit.json"
    audit_path.write_text(json.dumps(out_audit, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"main": main_res["totals"], "holdout": hold_res["totals"], "main_release_passed": release_audit.passed, "hold_release_passed": hold_release_audit.passed}, indent=2))
    return 0 if (release_audit.passed and hold_release_audit.passed) else 1


if __name__ == "__main__":
    raise SystemExit(main())
