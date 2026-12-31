"""DIKSHA 30-item pilot audit for Gujarati (gu) and Kannada (kn) across classes.

Strictly inspection-only:
- Samples 30 PDF items per language stratified across Class 1-12.
- Records API `license` & `copyright` metadata alongside copyright/license strings
  extracted inside the PDF (pages 1-4 and final 2 pages via `pdftotext`).
- Classifies PDFs as `unicode-text`, `legacy-font`, or `scanned`.
- Performs NO OCR, NO bulk downloading, and NO corpus ingestion.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import random
import re
import subprocess
import tempfile
import urllib.request

ROOT = Path(__file__).resolve().parents[1]

SCRIPT_RANGES = {
    "gu": (0x0A80, 0x0AFF),
    "kn": (0x0C80, 0x0CFF),
}

COPYRIGHT_PAT = re.compile(
    r"([^.\n]{0,80}(?:©|copyright|all rights reserved|creative commons|cc[- ]?by|"
    r"ncert|gseb|gcert|ktbs|dsert|textbook society|mitra|reproduce|permission|not to be republished|"
    r"પાઠ્યપુસ્તક|હક્ક|કોપીરાઇટ|ಪ್ರಕಾಶನ|ಹಕ್ಕು|ಪಠ್ಯಪುಸ್ತಕ)[^.\n]{0,120})",
    re.I,
)


def _fetch_bytes(url: str, headers: dict | None = None, data: bytes | None = None, max_bytes: int = 35_000_000) -> bytes:
    hdrs = {"User-Agent": "Mozilla/5.0 (IndicRead-DIKSHA-Pilot/0.1)"}
    if headers:
        hdrs.update(headers)
    req = urllib.request.Request(url, headers=hdrs, data=data)
    with urllib.request.urlopen(req, timeout=20) as resp:
        buf = resp.read(max_bytes + 1)
        if len(buf) > max_bytes:
            raise ValueError(f"PDF exceeded safety cap ({max_bytes} bytes)")
        return buf


def _search_pdfs(medium: str, grades: list[str], limit: int = 40) -> list[dict]:
    payload = {
        "request": {
            "filters": {
                "contentType": ["TextBook", "eTextBook"],
                "medium": [medium],
                "mimeType": ["application/pdf"],
                "gradeLevel": grades,
            },
            "fields": [
                "identifier",
                "name",
                "license",
                "medium",
                "subject",
                "gradeLevel",
                "board",
                "copyright",
                "artifactUrl",
            ],
            "limit": limit,
        }
    }
    raw = _fetch_bytes(
        "https://diksha.gov.in/api/content/v1/search",
        headers={"Content-Type": "application/json"},
        data=json.dumps(payload).encode("utf-8"),
    )
    return json.loads(raw.decode("utf-8", "ignore")).get("result", {}).get("content", [])


def _stratified_sample_30(medium: str, seed: int = 42) -> list[dict]:
    # 5 class bands x 6 PDFs/band = 30 items spanning Classes 1-12
    bands = [
        (["Class 1", "Class 2", "Class 3"], 6),
        (["Class 4", "Class 5"], 6),
        (["Class 6", "Class 7", "Class 8"], 6),
        (["Class 9", "Class 10"], 6),
        (["Class 11", "Class 12"], 6),
    ]
    seen: set[str] = set()
    rng = random.Random(seed)
    picked: list[dict] = []
    for grades, quota in bands:
        items = _search_pdfs(medium, grades=grades, limit=80)
        rng.shuffle(items)
        # Prefer diverse subjects/boards first
        by_subj: dict[str, list[dict]] = defaultdict(list)
        for it in items:
            cid = it.get("identifier")
            url = it.get("artifactUrl") or ""
            if not cid or cid in seen or ".pdf" not in url.lower():
                continue
            subj = str((it.get("subject") or ["Unknown"])[0])
            by_subj[subj].append(it)
        band_picked: list[dict] = []
        idx = 0
        subjs = sorted(by_subj)
        while len(band_picked) < quota and subjs:
            progressed = False
            for s in subjs:
                if idx < len(by_subj[s]):
                    cand = by_subj[s][idx]
                    seen.add(cand["identifier"])
                    band_picked.append(cand)
                    progressed = True
                    if len(band_picked) >= quota:
                        break
            if not progressed:
                break
            idx += 1
        picked.extend(band_picked)
    return picked[:30]


def _pdftotext_pages(pdf_path: Path) -> tuple[int, str]:
    """Return (page_count, full_extracted_text) using poppler pdfinfo/pdftotext (NO OCR)."""
    pages = 0
    try:
        info = subprocess.check_output(["pdfinfo", str(pdf_path)], text=True, stderr=subprocess.DEVNULL)
        m = re.search(r"Pages:\s+(\d+)", info)
        if m:
            pages = int(m.group(1))
    except Exception:
        pass
    full = subprocess.check_output(
        ["pdftotext", str(pdf_path), "-"],
        text=True,
        stderr=subprocess.DEVNULL,
    )
    return pages, full


def classify_pdf_text(text: str, lang: str) -> tuple[str, dict]:
    """Classify extracted text stream into unicode-text | legacy-font | scanned."""
    lo, hi = SCRIPT_RANGES[lang]
    clean = re.sub(r"\s+", "", text)
    n_total = len(clean)
    if n_total < 40:
        return "scanned", {"total_chars": n_total, "target_unicode_chars": 0, "target_ratio": 0.0, "garbled_ratio": 0.0}

    n_target = sum(1 for c in clean if lo <= ord(c) <= hi)
    # Detect legacy custom-font mappings: Latin-1 extended soup (\u00a0-\u024f), replacement chars (\ufffd), PUA
    n_garbled = sum(
        1
        for c in clean
        if ord(c) == 0xFFFD or (0x00A1 <= ord(c) <= 0x024F) or (0xE000 <= ord(c) <= 0xF8FF)
    )
    n_latin_alpha = sum(1 for c in clean if ("a" <= c <= "z") or ("A" <= c <= "Z"))

    target_ratio = n_target / max(n_total, 1)
    garbled_ratio = n_garbled / max(n_total, 1)
    metrics = {
        "total_chars": n_total,
        "target_unicode_chars": n_target,
        "target_ratio": round(target_ratio, 3),
        "garbled_ratio": round(garbled_ratio, 3),
        "latin_alpha_ratio": round(n_latin_alpha / max(n_total, 1), 3),
    }

    # Clean Unicode text: strong presence of target script and low garbled/legacy glyph corruption
    if n_target >= 40 and target_ratio >= 0.30 and garbled_ratio <= 0.04:
        return "unicode-text", metrics
    if target_ratio >= 0.45 and garbled_ratio <= 0.06:
        return "unicode-text", metrics
    return "legacy-font", metrics


def extract_copyright_and_mismatch(full_text: str, api_license: str) -> tuple[str, str]:
    clean = " ".join(full_text.split())
    hits: list[str] = []
    for m in COPYRIGHT_PAT.finditer(clean):
        s = m.group(1).strip()
        if s and s not in hits:
            hits.append(s)
        if len(hits) >= 3:
            break
    snippet = " | ".join(hits)[:320] if hits else ""
    low = clean.lower()

    has_restrictive = any(
        k in low
        for k in ["all rights reserved", "no part of this", "not be reproduced", "not to be republished", "prior permission", "© ncert"]
    )
    has_cc = any(k in low for k in ["creative commons", "cc by", "cc-by"])

    api_is_open = api_license.upper() in {"CC BY 4.0", "CC BY-SA 4.0"}
    if len(re.sub(r"\s+", "", clean)) < 40:
        return "", "unreadable_scanned"
    if api_is_open and has_restrictive and not has_cc:
        return snippet, "mismatch_restrictive_notice_in_pdf"
    if not api_is_open and has_cc and not has_restrictive:
        return snippet, "mismatch_open_in_pdf_restricted_in_api"
    if api_is_open and has_cc:
        return snippet, "match_cc_confirmed"
    if snippet:
        return snippet, "unconfirmed_institutional_notice_no_explicit_cc"
    return "", "no_copyright_notice_found_in_sampled_pages"


def _inspect_one(idx: int, it: dict, lang: str) -> dict:
    do_id = it["identifier"]
    read_raw = _fetch_bytes(f"https://diksha.gov.in/api/content/v1/read/{do_id}")
    meta = json.loads(read_raw.decode("utf-8", "ignore")).get("result", {}).get("content", {})
    url = meta.get("artifactUrl") or it.get("artifactUrl")
    api_lic = str(meta.get("license") or it.get("license") or "MISSING")
    api_cr = str(meta.get("copyright") or it.get("copyright") or "")

    try:
        pdf_bytes = _fetch_bytes(url, max_bytes=60_000_000)
        with tempfile.NamedTemporaryFile(suffix=".pdf") as tf:
            tf.write(pdf_bytes)
            tf.flush()
            pages, full_txt = _pdftotext_pages(Path(tf.name))
        pdf_cls, metrics = classify_pdf_text(full_txt, lang)
        cr_snip, mm_status = extract_copyright_and_mismatch(full_txt[:15000] + "\n" + full_txt[-10000:], api_lic)
        err = None
    except Exception as exc:
        pages = 0
        pdf_cls = "download_or_parse_error"
        metrics = {}
        cr_snip = ""
        mm_status = "error"
        err = str(exc)

    rec = {
        "index": idx,
        "identifier": do_id,
        "name": meta.get("name") or it.get("name"),
        "board": meta.get("board") or it.get("board"),
        "gradeLevel": meta.get("gradeLevel") or it.get("gradeLevel"),
        "subject": meta.get("subject") or it.get("subject"),
        "pages": pages,
        "api_license": api_lic,
        "api_copyright": api_cr,
        "pdf_class": pdf_cls,
        "unicode_extraction_ok": pdf_cls == "unicode-text",
        "metrics": metrics,
        "copyright_evidence": cr_snip[:160] if mm_status.startswith("explicit_") else "",
        "mismatch_status": mm_status,
        "artifact_url": url,
        "error": err,
    }
    print(f"[{lang} {idx:02d}/30] {do_id} | {meta.get('gradeLevel')} | api={api_lic} | cls={pdf_cls} | mm={mm_status}", flush=True)
    return rec


def audit_language(lang: str, medium: str) -> dict:
    sampled = _stratified_sample_30(medium, seed=42)
    records_by_idx: dict[int, dict] = {}
    with ThreadPoolExecutor(max_workers=6) as pool:
        futs = {pool.submit(_inspect_one, idx, it, lang): idx for idx, it in enumerate(sampled, start=1)}
        for fut in as_completed(futs):
            rec = fut.result()
            records_by_idx[rec["index"]] = rec

    records = [records_by_idx[i] for i in sorted(records_by_idx)]
    class_counts = Counter(r["pdf_class"] for r in records)
    mismatch_counts = Counter(r["mismatch_status"] for r in records)
    api_license_counts = Counter(r["api_license"] for r in records)

    n = len(records)
    n_unicode = class_counts["unicode-text"]
    return {
        "language": lang,
        "medium": medium,
        "sampled_count": n,
        "api_license_counts": dict(api_license_counts),
        "pdf_class_counts": dict(class_counts),
        "unicode_extraction_success_rate": round(n_unicode / n, 4) if n else 0.0,
        "any_text_extraction_rate": round((n_unicode + class_counts["legacy-font"]) / n, 4) if n else 0.0,
        "mismatch_counts": dict(mismatch_counts),
        "records": records,
    }


def main() -> int:
    report = {
        "note": "Inspection-only 30-item pilot per language (gu, kn). No OCR, no bulk download, no ingestion.",
        "gu": audit_language("gu", "Gujarati"),
        "kn": audit_language("kn", "Kannada"),
    }
    out_path = ROOT / "data" / "diksha_gu_kn_pilot.json"
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nSaved DIKSHA pilot report to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

