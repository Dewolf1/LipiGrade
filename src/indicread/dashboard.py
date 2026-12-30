"""Generate a self-contained interactive HTML benchmark explorer dashboard."""

from __future__ import annotations

import html
import json
from pathlib import Path

from indicread.dataset import BenchmarkRecord
from indicread.scripts import LANGUAGE_NAMES


def render_dashboard_html(
    report: dict,
    records: list[BenchmarkRecord],
    out_path: str | Path,
) -> Path:
    """Write a standalone zero-dependency HTML dashboard visualizing IndicRead results."""
    totals = report.get("corpus_totals", {})
    test_results = report.get("test_results", {})
    within_sw = report.get("within_storyweaver_t1_4", {})
    fixed_win = report.get("fixed_window_t1_4", {})
    full_wc_rho = report.get("full_t1_4_word_count_rho", {})
    lolo = report.get("lolo_zero_shot", {})
    cross = report.get("cross_lingual_parallel", {})
    disagreements = report.get("sample_disagreements", {})

    lang_counts: dict[str, int] = {}
    for r in records:
        lang_counts[r.language] = lang_counts.get(r.language, 0) + 1

    # Compact passage sample payload for interactive inspection in browser (up to 15/lang from test)
    samples_payload = []
    per_lang_cap: dict[str, int] = {}
    for r in records:
        if r.split != "test":
            continue
        if per_lang_cap.get(r.language, 0) >= 15:
            continue
        per_lang_cap[r.language] = per_lang_cap.get(r.language, 0) + 1
        samples_payload.append({
            "id": r.id,
            "lang": r.language,
            "lang_name": LANGUAGE_NAMES.get(r.language, r.language),
            "tier": r.difficulty_tier,
            "words": r.word_count,
            "title": r.source_title,
            "license": r.license,
            "text": r.text,
        })

    summary_rows_html: list[str] = []
    for lang in sorted(test_results):
        rows = {item["scorer_name"]: item for item in test_results[lang]}
        ir = rows.get("indicread_calibrated", {})
        hrs = rows.get("hindi_readability_hgl", {})
        sinha = rows.get("sinha_structural", {})
        sf = rows.get("structural_formula", {})
        sw = within_sw.get(lang, {})
        fw = fixed_win.get(lang, {})
        ll = lolo.get(lang, {})
        lang_label = html.escape(f"{LANGUAGE_NAMES.get(lang, lang)} ({lang})")
        ir_rho = ir.get("spearman_rho", 0.0)
        bar_w = int(round(max(0.0, min(1.0, ir_rho)) * 100))
        hrs_cell = (
            f"{hrs['spearman_rho']:.3f}"
            if lang == "hi" and isinstance(hrs.get("spearman_rho"), (int, float))
            else "not applicable"
        )
        sw_cell = (
            f"{sw['spearman_rho']:.3f}"
            if isinstance(sw.get("spearman_rho"), (int, float))
            else str(sw.get("status", "insufficient data"))
        )
        fw_cal = fw.get("calibrated", {}) if isinstance(fw, dict) else {}
        fw_sf = fw.get("structural_formula", {}) if isinstance(fw, dict) else {}
        fw_cell = (
            f"{fw_cal['spearman_rho']:.3f} vs {fw_sf['spearman_rho']:.3f}"
            if isinstance(fw_cal.get("spearman_rho"), (int, float)) and isinstance(fw_sf.get("spearman_rho"), (int, float))
            else str(fw.get("status", "insufficient data") if isinstance(fw, dict) else "insufficient data")
        )
        wc_r = full_wc_rho.get(lang)
        wc_cell = f"{wc_r:.3f}" if isinstance(wc_r, (int, float)) else "insufficient data"
        ll_cell = (
            f"{ll['spearman_rho']:.3f}"
            if isinstance(ll.get("spearman_rho"), (int, float))
            else str(ll.get("status", "insufficient data"))
        )
        summary_rows_html.append(
            f"<tr>"
            f"<td><strong>{lang_label}</strong></td>"
            f"<td>{lang_counts.get(lang, 0)}</td>"
            f"<td>{ir.get('n_passages', 0)} ({ir.get('n_documents', 0)})</td>"
            f"<td><div class='bar-wrap'><div class='bar-fill' style='width:{bar_w}%'></div><span>{ir_rho:.3f}</span></div></td>"
            f"<td>{ir.get('qwk', 0.0):.3f}</td>"
            f"<td>{ir.get('mae', 0.0):.3f}</td>"
            f"<td>{hrs_cell}</td>"
            f"<td>{sinha.get('spearman_rho', 0.0):.3f}</td>"
            f"<td>{sf.get('spearman_rho', 0.0):.3f}</td>"
            f"<td>{fw_cell}</td>"
            f"<td>{wc_cell}</td>"
            f"<td>{sw_cell}</td>"
            f"<td>{ll_cell}</td>"
            f"</tr>"
        )

    embedded_json = (
        json.dumps(
            {
                "samples": samples_payload,
                "disagreements": disagreements,
            },
            ensure_ascii=False,
        )
        # The JSON is inlined in a <script> block, so passage text must not be
        # able to terminate it (e.g. a literal "</script>") or open an HTML
        # comment. Unicode escapes keep the JSON valid and decode identically.
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("&", "\\u0026")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )

    page = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>IndicRead Benchmark Dashboard</title>
<style>
  :root {{
    --bg: #0f172a; --card: #1e293b; --border: #334155;
    --text: #e2e8f0; --muted: #94a3b8; --accent: #38bdf8; --good: #34d399;
  }}
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; font-family: system-ui, -apple-system, sans-serif; background: var(--bg); color: var(--text); line-height: 1.5; }}
  .wrap {{ max-width: 1220px; margin: 0 auto; padding: 28px 20px 60px; }}
  h1 {{ margin: 0 0 6px; font-size: 28px; }}
  .sub {{ color: var(--muted); margin-bottom: 24px; }}
  .kpis {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(190px, 1fr)); gap: 14px; margin-bottom: 26px; }}
  .kpi {{ background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 14px 16px; }}
  .kpi .label {{ color: var(--muted); font-size: 12px; text-transform: uppercase; letter-spacing: 0.05em; }}
  .kpi .val {{ font-size: 24px; font-weight: 700; margin-top: 4px; color: var(--accent); }}
  .panel {{ background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 18px; margin-bottom: 22px; overflow-x: auto; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 14px; }}
  th, td {{ padding: 9px 10px; border-bottom: 1px solid var(--border); text-align: left; white-space: nowrap; }}
  th {{ color: var(--muted); font-weight: 600; font-size: 12px; text-transform: uppercase; }}
  .bar-wrap {{ position: relative; background: #0f172a; border-radius: 6px; height: 22px; width: 115px; overflow: hidden; display: flex; align-items: center; padding: 0 8px; }}
  .bar-fill {{ position: absolute; left: 0; top: 0; bottom: 0; background: rgba(56, 189, 248, 0.28); }}
  .bar-wrap span {{ position: relative; z-index: 1; font-weight: 600; }}
  .controls {{ display: flex; gap: 12px; flex-wrap: wrap; margin-bottom: 14px; align-items: center; }}
  select, input {{ background: #0f172a; color: var(--text); border: 1px solid var(--border); border-radius: 8px; padding: 7px 10px; font-size: 14px; }}
  .card-item {{ border: 1px solid var(--border); border-radius: 8px; padding: 12px; margin-bottom: 10px; background: #0f172a; }}
  .meta {{ font-size: 12px; color: var(--muted); margin-bottom: 6px; }}
  .badge {{ display: inline-block; padding: 2px 7px; border-radius: 99px; font-size: 11px; background: rgba(52, 211, 153, 0.16); color: var(--good); margin-right: 6px; }}
</style>
</head>
<body>
<div class="wrap">
  <h1>IndicRead Benchmark Dashboard</h1>
  <div class="sub">Unvalidated difficulty-proxy benchmark across 10 Indian languages &amp; 8 Brahmi scripts (CC BY 4.0 + CC BY-SA 4.0). Unwindowed Tiers 1–4 are length-confounded; fixed-window T1–4 is the primary length-controlled evaluation.</div>

  <div class="kpis">
    <div class="kpi"><div class="label">Audited Passages</div><div class="val">{totals.get('all', len(records))}</div></div>
    <div class="kpi"><div class="label">Languages / Scripts</div><div class="val">{len(lang_counts)} / 8</div></div>
    <div class="kpi"><div class="label">Held-Out Test</div><div class="val">{totals.get('test', 0)}</div></div>
    <div class="kpi"><div class="label">Parallel Groups (3+ Langs)</div><div class="val">{cross.get('parallel_groups', 0)}</div></div>
    <div class="kpi"><div class="label">Cross-Lang Score Std</div><div class="val">{cross.get('mean_cross_lang_std', 0.0):.3f}</div></div>
  </div>

  <div class="panel">
    <h2 style="margin-top:0;font-size:18px;">Held-Out Test Split Evaluation</h2>
    <table>
      <thead>
        <tr>
          <th>Language</th><th>Total</th><th>Test (Docs)</th>
          <th>IndicRead Spearman</th><th>QWK</th><th>MAE</th>
          <th>HRS/HGL rho</th><th>Sinha rho</th><th>Structural Formula rho</th>
          <th>Fixed-Win T1–4 (Cal vs SF)</th><th>Full T1–4 rho(wc,tier)</th>
          <th>T1–4 Only (length-confounded)</th><th>LOLO Zero-Shot rho</th>
        </tr>
      </thead>
      <tbody>
        {"".join(summary_rows_html)}
      </tbody>
    </table>
  </div>

  <div class="panel">
    <h2 style="margin-top:0;font-size:18px;">Test Passage &amp; Disagreement Explorer</h2>
    <div class="controls">
      <label>Language:
        <select id="langSel"></select>
      </label>
      <label>View:
        <select id="viewSel">
          <option value="samples">Test Samples</option>
          <option value="disagreements">Top Proxy Disagreements</option>
        </select>
      </label>
    </div>
    <div id="listBox"></div>
  </div>
</div>

<script>
const DATA = {embedded_json};
const langSel = document.getElementById("langSel");
const viewSel = document.getElementById("viewSel");
const listBox = document.getElementById("listBox");
const langs = [...new Set(DATA.samples.map(s => s.lang))].sort();
for (const l of langs) {{
  const opt = document.createElement("option");
  opt.value = l;
  opt.textContent = l;
  langSel.appendChild(opt);
}}
function esc(s) {{
  return String(s).replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;");
}}
function render() {{
  const lang = langSel.value;
  const mode = viewSel.value;
  if (mode === "samples") {{
    const items = DATA.samples.filter(s => s.lang === lang);
    listBox.innerHTML = items.map(it => `
      <div class="card-item">
        <div class="meta"><span class="badge">Tier ${{it.tier}}</span><span class="badge">${{esc(it.license)}}</span>${{esc(it.id)}} · ${{esc(it.title)}} · ${{it.words}} words</div>
        <div>${{esc(it.text)}}</div>
      </div>`).join("");
  }} else {{
    const items = DATA.disagreements[lang] || [];
    listBox.innerHTML = items.map(it => `
      <div class="card-item">
        <div class="meta"><span class="badge">Proxy Tier ${{it.difficulty_tier}}</span><span class="badge">Pred ${{it.predicted_score}}</span>err=${{it.signed_error}} · ${{esc(it.id)}} · ${{esc(it.source_title)}}</div>
        <div>${{esc(it.text_preview)}}</div>
      </div>`).join("");
  }}
}}
langSel.addEventListener("change", render);
viewSel.addEventListener("change", render);
render();
</script>
</body>
</html>
"""
    out = Path(out_path)
    out.write_text(page, encoding="utf-8")
    return out

