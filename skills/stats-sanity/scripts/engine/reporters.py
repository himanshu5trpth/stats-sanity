"""Formatters: razor-sharp terminal report, JSON, Markdown, and offline HTML Statistical Sanity Ledger."""

from __future__ import annotations

import html
import json

from .models import (
    ALIAS,
    PROJECT_NAME,
    STATUS_FAIL,
    STATUS_PASS,
    STATUS_UNKNOWN,
    STATUS_WARNING,
    VERSION,
    AuditReport,
)


def render_terminal(report: AuditReport, *, verbose: bool = False, quiet: bool = False) -> str:
    c = report.summary_counts
    if quiet:
        return (
            f"{report.status} | Score {report.sanity_score}/100 ({report.verdict}) | "
            f"PASS={c['pass']} FAIL={c['fail']} WARN={c['warning']} UNKNOWN={c['unknown']}\n"
        )

    lines = [
        f"=== {PROJECT_NAME} ({ALIAS}) v{VERSION} — Statistical Sanity Audit ===",
        f"Target:   {report.target}",
        f"Settings: alpha={report.alpha} | tol={report.tol} | rounding={report.rounding} | tails={report.tails}",
        f"Status:   [{report.status}]  Sanity Score: {report.sanity_score}/100  ({report.verdict})",
        f"Editor:   {report.verdict_quip}",
        (
            "Counts:   "
            f"PASS={c['pass']}  FAIL={c['fail']}  WARNING={c['warning']}  "
            f"UNKNOWN={c['unknown']}  NOT_RUN={c['not_run']}"
        ),
        "",
    ]

    if report.findings:
        lines.append(f"Red-Ink Findings ({len(report.findings)}):")
        for idx, f in enumerate(report.findings, start=1):
            flip_tag = " [ALPHA DECISION FLIP]" if f.decision_flip else ""
            lines.append(
                f"\n[{idx}] [{f.status}] {f.rule_id} ({f.category}){flip_tag} — {f.title}"
            )
            lines.append(f"    Where:    {f.location}")
            lines.append(f"    Detail:   {f.message}")
            if f.reported is not None or f.expected is not None:
                lines.append(f"    Values:   reported={f.reported} | expected={f.expected}")
            if f.fix:
                lines.append(f"    Fix:      {f.fix}")
            if verbose and f.quip:
                lines.append(f"    CopyNote: {f.quip}")
    else:
        lines.append("Red-Ink Findings: None. Every checked number survived the desk edit.")

    if report.pvalue_checks:
        lines.append("\nP-Value Recomputations:")
        for pv in report.pvalue_checks:
            rec_s = f"{pv.recomputed_p:.6g}" if pv.recomputed_p is not None else "N/A"
            rep_s = f"{pv.reported_op} {pv.reported_p:g}" if pv.reported_p is not None else "none"
            flip = " [DECISION FLIP]" if pv.decision_flip else ""
            lines.append(
                f"  - [{pv.status}]{flip} {pv.label}: reported p {rep_s} | recomputed p={rec_s} "
                f"({pv.tails}-tailed, {pv.backend})"
            )
            if verbose and pv.note:
                lines.append(f"    Note: {pv.note}")

    if report.grim_checks:
        lines.append("\nGRIM / GRIMMER Granularity Checks:")
        for g in report.grim_checks:
            sd_part = f" | SD={g.sd_str} ({g.grimmer_status})" if g.sd_str else ""
            lines.append(
                f"  - [{g.grim_status}] {g.label}: mean={g.mean_str}, n={g.n}, items={g.items}, "
                f"nearest={g.nearest_valid_mean}{sd_part}"
            )
            if verbose and g.note:
                lines.append(f"    Note: {g.note}")

    if report.sample_recalcs:
        lines.append("\nRaw Sample Recalculations (source CSV untouched):")
        for sr in report.sample_recalcs:
            lines.append(
                f"  - {sr.group} (n={sr.n}): mean={sr.mean:.4f}, sd={sr.sd:.4f}, se={sr.se:.4f}, "
                f"median={sr.median:.4f}, IQR={sr.iqr:.4f}, 95% t-CI=[{sr.ci95_low:.4f}, {sr.ci95_high:.4f}]"
            )

    if report.candidate_fixes:
        lines.append("\nNon-Destructive Candidate Fixes:")
        for cf in report.candidate_fixes:
            lines.append(
                f"  - {cf.location} -> {cf.field}: {cf.reported} => {cf.candidate_value} ({cf.reason})"
            )

    return "\n".join(lines) + "\n"


def render_json(report: AuditReport) -> str:
    return json.dumps(report.to_dict(), indent=2) + "\n"


def render_markdown(report: AuditReport) -> str:
    c = report.summary_counts
    lines = [
        f"# {PROJECT_NAME} — Statistical Sanity Report",
        "",
        f"- **Target**: `{report.target}`",
        f"- **Status**: **{report.status}** (Sanity Score: **{report.sanity_score}/100**, *{report.verdict}*)",
        f"- **Editor Note**: {report.verdict_quip}",
        f"- **Settings**: `alpha={report.alpha}`, `tol={report.tol}`, `rounding={report.rounding}`, `tails={report.tails}`",
        f"- **Counts**: PASS `{c['pass']}` | FAIL `{c['fail']}` | WARNING `{c['warning']}` | UNKNOWN `{c['unknown']}` | NOT_RUN `{c['not_run']}`",
        "",
    ]

    if report.findings:
        lines.append(f"## Findings ({len(report.findings)})")
        lines.append("")
        for idx, f in enumerate(report.findings, start=1):
            flip = " `ALPHA DECISION FLIP`" if f.decision_flip else ""
            lines.append(f"### {idx}. [{f.status}] {f.title} (`{f.rule_id}`){flip}")
            lines.append(f"- **Location**: `{f.location}`")
            lines.append(f"- **Detail**: {f.message}")
            if f.reported is not None or f.expected is not None:
                lines.append(f"- **Reported vs Expected**: `{f.reported}` vs `{f.expected}`")
            if f.fix:
                lines.append(f"- **Fix**: {f.fix}")
            lines.append("")
    else:
        lines.append("## Findings\n\nNo statistical sanity violations detected.\n")

    if report.pvalue_checks:
        lines.extend([
            "## P-Value Recomputations",
            "",
            "| Claim | Test | Reported p | Recomputed p | Status | Alpha Flip |",
            "| --- | --- | --- | ---: | --- | --- |",
        ])
        for pv in report.pvalue_checks:
            rep = f"{pv.reported_op} {pv.reported_p:g}" if pv.reported_p is not None else "N/A"
            rec = f"{pv.recomputed_p:.6g}" if pv.recomputed_p is not None else "N/A"
            lines.append(
                f"| {pv.label} | `{pv.test_type}` | `{rep}` | `{rec}` | **{pv.status}** | {'YES' if pv.decision_flip else 'no'} |"
            )
        lines.append("")

    if report.grim_checks:
        lines.extend([
            "## GRIM & GRIMMER Grid",
            "",
            "| Label | Mean | n | Items | GRIM | Nearest Valid | GRIMMER |",
            "| --- | ---: | ---: | ---: | --- | ---: | --- |",
        ])
        for g in report.grim_checks:
            lines.append(
                f"| {g.label} | `{g.mean_str}` | `{g.n}` | `{g.items}` | **{g.grim_status}** | `{g.nearest_valid_mean}` | `{g.grimmer_status}` |"
            )
        lines.append("")

    if report.candidate_fixes:
        lines.extend([
            "## Non-Destructive Candidate Fixes",
            "",
            "| Location | Field | Reported | Candidate | Reason |",
            "| --- | --- | --- | --- | --- |",
        ])
        for cf in report.candidate_fixes:
            lines.append(
                f"| {cf.location} | `{cf.field}` | `{cf.reported}` | `{cf.candidate_value}` | {cf.reason} |"
            )
        lines.append("")

    return "\n".join(lines) + "\n"


def render_html_ledger(report: AuditReport) -> str:
    """Single-file offline dark-mode Statistical Sanity Ledger (zero external assets)."""
    data_json = json.dumps(report.to_dict()).replace("</", "<\\/")
    c = report.summary_counts
    flips = sum(1 for f in report.findings if f.decision_flip)
    score_color = (
        "#10b981"
        if report.status == STATUS_PASS
        else ("#f59e0b" if report.status in (STATUS_WARNING, STATUS_UNKNOWN) else "#ef4444")
    )

    esc_target = html.escape(report.target)
    esc_verdict = html.escape(report.verdict)
    esc_quip = html.escape(report.verdict_quip)

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{PROJECT_NAME} — Statistical Sanity Ledger</title>
<style>
  :root {{
    --bg: #090e1a; --panel: #111827; --panel2: #0f172a; --border: #1e293b;
    --text: #f1f5f9; --muted: #94a3b8; --accent: #38bdf8;
    --pass: #10b981; --fail: #ef4444; --warn: #f59e0b; --unk: #a78bfa; --notrun: #64748b;
  }}
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif; background: var(--bg); color: var(--text); line-height: 1.5; }}
  header {{ padding: 24px 32px; border-bottom: 1px solid var(--border); background: linear-gradient(135deg, #0b1222 0%, #111827 100%); display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 16px; }}
  .brand h1 {{ margin: 0; font-size: 1.55rem; letter-spacing: -0.02em; }}
  .brand p {{ margin: 4px 0 0; color: var(--muted); font-size: 0.9rem; }}
  .score-box {{ display: flex; align-items: center; gap: 16px; background: var(--panel2); border: 1px solid var(--border); padding: 14px 22px; border-radius: 12px; }}
  .score-num {{ font-size: 2.2rem; font-weight: 800; color: {score_color}; }}
  main {{ max-width: 1220px; margin: 0 auto; padding: 24px 32px 64px; }}
  .kpis {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(160px, 1fr)); gap: 12px; margin-bottom: 24px; }}
  .kpi {{ background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 14px 16px; }}
  .kpi h3 {{ margin: 0 0 4px; font-size: 0.75rem; text-transform: uppercase; color: var(--muted); letter-spacing: 0.06em; }}
  .kpi .val {{ font-size: 1.6rem; font-weight: 700; }}
  h2 {{ margin: 28px 0 12px; font-size: 1.15rem; border-bottom: 1px solid var(--border); padding-bottom: 6px; }}
  .filters {{ display: flex; gap: 8px; flex-wrap: wrap; margin-bottom: 16px; }}
  .filters button {{ background: var(--panel); color: var(--text); border: 1px solid var(--border); padding: 6px 14px; border-radius: 999px; cursor: pointer; font-size: 0.85rem; }}
  .filters button.active {{ border-color: var(--accent); color: var(--accent); background: #0c192c; }}
  .row-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(340px, 1fr)); gap: 14px; }}
  .row-card {{ background: var(--panel); border: 1px solid var(--border); border-left: 4px solid var(--pass); border-radius: 10px; padding: 16px; }}
  .row-card.FAIL {{ border-left-color: var(--fail); }}
  .row-card.WARNING {{ border-left-color: var(--warn); }}
  .row-card.UNKNOWN {{ border-left-color: var(--unk); }}
  .badge {{ display: inline-block; padding: 2px 8px; border-radius: 4px; font-size: 0.72rem; font-weight: 700; text-transform: uppercase; margin-right: 6px; background: #1e293b; color: var(--text); }}
  .badge.PASS {{ background: rgba(16,185,129,0.18); color: var(--pass); }}
  .badge.FAIL {{ background: rgba(239,68,68,0.2); color: var(--fail); }}
  .badge.WARNING {{ background: rgba(245,158,11,0.2); color: var(--warn); }}
  .badge.UNKNOWN {{ background: rgba(167,139,250,0.2); color: var(--unk); }}
  .badge.FLIP {{ background: #991b1b; color: #fecaca; }}
  .kv {{ font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 0.78rem; color: var(--muted); margin: 8px 0; word-break: break-word; }}
  .check-item {{ font-size: 0.85rem; padding: 6px 8px; margin-top: 6px; border-radius: 6px; background: var(--panel2); border: 1px solid var(--border); }}
  table {{ width: 100%; border-collapse: collapse; background: var(--panel); border: 1px solid var(--border); border-radius: 10px; overflow: hidden; margin-top: 8px; font-size: 0.88rem; }}
  th, td {{ padding: 10px 12px; text-align: left; border-bottom: 1px solid var(--border); }}
  th {{ background: var(--panel2); color: var(--muted); font-size: 0.75rem; text-transform: uppercase; letter-spacing: 0.05em; }}
  .fix-note {{ color: #6ee7b7; font-size: 0.85rem; }}
  .quip {{ color: var(--muted); font-style: italic; font-size: 0.82rem; margin-top: 4px; }}
</style>
</head>
<body>
<header>
  <div class="brand">
    <h1>{PROJECT_NAME} ({ALIAS}) — Statistical Sanity Ledger</h1>
    <p>Target: <code>{esc_target}</code> &bull; &alpha;={report.alpha} &bull; tol={report.tol} &bull; rounding={report.rounding} &bull; tails={report.tails}</p>
  </div>
  <div class="score-box">
    <div class="score-num">{report.sanity_score}/100</div>
    <div>
      <span class="badge {report.status}">{report.status}</span> <strong>{esc_verdict}</strong><br>
      <span style="color:var(--muted);font-size:0.84rem;">{esc_quip}</span>
    </div>
  </div>
</header>
<main>
  <section class="kpis">
    <div class="kpi"><h3>Passed Checks</h3><div class="val" style="color:var(--pass)">{c['pass']}</div></div>
    <div class="kpi"><h3>Failures</h3><div class="val" style="color:var(--fail)">{c['fail']}</div></div>
    <div class="kpi"><h3>Rounding Warnings</h3><div class="val" style="color:var(--warn)">{c['warning']}</div></div>
    <div class="kpi"><h3>Unknown / Skipped</h3><div class="val" style="color:var(--unk)">{c['unknown']}</div></div>
    <div class="kpi"><h3>Alpha Decision Flips</h3><div class="val" style="color:var(--fail)">{flips}</div></div>
  </section>

  <h2>Row-Level Audit Cards</h2>
  <div class="filters" id="row-filters"></div>
  <section class="row-grid" id="row-cards"></section>

  <h2>Recomputed vs Reported P-Values</h2>
  <section id="pvalue-section"></section>

  <h2>GRIM &amp; GRIMMER Granularity Grid</h2>
  <section id="grim-section"></section>

  <h2>Non-Destructive Candidate Fixes</h2>
  <section id="fix-section"></section>
</main>
<script>
const LEDGER = {data_json};
const esc = s => String(s ?? '').replace(/[&<>"']/g, m => ({{'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}}[m]));

let activeFilter = 'ALL';
const filterEl = document.getElementById('row-filters');
const cardsEl = document.getElementById('row-cards');
const statuses = ['ALL', 'FAIL', 'WARNING', 'UNKNOWN', 'PASS'];

function renderRows() {{
  filterEl.innerHTML = '';
  statuses.forEach(st => {{
    const count = st === 'ALL' ? LEDGER.row_audits.length : LEDGER.row_audits.filter(r => r.status === st).length;
    const b = document.createElement('button');
    b.textContent = `${{st}} (${{count}})`;
    if (st === activeFilter) b.className = 'active';
    b.onclick = () => {{ activeFilter = st; renderRows(); }};
    filterEl.appendChild(b);
  }});
  const rows = activeFilter === 'ALL' ? LEDGER.row_audits : LEDGER.row_audits.filter(r => r.status === activeFilter);
  if (!rows.length) {{
    cardsEl.innerHTML = '<div class="row-card">No rows match this filter.</div>';
    return;
  }}
  cardsEl.innerHTML = rows.map(r => `
    <article class="row-card ${{esc(r.status)}}">
      <div><span class="badge ${{esc(r.status)}}">${{esc(r.status)}}</span> <strong>${{esc(r.row_label)}}</strong></div>
      <div class="kv">${{Object.entries(r.raw_values).slice(0, 8).map(([k,v]) => `${{esc(k)}}=${{esc(v)}}`).join(' &bull; ')}}</div>
      ${{r.checks.map(ch => `
        <div class="check-item">
          <span class="badge ${{esc(ch.status)}}">${{esc(ch.status)}}</span>
          <strong>${{esc(ch.title)}}</strong><br>
          <span style="color:var(--muted)">${{esc(ch.message)}}</span>
        </div>
      `).join('')}}
    </article>
  `).join('');
}}
renderRows();

const pvEl = document.getElementById('pvalue-section');
if (LEDGER.pvalue_checks.length) {{
  pvEl.innerHTML = `<table><thead><tr><th>Claim</th><th>Test</th><th>Stat / df</th><th>Reported p</th><th>Recomputed p</th><th>Status</th><th>Notes</th></tr></thead><tbody>
    ${{LEDGER.pvalue_checks.map(p => `<tr>
      <td>${{esc(p.label)}}</td>
      <td><code>${{esc(p.test_type)}}</code> (${{esc(p.tails)}})</td>
      <td><code>${{esc(p.statistic)}}</code> (df=${{esc(p.df1)}}${{p.df2 !== null ? ', ' + esc(p.df2) : ''}})</td>
      <td><code>${{p.reported_p !== null ? esc(p.reported_op + ' ' + p.reported_p) : 'N/A'}}</code></td>
      <td><code>${{p.recomputed_p !== null ? Number(p.recomputed_p).toPrecision(5) : 'N/A'}}</code></td>
      <td><span class="badge ${{esc(p.status)}}">${{esc(p.status)}}</span>${{p.decision_flip ? '<span class="badge FLIP">ALPHA FLIP</span>' : ''}}</td>
      <td>${{esc(p.note)}}</td>
    </tr>`).join('')}}
  </tbody></table>`;
}} else {{
  pvEl.innerHTML = '<p style="color:var(--muted)">No p-value claims evaluated.</p>';
}}

const grimEl = document.getElementById('grim-section');
if (LEDGER.grim_checks.length) {{
  grimEl.innerHTML = `<table><thead><tr><th>Label</th><th>Mean</th><th>n</th><th>Items</th><th>GRIM</th><th>Nearest Valid</th><th>GRIMMER (SD)</th></tr></thead><tbody>
    ${{LEDGER.grim_checks.map(g => `<tr>
      <td>${{esc(g.label)}}</td>
      <td><code>${{esc(g.mean_str)}}</code></td>
      <td>${{esc(g.n)}}</td>
      <td>${{esc(g.items)}}</td>
      <td><span class="badge ${{esc(g.grim_status)}}">${{esc(g.grim_status)}}</span></td>
      <td><code>${{esc(g.nearest_valid_mean)}}</code></td>
      <td>${{g.sd_str ? `<code>${{esc(g.sd_str)}}</code> <span class="badge ${{esc(g.grimmer_status)}}">${{esc(g.grimmer_status)}}</span>` : '<span style="color:var(--muted)">NOT_RUN</span>'}}</td>
    </tr>`).join('')}}
  </tbody></table>`;
}} else {{
  grimEl.innerHTML = '<p style="color:var(--muted)">No integer-scale GRIM cells evaluated.</p>';
}}

const fixEl = document.getElementById('fix-section');
if (LEDGER.candidate_fixes.length) {{
  fixEl.innerHTML = `<p class="fix-note">Source files are never overwritten. Apply or inspect these candidate corrections separately:</p>
  <table><thead><tr><th>Location</th><th>Field</th><th>Reported</th><th>Candidate</th><th>Reason</th></tr></thead><tbody>
    ${{LEDGER.candidate_fixes.map(c => `<tr>
      <td>${{esc(c.location)}}</td>
      <td><code>${{esc(c.field)}}</code></td>
      <td><code>${{esc(c.reported)}}</code></td>
      <td><code style="color:var(--pass)">${{esc(c.candidate_value)}}</code></td>
      <td>${{esc(c.reason)}}</td>
    </tr>`).join('')}}
  </tbody></table>`;
}} else {{
  fixEl.innerHTML = '<p style="color:var(--muted)">No candidate fixes required.</p>';
}}
</script>
</body>
</html>
"""
