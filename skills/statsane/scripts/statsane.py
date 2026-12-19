#!/usr/bin/env python3
"""Stats Sanity (`statsane`) — Razor-sharp statistical copy-editor CLI."""

from __future__ import annotations

import argparse
import json
import platform
import shutil
import sys
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from engine.arithmetic_rules import audit_row_arithmetic, grim_check, parse_decimal
from engine.models import (
    ALIAS,
    PROJECT_NAME,
    STATUS_FAIL,
    STATUS_NOT_RUN,
    STATUS_PASS,
    STATUS_PRIORITY,
    STATUS_UNKNOWN,
    STATUS_WARNING,
    VERSION,
    AuditFinding,
    AuditReport,
    CandidateFix,
    RowAudit,
    pydantic_available,
    scipy_available,
    score_and_verdict,
    yaml_available,
)
from engine.adjustments import audit_family, audit_table_adjustments, normalise_method, DEFAULT_TOL, METHOD_LABELS
from engine.reporters import render_html_ledger, render_json, render_markdown, render_terminal
from engine.sample_recalc import compare_samples_to_table
from engine.schema_loader import (
    LoadedTable,
    load_raw_samples,
    load_result_table,
    load_rules,
    parse_apa_tests,
)
from engine.stat_recompute import recompute_and_compare


def _find_demo_dir() -> Path | None:
    candidates = [
        SCRIPT_DIR.parent.parent / "examples" / "submission-eve-results",
        SCRIPT_DIR.parent / "examples" / "submission-eve-results",
        SCRIPT_DIR.parent.parent.parent / "examples" / "submission-eve-results",
    ]
    for cand in candidates:
        if cand.is_dir():
            return cand
    return None


def _find_skill_source_dir() -> Path | None:
    candidates = [
        SCRIPT_DIR.parent,  # when running from installed skills/statsane/scripts/statsane.py
        SCRIPT_DIR.parent / "skill",  # raw working folder
    ]
    for cand in candidates:
        if (cand / "SKILL.md").is_file():
            return cand
    return None


def _load_config(config_path: str | None) -> dict[str, Any]:
    if not config_path:
        return {}
    p = Path(config_path)
    if not p.is_file():
        raise FileNotFoundError(f"Config file not found: {p}")
    return json.loads(p.read_text(encoding="utf-8"))


def _write_or_print(text: str, output_path: str | None, *, dry_run: bool = False) -> None:
    if output_path:
        if dry_run:
            sys.stderr.write(f"[dry-run] Would write {len(text.encode('utf-8'))} bytes to {output_path}\n")
            return
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text, encoding="utf-8")
        sys.stderr.write(f"Wrote report to {out}\n")
    else:
        sys.stdout.write(text)


def _format_report(report: AuditReport, fmt: str, *, verbose: bool = False, quiet: bool = False) -> str:
    f = fmt.lower()
    if f == "json":
        return render_json(report)
    if f == "markdown":
        return render_markdown(report)
    if f == "html":
        return render_html_ledger(report)
    return render_terminal(report, verbose=verbose, quiet=quiet)


def _parse_float_cell(val: str | None) -> float | None:
    if val is None:
        return None
    s = val.strip()
    if not s or s.upper() in ("NA", "N/A", "NAN", "NULL", "NONE", "?"):
        return None
    try:
        return float(s)
    except ValueError:
        return None


def _parse_p_cell(val: str | None) -> tuple[str, float | None]:
    if val is None:
        return "=", None
    s = val.strip()
    if not s or s.upper() in ("NA", "N/A", "NAN", "NULL", "NONE", "?"):
        return "=", None
    for op in ("<=", ">=", "<", ">", "="):
        if s.startswith(op):
            return op, _parse_float_cell(s[len(op) :].strip())
    return "=", _parse_float_cell(s)


def _worst_status(statuses: list[str]) -> str:
    if not statuses:
        return STATUS_NOT_RUN
    return max(statuses, key=lambda st: STATUS_PRIORITY.get(st, 0))


def _row_label(row: dict[str, str], idx: int) -> str:
    for k in ("row_id", "group", "model", "condition", "claim", "name", "id"):
        if k in row and row[k].strip():
            return f"row {idx} ({row[k].strip()})"
    return f"row {idx}"


def _extract_row_pvalue_check(
    row: dict[str, str],
    row_label: str,
    rules: dict[str, Any],
    *,
    alpha: float,
    p_tol: float,
    default_tails: str,
) -> tuple[Any, AuditFinding | None]:
    pv_cfg = rules.get("pvalue_columns", {}) if isinstance(rules.get("pvalue_columns"), dict) else {}
    t_col = pv_cfg.get("test") or next((c for c in ("test_type", "test", "stat_test") if c in row), None)
    s_col = pv_cfg.get("stat") or next((c for c in ("stat", "statistic", "test_stat", "stat_value") if c in row), None)
    p_col = pv_cfg.get("p") or next((c for c in ("reported_p", "p_value", "p") if c in row), None)

    if not t_col or not s_col or not row.get(t_col, "").strip():
        return None, None

    test_type = row[t_col].strip()
    stat = _parse_float_cell(row.get(s_col))
    df1 = _parse_float_cell(row.get(pv_cfg.get("df1", "df1"), row.get("df")))
    df2 = _parse_float_cell(row.get(pv_cfg.get("df2", "df2")))
    n_dec, _ = parse_decimal(row.get(pv_cfg.get("n", "n"), row.get("total_n", "")))
    n_int = int(n_dec) if n_dec is not None else None
    rep_op, rep_p = _parse_p_cell(row.get(p_col)) if p_col else ("=", None)
    row_tails = (row.get(pv_cfg.get("tails", "tails"), "") or "").strip().lower()
    eff_tails = row_tails if row_tails in ("one", "two") else default_tails
    row_alpha = _parse_float_cell(row.get("alpha")) or alpha

    pv = recompute_and_compare(
        label=f"{row_label}: {test_type}={stat}",
        test_type=test_type,
        statistic=stat,
        df1=df1,
        df2=df2,
        n=n_int,
        reported_p=rep_p,
        reported_op=rep_op,
        tails=eff_tails,
        alpha=row_alpha,
        tol=p_tol,
    )
    finding: AuditFinding | None = None
    if pv.status != STATUS_PASS:
        sev = "critical" if pv.decision_flip else ("high" if pv.status == STATUS_FAIL else "medium")
        if pv.status == STATUS_UNKNOWN:
            sev = "low"
        finding = AuditFinding(
            rule_id="STAT-PVAL-002" if pv.decision_flip else "STAT-PVAL-001",
            category="PVALUE_RECOMPUTATION",
            status=pv.status,
            severity=sev,
            location=row_label,
            title=(
                f"Alpha decision flip in {pv.test_type}-test"
                if pv.decision_flip
                else f"P-value check ({pv.test_type}-test)"
            ),
            message=pv.note,
            reported=f"p {pv.reported_op} {pv.reported_p}" if pv.reported_p is not None else None,
            expected=f"{pv.recomputed_p:.6g}" if pv.recomputed_p is not None else None,
            difference=(
                f"{abs(pv.recomputed_p - pv.reported_p):.6g}"
                if (pv.recomputed_p is not None and pv.reported_p is not None)
                else None
            ),
            fix=(
                f"Update reported p-value to {pv.recomputed_p:.6g} ({pv.tails}-tailed)."
                if pv.recomputed_p is not None
                else "Supply missing df or test statistic so the p-value can be recomputed."
            ),
            quip=(
                "Your p-value crossed alpha=0.05 in the wrong direction."
                if pv.decision_flip
                else "The distribution CDF disagrees with the printed p-value."
            ),
            decision_flip=pv.decision_flip,
        )
    return pv, finding


def audit_target(
    target_path: str | Path,
    *,
    rules_path: str | Path | None = None,
    raw_samples_path: str | Path | None = None,
    text_paths: list[Path] | None = None,
    alpha: float = 0.05,
    tol: float = 1e-4,
    rounding: str = "half-even",
    tails: str = "two",
    adjustment_method: str | None = None,
    adjustment_tol: str | float | None = None,
) -> AuditReport:
    """Audit a table file or directory (plus optional rules, raw samples, and prose).

    A table with a raw and an adjusted p-value column (``raw_p`` / ``p_adj``, or ``adjustment`` in the rules) also
    gets its multiple-testing adjustments checked per family; ``adjustment_method`` overrides the rules.
    """
    p = Path(target_path)
    if not p.exists():
        raise FileNotFoundError(f"Audit target not found: {p}")

    table_path: Path | None = None
    extra_texts: list[Path] = list(text_paths or [])
    if p.is_dir():
        for cand_name in ("results.csv", "results.tsv", "results.json"):
            if (p / cand_name).is_file():
                table_path = p / cand_name
                break
        if table_path is None:
            for ext in ("*.csv", "*.tsv", "*.json"):
                matches = [
                    m for m in sorted(p.glob(ext))
                    if "rule" not in m.stem.lower() and "raw" not in m.stem.lower() and "config" not in m.stem.lower()
                ]
                if matches:
                    table_path = matches[0]
                    break
        if rules_path is None:
            for r_name in ("rules.json", "rules.yaml", "rules.yml"):
                if (p / r_name).is_file():
                    rules_path = p / r_name
                    break
        if raw_samples_path is None:
            for s_name in ("raw_folds.csv", "raw_samples.csv", "raw.csv"):
                if (p / s_name).is_file():
                    raw_samples_path = p / s_name
                    break
        if not extra_texts:
            for md in sorted(p.glob("*.md")):
                if md.name.lower() != "readme.md":
                    extra_texts.append(md)
    else:
        table_path = p

    rules = load_rules(rules_path)
    eff_alpha = float(rules.get("alpha", alpha))
    eff_tol = float(rules.get("tol", tol))
    eff_rounding = str(rules.get("rounding", rounding))
    eff_tails = str(rules.get("tails", tails))
    p_tol = float(rules.get("p_tol", max(eff_tol, 0.002)))

    table: LoadedTable | None = load_result_table(table_path) if table_path else None
    samples: dict[str, list[float]] = {}
    if raw_samples_path:
        sm = rules.get("sample_mapping", {}) if isinstance(rules.get("sample_mapping"), dict) else {}
        samples = load_raw_samples(
            raw_samples_path,
            group_col=sm.get("group_col"),
            value_col=sm.get("value_col"),
        )

    findings: list[AuditFinding] = []
    row_audits: list[RowAudit] = []
    grim_checks = []
    pvalue_checks = []
    candidate_fixes: list[CandidateFix] = []
    counts = {"pass": 0, "fail": 0, "warning": 0, "unknown": 0, "not_run": 0}

    def bump(st: str) -> None:
        key = st.lower()
        if key in counts:
            counts[key] += 1

    adjustment_checks: dict[int, list[dict[str, Any]]] = {}
    adjustment_families: list[dict[str, Any]] = []
    if table:
        adjustment_checks, adjustment_findings, adjustment_families = audit_table_adjustments(
            table.rows,
            [_row_label(row, i) for i, row in enumerate(table.rows, start=1)],
            rules,
            alpha=eff_alpha,
            method=adjustment_method,
            tol=adjustment_tol,
        )
        findings.extend(adjustment_findings)
        # A table-level failure has no row to include it in the verdict.
        if not table.rows:
            for finding in adjustment_findings:
                bump(finding.status)
        for idx, row in enumerate(table.rows, start=1):
            label = _row_label(row, idx)
            r_findings, r_grims, r_cands, r_checks = audit_row_arithmetic(
                row,
                idx,
                label,
                rules,
                tol=eff_tol,
                rounding=eff_rounding,
            )
            findings.extend(r_findings)
            grim_checks.extend(r_grims)
            candidate_fixes.extend(r_cands)

            pv, pv_finding = _extract_row_pvalue_check(
                row,
                label,
                rules,
                alpha=eff_alpha,
                p_tol=p_tol,
                default_tails=eff_tails,
            )
            if pv is not None:
                pvalue_checks.append(pv)
                r_checks.append(
                    {
                        "rule_id": "STAT-PVAL-002" if pv.decision_flip else "STAT-PVAL-001",
                        "category": "PVALUE_RECOMPUTATION",
                        "status": pv.status,
                        "title": f"{pv.test_type}-test p-value check",
                        "message": pv.note,
                    }
                )
                if pv_finding is not None:
                    findings.append(pv_finding)
                    if pv.status == STATUS_FAIL and pv.recomputed_p is not None:
                        p_col = next((c for c in ("reported_p", "p_value", "p") if c in row), "p_value")
                        candidate_fixes.append(
                            CandidateFix(
                                location=label,
                                field=p_col,
                                reported=pv.reported_p,
                                candidate_value=f"{pv.recomputed_p:.6g}",
                                reason="Alpha decision flip" if pv.decision_flip else "P-value recomputation mismatch",
                                source="STAT-PVAL",
                            )
                        )

            r_checks.extend(adjustment_checks.get(idx - 1, []))
            for ch in r_checks:
                bump(ch["status"])
            row_status = _worst_status([ch["status"] for ch in r_checks])
            row_audits.append(
                RowAudit(
                    row_index=idx,
                    row_label=label,
                    status=row_status,
                    checks=r_checks,
                    raw_values=row,
                )
            )

    sample_recalcs = []
    if samples and table:
        sr_list, sr_findings, sr_cands, sr_pass = compare_samples_to_table(
            samples,
            table.rows,
            tol=max(eff_tol, 1e-3),
            rounding=eff_rounding,
        )
        sample_recalcs.extend(sr_list)
        findings.extend(sr_findings)
        candidate_fixes.extend(sr_cands)
        counts["pass"] += sr_pass
        for sf in sr_findings:
            bump(sf.status)

    for tp in extra_texts:
        txt = tp.read_text(encoding="utf-8")
        for claim in parse_apa_tests(txt):
            pv = recompute_and_compare(
                label=f"{tp.name}:{claim.label}",
                test_type=claim.test_type,
                statistic=claim.statistic,
                df1=claim.df1,
                df2=claim.df2,
                n=claim.n,
                reported_p=claim.reported_p,
                reported_op=claim.reported_op,
                tails=claim.tails or eff_tails,
                alpha=eff_alpha,
                tol=p_tol,
            )
            pvalue_checks.append(pv)
            bump(pv.status)
            if pv.status != STATUS_PASS:
                findings.append(
                    AuditFinding(
                        rule_id="STAT-PVAL-002" if pv.decision_flip else "STAT-PVAL-001",
                        category="MANUSCRIPT_PVALUE",
                        status=pv.status,
                        severity="critical" if pv.decision_flip else ("high" if pv.status == STATUS_FAIL else "low"),
                        location=f"{tp.name}:L{claim.line_no}",
                        title=f"Manuscript {pv.test_type}-test claim",
                        message=pv.note,
                        reported=f"p {pv.reported_op} {pv.reported_p}" if pv.reported_p is not None else None,
                        expected=f"{pv.recomputed_p:.6g}" if pv.recomputed_p is not None else None,
                        fix=pv.note,
                        quip="Manuscript prose says one thing; the distribution tail says another.",
                        decision_flip=pv.decision_flip,
                    )
                )

    score, overall_status, verdict, quip = score_and_verdict(counts, findings)
    return AuditReport(
        target=str(p),
        alpha=eff_alpha,
        tol=eff_tol,
        rounding=eff_rounding,
        tails=eff_tails,
        status=overall_status,
        sanity_score=score,
        verdict=verdict,
        verdict_quip=quip,
        summary_counts=counts,
        findings=findings,
        row_audits=row_audits,
        grim_checks=grim_checks,
        pvalue_checks=pvalue_checks,
        sample_recalcs=sample_recalcs,
        candidate_fixes=candidate_fixes,
        metadata={
            "table_file": str(table_path) if table_path else None,
            "rules_file": str(rules_path) if rules_path else None,
            "raw_samples_file": str(raw_samples_path) if raw_samples_path else None,
            "scipy_available": scipy_available(),
            "pydantic_available": pydantic_available(),
            "yaml_available": yaml_available(),
            **({"adjustment_families": adjustment_families} if adjustment_families else {}),
        },
    )


def audit_adjustment_values(
    raw_p: list[str],
    reported_adj: list[str],
    *,
    method: str | None,
    alpha: float = 0.05,
    tol: str | float = DEFAULT_TOL,
) -> AuditReport:
    """Audit one family of reported adjusted p-values given on the command line."""
    if len(raw_p) != len(reported_adj):
        raise ValueError("--raw-p and --reported-adj must have the same number of values")
    labels = [f"p {i}" for i in range(1, len(raw_p) + 1)]
    checks, findings, summary = audit_family(
        labels,
        list(raw_p),
        list(reported_adj),
        method=method,
        alpha=alpha,
        tol=tol,
        family_name="command line",
        explicit=method is not None,
    )
    counts = {"pass": 0, "fail": 0, "warning": 0, "unknown": 0, "not_run": 0}
    row_audits = []
    for idx, (label, row_checks) in enumerate(zip(labels, checks), start=1):
        for ch in row_checks:
            counts[ch["status"].lower()] = counts.get(ch["status"].lower(), 0) + 1
        row_audits.append(
            RowAudit(
                row_index=idx,
                row_label=label,
                status=_worst_status([ch["status"] for ch in row_checks]),
                checks=row_checks,
                raw_values={"raw_p": raw_p[idx - 1], "reported_adj": reported_adj[idx - 1]},
            )
        )
    if not any(counts.values()):
        counts["not_run"] = 1
    score, overall_status, verdict, quip = score_and_verdict(counts, findings)
    return AuditReport(
        target="<command line>",
        alpha=alpha,
        tol=float(tol),
        rounding="half-even",
        tails="two",
        status=overall_status,
        sanity_score=score,
        verdict=verdict,
        verdict_quip=quip,
        summary_counts=counts,
        findings=findings,
        row_audits=row_audits,
        metadata={"adjustment_families": [summary]},
    )


def audit_text_claims(
    text: str,
    *,
    source_label: str,
    alpha: float = 0.05,
    tol: float = 0.002,
    rounding: str = "half-even",
    tails: str = "two",
) -> AuditReport:
    """Audit APA/manuscript statistical claims in a file or raw text."""
    claims = parse_apa_tests(text)
    findings: list[AuditFinding] = []
    pvalue_checks = []
    counts = {"pass": 0, "fail": 0, "warning": 0, "unknown": 0, "not_run": 0}

    for claim in claims:
        pv = recompute_and_compare(
            label=claim.label,
            test_type=claim.test_type,
            statistic=claim.statistic,
            df1=claim.df1,
            df2=claim.df2,
            n=claim.n,
            reported_p=claim.reported_p,
            reported_op=claim.reported_op,
            tails=claim.tails or tails,
            alpha=alpha,
            tol=tol,
        )
        pvalue_checks.append(pv)
        counts[pv.status.lower()] = counts.get(pv.status.lower(), 0) + 1
        if pv.status != STATUS_PASS:
            findings.append(
                AuditFinding(
                    rule_id="STAT-PVAL-002" if pv.decision_flip else "STAT-PVAL-001",
                    category="MANUSCRIPT_PVALUE",
                    status=pv.status,
                    severity="critical" if pv.decision_flip else ("high" if pv.status == STATUS_FAIL else "low"),
                    location=f"{source_label}:L{claim.line_no}",
                    title=f"{pv.test_type}-test claim ({claim.raw_text})",
                    message=pv.note,
                    reported=f"p {pv.reported_op} {pv.reported_p}" if pv.reported_p is not None else None,
                    expected=f"{pv.recomputed_p:.6g}" if pv.recomputed_p is not None else None,
                    fix=(
                        f"Replace reported p with {pv.recomputed_p:.6g} ({pv.tails}-tailed)."
                        if pv.recomputed_p is not None
                        else "Supply missing df or test statistic."
                    ),
                    quip="Every stat in prose eventually meets a bored reviewer with R or statsane.",
                    decision_flip=pv.decision_flip,
                )
            )

    if not claims:
        counts["not_run"] = 1

    score, overall_status, verdict, quip = score_and_verdict(counts, findings)
    return AuditReport(
        target=source_label,
        alpha=alpha,
        tol=tol,
        rounding=rounding,
        tails=tails,
        status=overall_status,
        sanity_score=score,
        verdict=verdict,
        verdict_quip=quip,
        summary_counts=counts,
        findings=findings,
        pvalue_checks=pvalue_checks,
        metadata={"claims_parsed": len(claims), "scipy_available": scipy_available()},
    )


def _add_common_flags(p: argparse.ArgumentParser, *, is_subparser: bool = False) -> None:
    sup = argparse.SUPPRESS
    p.add_argument("--rules", metavar="FILE", default=sup if is_subparser else None, help="Path to JSON/YAML rule spec.")
    p.add_argument("--raw-samples", metavar="FILE", default=sup if is_subparser else None, help="Optional raw sample CSV/TSV for non-destructive recalculation.")
    p.add_argument("--alpha", type=float, default=sup if is_subparser else 0.05, help="Significance threshold alpha (default: 0.05).")
    p.add_argument("--tol", type=float, default=sup if is_subparser else 1e-4, help="Numeric arithmetic tolerance (default: 1e-4).")
    p.add_argument("--rounding", choices=["half-even", "half-up"], default=sup if is_subparser else "half-even", help="Rounding convention (default: half-even).")
    p.add_argument("--tails", choices=["two", "one"], default=sup if is_subparser else "two", help="Default hypothesis test tails for z/t (default: two).")
    p.add_argument("--fail-on-warn", action="store_true", default=sup if is_subparser else False, help="Exit 1 on WARNING findings as well as FAIL.")
    p.add_argument("--config", metavar="FILE", default=sup if is_subparser else None, help="Path to JSON configuration file.")
    p.add_argument("--output", "-o", metavar="FILE", default=sup if is_subparser else None, help="Write report output to a file instead of stdout.")
    p.add_argument("--candidate-output", metavar="FILE", default=sup if is_subparser else None, help="Write non-destructive candidate fixes JSON to a separate file.")
    p.add_argument("--format", "-f", choices=["terminal", "json", "markdown", "html"], default=sup if is_subparser else "terminal", help="Output format (default: terminal).")
    p.add_argument("--verbose", "-v", action="store_true", default=sup if is_subparser else False, help="Show copy-editor notes and per-check details.")
    p.add_argument("--quiet", "-q", action="store_true", default=sup if is_subparser else False, help="Print compact one-line summary.")
    p.add_argument("--dry-run", action="store_true", default=sup if is_subparser else False, help="Preview outputs/installs without writing files.")


def _add_adjustment_flags(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--adjustment-method",
        choices=["bonferroni", "holm", "bh"],
        default=None,
        help="Procedure the reported adjusted p-values claim. Default: the rules file or a method column, "
        "otherwise the procedures that reproduce them are diagnosed.",
    )
    p.add_argument(
        "--adjust-tol",
        default=None,
        help=f"Absolute tolerance for adjusted p-values (default: rules adjustment.tol, else {DEFAULT_TOL}).",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=ALIAS,
        description=(
            f"{PROJECT_NAME} ({ALIAS}) v{VERSION} — Razor-sharp statistical copy-editor. "
            "Catches impossible percentages, inverted CIs, GRIM/GRIMMER violations, and decision-flipping p-values."
        ),
    )
    parser.add_argument("--version", action="version", version=f"{PROJECT_NAME} ({ALIAS}) {VERSION}")
    _add_common_flags(parser, is_subparser=False)

    sub_common = argparse.ArgumentParser(add_help=False)
    _add_common_flags(sub_common, is_subparser=True)

    sub = parser.add_subparsers(dest="command", required=True)

    p_aud = sub.add_parser("audit", parents=[sub_common], help="Audit a results table (CSV/TSV/JSON) or experiment directory.")
    p_aud.add_argument("target", help="Path to results CSV/TSV/JSON or experiment directory.")
    _add_adjustment_flags(p_aud)

    p_txt = sub.add_parser("check-text", parents=[sub_common], help="Check APA/manuscript test strings in a file or inline text.")
    p_txt.add_argument("source", nargs="?", default=None, help="Path to Markdown/text file or inline APA string.")
    p_txt.add_argument("--text", default=None, help="Inline statistical claim string to audit.")

    p_grim = sub.add_parser("grim", parents=[sub_common], help="Run GRIM (and optional GRIMMER SD) check on integer-scale means.")
    p_grim.add_argument("pos_mean", nargs="?", default=None, help="Reported mean string (e.g. 3.33).")
    p_grim.add_argument("pos_n", nargs="?", type=int, default=None, help="Sample size n.")
    p_grim.add_argument("--mean", dest="opt_mean", default=None, help="Reported mean string (preserves trailing zeros).")
    p_grim.add_argument("--n", dest="opt_n", type=int, default=None, help="Sample size n.")
    p_grim.add_argument("--sd", default=None, help="Optional reported sample SD string for GRIMMER.")
    p_grim.add_argument("--items", type=int, default=1, help="Number of integer items in the scale (default: 1).")

    p_adj = sub.add_parser(
        "adjust", parents=[sub_common], help="Check reported adjusted p-values (Bonferroni, Holm, Benjamini-Hochberg)."
    )
    p_adj.add_argument("--raw-p", nargs="+", required=True, metavar="P", help="Raw p-values of one family, in order.")
    p_adj.add_argument(
        "--reported-adj", nargs="+", required=True, metavar="P", help="Reported adjusted p-values, same order."
    )
    _add_adjustment_flags(p_adj)

    p_rec = sub.add_parser("recompute", parents=[sub_common], help="Recompute exact p-value for z, t, F, or chi2.")
    p_rec.add_argument("--test", required=True, choices=["z", "t", "F", "f", "chi2"], help="Test distribution.")
    p_rec.add_argument("--stat", type=float, required=True, help="Observed test statistic.")
    p_rec.add_argument("--df", "--df1", dest="df1", type=float, default=None, help="Degrees of freedom (or numerator df1).")
    p_rec.add_argument("--df2", type=float, default=None, help="Denominator degrees of freedom (F-test).")
    p_rec.add_argument("--n", type=int, default=None, help="Optional sample size N.")
    p_rec.add_argument("--reported-p", type=float, default=None, help="Reported p-value to compare against.")

    sub.add_parser("demo", parents=[sub_common], help="Run offline audit on the bundled submission-eve-results fixture.")

    p_inst = sub.add_parser("install-host", parents=[sub_common], help="Copy the portable /statsane skill into a host workspace.")
    p_inst.add_argument("host", choices=["claude", "antigravity", "codex", "cursor"], help="Target AI host.")
    p_inst.add_argument("--workspace", default=".", help="Target workspace directory (default: .).")

    sub.add_parser("doctor", parents=[sub_common], help="Inspect Python runtime, optional adapters, and demo fixture.")
    return parser


def _exit_code(report: AuditReport, *, fail_on_warn: bool) -> int:
    if report.summary_counts.get("fail", 0) > 0:
        return 1
    if fail_on_warn and report.summary_counts.get("warning", 0) > 0:
        return 1
    return 0


def _maybe_write_candidates(report: AuditReport, path: str | None, *, dry_run: bool) -> None:
    if not path:
        return
    payload = {
        "source_target": report.target,
        "note": "Non-destructive candidate fixes; original files were not altered.",
        "candidate_fixes": [c.to_dict() for c in report.candidate_fixes],
        "sample_recalculations": [s.to_dict() for s in report.sample_recalcs],
    }
    text = json.dumps(payload, indent=2) + "\n"
    if dry_run:
        sys.stderr.write(f"[dry-run] Would write candidate fixes to {path}\n")
        return
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    sys.stderr.write(f"Wrote non-destructive candidate fixes to {out}\n")


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        cfg = _load_config(args.config)
    except Exception as exc:
        sys.stderr.write(f"Error loading config: {exc}\n")
        return 2

    alpha = float(cfg.get("alpha", args.alpha))
    tol = float(cfg.get("tol", args.tol))
    rounding = str(cfg.get("rounding", args.rounding))
    tails = str(cfg.get("tails", args.tails))
    fmt = str(cfg.get("format", args.format))
    output = args.output or cfg.get("output")
    fail_on_warn = bool(args.fail_on_warn or cfg.get("fail_on_warn", False))
    verbose = bool(args.verbose or cfg.get("verbose", False))
    quiet = bool(args.quiet or cfg.get("quiet", False))
    dry_run = bool(args.dry_run)

    try:
        if args.command == "audit":
            report = audit_target(
                args.target,
                rules_path=args.rules or cfg.get("rules"),
                raw_samples_path=args.raw_samples or cfg.get("raw_samples"),
                alpha=alpha,
                tol=tol,
                rounding=rounding,
                tails=tails,
                adjustment_method=args.adjustment_method,
                adjustment_tol=args.adjust_tol,
            )
            _write_or_print(_format_report(report, fmt, verbose=verbose, quiet=quiet), output, dry_run=dry_run)
            _maybe_write_candidates(report, args.candidate_output, dry_run=dry_run)
            return _exit_code(report, fail_on_warn=fail_on_warn)

        if args.command == "adjust":
            report = audit_adjustment_values(
                args.raw_p,
                args.reported_adj,
                method=normalise_method(args.adjustment_method),
                alpha=alpha,
                tol=args.adjust_tol if args.adjust_tol is not None else DEFAULT_TOL,
            )
            _write_or_print(_format_report(report, fmt, verbose=verbose, quiet=quiet), output, dry_run=dry_run)
            return _exit_code(report, fail_on_warn=fail_on_warn)

        if args.command == "demo":
            demo_dir = _find_demo_dir()
            if not demo_dir:
                sys.stderr.write("Error: bundled examples/submission-eve-results fixture not found.\n")
                return 2
            report = audit_target(
                demo_dir,
                rules_path=args.rules,
                raw_samples_path=args.raw_samples,
                alpha=alpha,
                tol=tol,
                rounding=rounding,
                tails=tails,
            )
            _write_or_print(_format_report(report, fmt, verbose=verbose, quiet=quiet), output, dry_run=dry_run)
            _maybe_write_candidates(report, args.candidate_output, dry_run=dry_run)
            return _exit_code(report, fail_on_warn=fail_on_warn)

        if args.command == "check-text":
            if args.text is not None:
                src_label = "<inline>"
                txt = args.text
            elif args.source is not None:
                p = Path(args.source)
                if p.is_file():
                    src_label = str(p)
                    txt = p.read_text(encoding="utf-8")
                else:
                    src_label = "<inline>"
                    txt = args.source
            else:
                sys.stderr.write("Error: provide a file path or --text string to check-text.\n")
                return 2
            report = audit_text_claims(
                txt,
                source_label=src_label,
                alpha=alpha,
                tol=max(tol, 0.002),
                rounding=rounding,
                tails=tails,
            )
            _write_or_print(_format_report(report, fmt, verbose=verbose, quiet=quiet), output, dry_run=dry_run)
            return _exit_code(report, fail_on_warn=fail_on_warn)

        if args.command == "grim":
            mean_str = args.opt_mean if args.opt_mean is not None else args.pos_mean
            n_val = args.opt_n if args.opt_n is not None else args.pos_n
            if mean_str is None:
                sys.stderr.write("Error: provide --mean (or positional mean) for grim.\n")
                return 2
            gres = grim_check(
                label=f"mean={mean_str}, n={n_val}",
                mean_str=mean_str,
                n=n_val,
                items=args.items,
                rounding=rounding,
                sd_str=args.sd,
            )
            findings: list[AuditFinding] = []
            counts = {"pass": 0, "fail": 0, "warning": 0, "unknown": 0, "not_run": 0}
            counts[gres.grim_status.lower()] += 1
            if gres.grim_status != STATUS_PASS:
                findings.append(
                    AuditFinding(
                        rule_id="STAT-GRIM-001",
                        category="GRIM_GRANULARITY",
                        status=gres.grim_status,
                        severity="high" if gres.grim_status == STATUS_FAIL else "medium",
                        location=gres.label,
                        title=f"GRIM check for mean={mean_str} at n={n_val}",
                        message=gres.note,
                        reported=mean_str,
                        expected=gres.nearest_valid_mean,
                        fix=f"Nearest valid integer-scale mean: {gres.nearest_valid_mean}.",
                        quip="Whole numbers divided by n cannot conjure that decimal.",
                    )
                )
            if gres.grimmer_status != STATUS_NOT_RUN:
                counts[gres.grimmer_status.lower()] += 1
                if gres.grimmer_status != STATUS_PASS:
                    findings.append(
                        AuditFinding(
                            rule_id="STAT-GRIMMER-001",
                            category="GRIMMER_GRANULARITY",
                            status=gres.grimmer_status,
                            severity="high" if gres.grimmer_status == STATUS_FAIL else "medium",
                            location=gres.label,
                            title=f"GRIMMER check for SD={args.sd}",
                            message=gres.note,
                            reported=args.sd,
                            fix="Recompute sample SD from raw integer responses.",
                        )
                    )
            score, overall, verdict, quip = score_and_verdict(counts, findings)
            report = AuditReport(
                target=gres.label,
                alpha=alpha,
                tol=tol,
                rounding=rounding,
                tails=tails,
                status=overall,
                sanity_score=score,
                verdict=verdict,
                verdict_quip=quip,
                summary_counts=counts,
                findings=findings,
                grim_checks=[gres],
            )
            _write_or_print(_format_report(report, fmt, verbose=verbose, quiet=quiet), output, dry_run=dry_run)
            return _exit_code(report, fail_on_warn=fail_on_warn)

        if args.command == "recompute":
            pv = recompute_and_compare(
                label=f"{args.test}={args.stat}",
                test_type=args.test,
                statistic=args.stat,
                df1=args.df1,
                df2=args.df2,
                n=args.n,
                reported_p=args.reported_p,
                tails=tails,
                alpha=alpha,
                tol=max(tol, 0.002),
            )
            counts = {"pass": 0, "fail": 0, "warning": 0, "unknown": 0, "not_run": 0}
            counts[pv.status.lower()] += 1
            findings: list[AuditFinding] = []
            if pv.status != STATUS_PASS:
                findings.append(
                    AuditFinding(
                        rule_id="STAT-PVAL-002" if pv.decision_flip else "STAT-PVAL-001",
                        category="PVALUE_RECOMPUTATION",
                        status=pv.status,
                        severity="critical" if pv.decision_flip else "high",
                        location=pv.label,
                        title="P-value recomputation",
                        message=pv.note,
                        reported=pv.reported_p,
                        expected=f"{pv.recomputed_p:.6g}" if pv.recomputed_p is not None else None,
                        decision_flip=pv.decision_flip,
                    )
                )
            score, overall, verdict, quip = score_and_verdict(counts, findings)
            report = AuditReport(
                target=pv.label,
                alpha=alpha,
                tol=tol,
                rounding=rounding,
                tails=tails,
                status=overall,
                sanity_score=score,
                verdict=verdict,
                verdict_quip=quip,
                summary_counts=counts,
                findings=findings,
                pvalue_checks=[pv],
            )
            _write_or_print(_format_report(report, fmt, verbose=verbose, quiet=quiet), output, dry_run=dry_run)
            return _exit_code(report, fail_on_warn=fail_on_warn)

        if args.command == "install-host":
            src_skill = _find_skill_source_dir()
            if not src_skill:
                sys.stderr.write("Error: could not locate SKILL.md bundle to install.\n")
                return 2
            ws = Path(args.workspace).resolve()
            dest_map = {
                "claude": ws / ".claude" / "skills" / "statsane",
                "antigravity": ws / ".agent" / "skills" / "statsane",
                "codex": ws / ".codex" / "skills" / "statsane",
                "cursor": ws / ".cursor" / "skills" / "statsane",
            }
            dest = dest_map[args.host]
            if dry_run:
                print(f"[dry-run] Would install portable /statsane skill to {dest}")
                return 0
            if dest.exists():
                shutil.rmtree(dest)
            dest.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src_skill / "SKILL.md", dest / "SKILL.md")
            if (src_skill / "references").is_dir():
                shutil.copytree(src_skill / "references", dest / "references")
            if (src_skill / "assets").is_dir():
                shutil.copytree(src_skill / "assets", dest / "assets")
            scripts_src = src_skill / "scripts" if (src_skill / "scripts").is_dir() else SCRIPT_DIR
            shutil.copytree(
                scripts_src,
                dest / "scripts",
                ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
            )
            print(f"Installed /statsane skill for {args.host} at {dest}")
            return 0

        if args.command == "doctor":
            demo = _find_demo_dir()
            info = {
                "project": PROJECT_NAME,
                "alias": ALIAS,
                "version": VERSION,
                "python": platform.python_version(),
                "platform": platform.platform(),
                "pure_python_core": True,
                "optional_adapters": {
                    "scipy": scipy_available(),
                    "pydantic": pydantic_available(),
                    "pyyaml": yaml_available(),
                },
                "demo_fixture_found": bool(demo),
                "demo_fixture_path": str(demo) if demo else None,
            }
            if fmt == "json":
                print(json.dumps(info, indent=2))
            else:
                print(f"{PROJECT_NAME} ({ALIAS}) v{VERSION} — Doctor Check")
                print(f"Python:           {info['python']} ({info['platform']})")
                print(f"Pure-Python CDFs: OK (Decimal + math.lgamma/erf/erfc + Lentz CF)")
                print(
                    "Optional adapters: "
                    f"scipy={info['optional_adapters']['scipy']}, "
                    f"pydantic={info['optional_adapters']['pydantic']}, "
                    f"pyyaml={info['optional_adapters']['pyyaml']}"
                )
                print(f"Demo fixture:     {'OK' if demo else 'MISSING'} ({info['demo_fixture_path']})")
            return 0

    except Exception as exc:
        sys.stderr.write(f"Error: {exc}\n")
        return 2

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
