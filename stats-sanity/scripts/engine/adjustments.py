"""Audit of multiple-testing adjustments (Bonferroni, Holm, Benjamini-Hochberg) in a results table or from the CLI.

Recomputation lives in ``stat_recompute``; this module groups table rows into families, picks the procedure and turns
the row checks into audit findings. A table without a raw p-value column and an adjusted p-value column is untouched.
"""

from __future__ import annotations

from decimal import Decimal, InvalidOperation
from typing import Any

from engine.models import STATUS_FAIL, STATUS_PASS, STATUS_UNKNOWN, STATUS_WARNING, AuditFinding
from engine.stat_recompute import ADJUSTERS, adjustment_check, diagnose_adjustment

CATEGORY = "MULTIPLE_TESTING_ADJUSTMENT"
DEFAULT_TOL = "0.0005"

RAW_COLUMNS = ("raw_p", "p_raw", "unadjusted_p", "p_unadjusted")
ADJUSTED_COLUMNS = ("p_adj", "adj_p", "adjusted_p", "p_adjusted", "q_value", "q_val", "fdr")
FAMILY_COLUMNS = ("family", "family_id", "test_family")
# Names that only mean "raw p-value" once an adjusted column is present. They are used when exactly one of them is
# in the table; several at once (for example p_value and p) are ambiguous and need adjustment.raw in the rules.
RAW_ALIAS_COLUMNS = ("p_value", "reported_p", "p")
METHOD_COLUMNS = ("adjustment_method", "correction_method", "correction", "adjustment", "method")

METHOD_ALIASES = {
    "bonferroni": "bonferroni",
    "bonf": "bonferroni",
    "holm": "holm",
    "holm-bonferroni": "holm",
    "holm_bonferroni": "holm",
    "bh": "bh",
    "fdr": "bh",
    "fdr-bh": "bh",
    "benjamini-hochberg": "bh",
    "benjamini_hochberg": "bh",
    "benjamini–hochberg": "bh",
}
METHOD_LABELS = {"bonferroni": "Bonferroni", "holm": "Holm", "bh": "Benjamini-Hochberg"}


def normalise_method(value: str | None) -> str | None:
    """Map a user-supplied procedure name to ``bonferroni``, ``holm`` or ``bh``; ``None`` for blank."""
    if value is None or not str(value).strip():
        return None
    key = str(value).strip().lower()
    if key not in METHOD_ALIASES:
        raise ValueError(f"Unknown adjustment method {value!r}; use one of: bonferroni, holm, bh")
    return METHOD_ALIASES[key]


def _column(row_keys: Any, configured: str | None, candidates: tuple[str, ...]) -> str | None:
    if configured:
        return configured if configured in row_keys else None
    return next((c for c in candidates if c in row_keys), None)


def _resolve_raw_column(row_keys: Any, configured: str | None, adj_col: str) -> tuple[str | None, str]:
    """Return (column, problem). ``problem`` is empty when a column was found or none was looked for."""
    if configured:
        return (configured, "") if configured in row_keys else (None, f"raw column {configured!r} is not in the table")
    named = [c for c in RAW_COLUMNS if c in row_keys]
    if len(named) == 1:
        return named[0], ""
    if len(named) > 1:
        return None, f"several raw p-value columns ({', '.join(named)})"
    aliases = [c for c in RAW_ALIAS_COLUMNS if c in row_keys and c != adj_col]
    if len(aliases) == 1:
        return aliases[0], ""
    if len(aliases) > 1:
        return None, f"ambiguous raw p-value columns ({', '.join(aliases)}); name one in rules adjustment.raw"
    return None, "no raw p-value column (raw_p, p_value, reported_p or p)"


def _decimal(cell: str | None) -> Decimal | None:
    if cell is None or not cell.strip():
        return None
    try:
        value = Decimal(cell.strip())
    except InvalidOperation:
        return None
    return value if value.is_finite() and 0 <= value <= 1 else None


def _not_checked(location: str, reason: str, method: str | None) -> AuditFinding:
    label = METHOD_LABELS.get(method or "", "adjustment")
    return AuditFinding(
        rule_id="STAT-ADJ-007",
        category=CATEGORY,
        status=STATUS_FAIL,
        severity="high",
        location=location,
        title=f"Requested {label} check could not run",
        message=f"The {label} check was requested but not run: {reason}. This is not a pass.",
        fix="Add raw and adjusted p-value columns (raw_p and p_adj), or name them under adjustment in the rules file.",
    )


def _audit_conflicting_labels(
    labels: list[str],
    raw_cells: list[str],
    adjusted_cells: list[str],
    row_methods: list[str | None],
    declared: list[str],
    checks: list[list[dict[str, Any]]],
    findings: list[AuditFinding],
    summary: dict[str, Any],
    *,
    alpha: float,
    tol: str | float,
    family_name: str,
) -> tuple[list[list[dict[str, Any]]], list[AuditFinding], dict[str, Any]]:
    """A family whose rows declare different methods: check each row against its own label, then flag the conflict.

    An adjusted value depends on every row of the family, so each method is run over the whole family and only the
    rows that declare it are kept. Rows with a blank label are left to the conflict warning.
    """
    worst = STATUS_WARNING
    for name in declared:
        own = [i for i, m in enumerate(row_methods) if m == name]
        sub_checks, sub_findings, sub_summary = audit_family(
            labels, raw_cells, adjusted_cells, method=name, alpha=alpha, tol=tol, family_name=family_name, explicit=True
        )
        own_labels = {labels[i] for i in own}
        for i in own:
            checks[i].extend(sub_checks[i])
        findings.extend(f for f in sub_findings if f.location in own_labels)
        if STATUS_FAIL in {f.status for f in sub_findings if f.location in own_labels}:
            worst = STATUS_FAIL
    groups = "; ".join(
        f"{METHOD_LABELS[name]}: {', '.join(labels[i] for i, m in enumerate(row_methods) if m == name)}"
        for name in declared
    )
    title = "Conflicting adjustment methods in one family"
    message = (
        f"The rows of this family declare different methods ({groups}). One family is adjusted by one procedure, so "
        "at most one label can be right. Each row was checked against its own label, and this conflict is reported "
        "whatever those checks show."
    )
    for row_checks in checks:
        row_checks.append(
            {"rule_id": "STAT-ADJ-007", "category": CATEGORY, "status": STATUS_WARNING, "title": title, "message": message}
        )
    findings.append(
        AuditFinding(
            rule_id="STAT-ADJ-007",
            category=CATEGORY,
            status=STATUS_WARNING,
            severity="medium",
            location=family_name,
            title=title,
            message=message,
            fix="Use one adjustment method per family and label every row with it.",
        )
    )
    summary["status"] = worst
    summary["declared_methods"] = declared
    return checks, findings, summary


def audit_family(
    labels: list[str],
    raw_cells: list[str],
    adjusted_cells: list[str],
    *,
    method: str | None,
    alpha: float,
    tol: str | float = DEFAULT_TOL,
    family_name: str = "family",
    explicit: bool = False,
    row_methods: list[str | None] | None = None,
) -> tuple[list[list[dict[str, Any]]], list[AuditFinding], dict[str, Any]]:
    """Check one family. Returns per-row check lists (parallel to ``labels``), findings and a family summary.

    With a ``method`` every row is compared with that procedure: a value that differs by more than ``tol`` is a
    FAIL, a reported value on the other side of ``alpha`` from the recomputed one is a FAIL decision flip, and a
    correct value whose correction changes the raw decision is a WARNING that highlights it. Without one, :func:`diagnose_adjustment` says which procedures reproduce the reported
    values. If all matching methods contradict the reported decision, the row fails.
    Raw values reported as adjusted are a FAIL, and values that no standard procedure reproduces a WARNING.

    ``row_methods`` holds the method each row declares (``None`` for a blank cell). When a family with no stated
    ``method`` declares more than one, the labels conflict: each row is checked against its own label and the
    family gets a STAT-ADJ-007 warning, so a mixed-label family is never reported as a plain PASS.
    """
    checks: list[list[dict[str, Any]]] = [[] for _ in labels]
    findings: list[AuditFinding] = []
    summary: dict[str, Any] = {"family": family_name, "rows": len(labels), "method": method, "status": STATUS_PASS}
    if not labels:
        if explicit:
            summary["status"] = STATUS_FAIL
            findings.append(_not_checked(family_name, "the family has no rows", method))
        return checks, findings, summary
    raw = [_decimal(c) for c in raw_cells]
    adj = [_decimal(c) for c in adjusted_cells]
    if any(v is None for v in raw) or any(v is None for v in adj):
        bad = [lab for lab, r, a in zip(labels, raw, adj) if r is None or a is None]
        incomplete = STATUS_FAIL if explicit else STATUS_UNKNOWN
        summary["status"] = incomplete
        findings.append(
            AuditFinding(
                rule_id="STAT-ADJ-005",
                category=CATEGORY,
                status=incomplete,
                severity="high" if explicit else "low",
                location=family_name,
                title="Incomplete adjustment family",
                message=f"Rows without a plain raw and adjusted p-value in [0, 1] were found: {', '.join(bad)}. "
                "The family was not checked, because dropping rows changes every adjusted value."
                + (" A method was requested, so this counts as a failed check." if explicit else ""),
            )
        )
        for row_checks in checks:
            row_checks.append(
                {
                    "rule_id": "STAT-ADJ-005",
                    "category": CATEGORY,
                    "status": incomplete,
                    "title": "Adjustment family incomplete",
                    "message": "A row of this family has no usable raw or adjusted p-value.",
                }
            )
        return checks, findings, summary

    raw_text = [str(v) for v in raw]
    adj_text = [str(v) for v in adj]
    declared = sorted({m for m in (row_methods or []) if m})
    if method is None and len(declared) > 1:
        return _audit_conflicting_labels(
            labels, raw_cells, adjusted_cells, row_methods or [], declared, checks, findings, summary,
            alpha=alpha, tol=tol, family_name=family_name,
        )
    if method is None:
        if len(raw_text) < 2:
            summary["status"] = "NOT_RUN"
            return checks, findings, summary
        flags = diagnose_adjustment(raw_text, adj_text, tol)
        matching = [name for name, hit in flags.items() if hit and name != "unadjusted"]
        summary["diagnosis"] = flags
        if flags["unadjusted"] and not matching:
            status, rule, sev = STATUS_FAIL, "STAT-ADJ-003", "high"
            title = "Raw p-values reported as adjusted"
            message = "Every reported adjusted value equals its raw p-value, so no correction was applied."
        elif matching:
            status, rule, sev = STATUS_PASS, "STAT-ADJ-000", "info"
            title = "Adjusted values reproduced"
            message = "Reproduced by: " + ", ".join(METHOD_LABELS[m] for m in matching) + "."
        else:
            status, rule, sev = STATUS_WARNING, "STAT-ADJ-004", "medium"
            title = "No standard adjustment reproduces the values"
            message = "Neither Bonferroni, Holm nor Benjamini-Hochberg reproduces the reported adjusted values."
        summary["status"] = status
        flipped: dict[int, tuple[list[str], Any, Any]] = {}
        if status == STATUS_PASS:
            # Tolerance can match several methods. Fail only if every matching
            # method disagrees with the reported decision on this row.
            cutoff = Decimal(str(alpha))
            conflicts: dict[int, list[Decimal]] = {}
            for name in matching:
                for i, row in enumerate(adjustment_check(raw_text, adj_text, name, alpha=str(alpha), tol=tol)):
                    if (row["reported_adj"] < cutoff) != (row["recomputed_adj"] < cutoff):
                        conflicts.setdefault(i, []).append(row["recomputed_adj"])
                    if row["decision_flip"]:
                        names, _, _ = flipped.setdefault(i, ([], row["raw_p"], row["recomputed_adj"]))
                        names.append(METHOD_LABELS[name])
            for i, values in conflicts.items():
                if len(values) != len(matching):
                    continue
                flipped.pop(i, None)
                title_error = "Reported adjusted p-value gives the wrong decision"
                expected = ", ".join(f"{METHOD_LABELS[m]}: {v}" for m, v in zip(matching, values))
                detail = (
                    f"Reported adjusted p {adj_text[i]} crosses alpha={alpha} compared with "
                    f"every method matching within tolerance ({expected})."
                )
                checks[i].append({
                    "rule_id": "STAT-ADJ-002", "category": CATEGORY, "status": STATUS_FAIL,
                    "title": title_error, "message": detail,
                })
                findings.append(AuditFinding(
                    rule_id="STAT-ADJ-002", category=CATEGORY, status=STATUS_FAIL, severity="critical",
                    location=labels[i], title=title_error, message=detail, reported=adj_text[i],
                    expected=expected, fix="Confirm the method and report the unrounded adjusted value.",
                    decision_flip=True,
                ))
                summary["status"] = STATUS_FAIL
        for i, row_checks in enumerate(checks):
            if i in flipped or row_checks:
                continue
            row_checks.append(
                {"rule_id": rule, "category": CATEGORY, "status": status, "title": title, "message": message}
            )
        for i, (names, raw_p, adj_p) in flipped.items():
            flip_title = f"Decision at alpha changes after {' / '.join(names)} adjustment (method inferred)"
            flip_message = (
                f"Raw p {raw_p} and adjusted p {adj_p:.6g} fall on different sides of alpha={alpha}. The values were "
                f"reproduced by {', '.join(names)} (the method was inferred, not stated). The reported value is "
                "correct; check that the text states the adjusted decision."
            )
            flip_fix = "State the adjusted decision explicitly."
            if len(names) < len(matching):
                others = [METHOD_LABELS[m] for m in matching if METHOD_LABELS[m] not in names]
                flip_title = "Possible decision change at alpha (method ambiguous)"
                flip_message = (
                    f"Several methods match within tolerance. At alpha={alpha}, "
                    f"{', '.join(names)} changes the decision for raw p {raw_p}. "
                    f"The decision stays the same under {', '.join(others)}."
                )
                flip_fix = "Confirm the adjustment method and report the unrounded adjusted value."
            checks[i].append(
                {
                    "rule_id": "STAT-ADJ-006",
                    "category": CATEGORY,
                    "status": STATUS_WARNING,
                    "title": flip_title,
                    "message": flip_message,
                }
            )
            findings.append(
                AuditFinding(
                    rule_id="STAT-ADJ-006",
                    category=CATEGORY,
                    status=STATUS_WARNING,
                    severity="medium",
                    location=labels[i],
                    title=flip_title,
                    message=flip_message,
                    reported=adj_text[i],
                    expected=f"{adj_p:.6g}",
                    difference=f"{abs(Decimal(adj_text[i]) - adj_p):.6g}",
                    fix=flip_fix,
                    decision_flip=False,
                )
            )
        if flipped and summary["status"] != STATUS_FAIL:
            summary["status"] = STATUS_WARNING
        if status != STATUS_PASS:
            findings.append(
                AuditFinding(
                    rule_id=rule,
                    category=CATEGORY,
                    status=status,
                    severity=sev,
                    location=family_name,
                    title=title,
                    message=message,
                    fix="State the correction procedure and report values it reproduces.",
                )
            )
        return checks, findings, summary

    rows = adjustment_check(raw_text, adj_text, method, alpha=str(alpha), tol=tol)
    other = diagnose_adjustment(raw_text, adj_text, tol)
    matching_other = [m for m in ADJUSTERS if m != method and other[m]]
    worst = STATUS_PASS
    alpha_d = Decimal(str(alpha))
    for label, row_checks, row in zip(labels, checks, rows):
        flip, mismatch = row["decision_flip"], row["value_mismatch"]
        hint = (
            f" The values match {', '.join(METHOD_LABELS[m] for m in matching_other)} instead." if matching_other else ""
        )
        status, decision_flip = STATUS_FAIL, False
        if (row["reported_adj"] < alpha_d) != (row["recomputed_adj"] < alpha_d):
            title = f"Reported {METHOD_LABELS[method]} adjusted p-value gives the wrong decision"
            message = (
                f"Reported adjusted p {row['reported_adj']} and recomputed {row['recomputed_adj']:.6g} fall on "
                f"different sides of alpha={alpha}.{hint}"
            )
            rule, sev, decision_flip = "STAT-ADJ-002", "critical", True
        elif mismatch:
            title = f"{METHOD_LABELS[method]} adjusted p-value mismatch"
            message = (
                f"Reported adjusted p {row['reported_adj']} differs from the recomputed {row['recomputed_adj']:.6g} "
                f"by more than {tol}.{hint}"
            )
            rule, sev = "STAT-ADJ-001", "high"
        elif flip:
            # The report is right; the correction itself changes the decision. Highlighted, not a defect.
            status = STATUS_WARNING
            title = f"Decision at alpha changes after {METHOD_LABELS[method]} adjustment"
            message = (
                f"Raw p {row['raw_p']} and adjusted p {row['recomputed_adj']:.6g} fall on different sides of "
                f"alpha={alpha}. The reported value is correct; check that the text states the adjusted decision."
            )
            rule, sev = "STAT-ADJ-006", "medium"
        else:
            row_checks.append(
                {
                    "rule_id": "STAT-ADJ-000",
                    "category": CATEGORY,
                    "status": STATUS_PASS,
                    "title": f"{METHOD_LABELS[method]} adjusted p-value",
                    "message": "Reported adjusted value matches the recomputation.",
                }
            )
            continue
        if status == STATUS_FAIL or worst == STATUS_PASS:
            worst = status
        row_checks.append(
            {"rule_id": rule, "category": CATEGORY, "status": status, "title": title, "message": message}
        )
        findings.append(
            AuditFinding(
                rule_id=rule,
                category=CATEGORY,
                status=status,
                severity=sev,
                location=label,
                title=title,
                message=message,
                reported=str(row["reported_adj"]),
                expected=f"{row['recomputed_adj']:.6g}",
                difference=f"{abs(row['reported_adj'] - row['recomputed_adj']):.6g}",
                fix=(
                    f"Report the {METHOD_LABELS[method]} adjusted p-value {row['recomputed_adj']:.6g}."
                    if mismatch or decision_flip
                    else "State the adjusted decision explicitly."
                ),
                decision_flip=decision_flip,
            )
        )
    summary["status"] = worst
    return checks, findings, summary


def audit_table_adjustments(
    rows: list[dict[str, str]],
    labels: list[str],
    rules: dict[str, Any],
    *,
    alpha: float,
    method: str | None = None,
    tol: str | float | None = None,
) -> tuple[dict[int, list[dict[str, Any]]], list[AuditFinding], list[dict[str, Any]]]:
    """Audit every family of a table. Returns ``({row index: checks}, findings, family summaries)``.

    Active only when the table has a raw and an adjusted p-value column (``raw_p`` / ``p_adj`` and the other names
    above, or ``adjustment.raw`` / ``adjustment.adjusted`` in the rules). Rows are grouped by a ``family`` column,
    or form one family. The procedure comes from ``method``, then ``adjustment.method`` in the rules, then a
    consistent method column, and otherwise the family is diagnosed.
    """
    cfg = rules.get("adjustment", {}) if isinstance(rules.get("adjustment"), dict) else {}
    configured = normalise_method(method) or normalise_method(cfg.get("method"))
    explicit = configured is not None

    def not_run(reason: str):
        if not explicit:
            return {}, [], []
        finding = _not_checked("table", reason, configured)
        check = {
            "rule_id": finding.rule_id,
            "category": CATEGORY,
            "status": STATUS_FAIL,
            "title": finding.title,
            "message": finding.message,
        }
        return {0: [check]}, [finding], [{"family": "table", "rows": len(rows), "method": configured, "status": STATUS_FAIL}]

    if not rows:
        return not_run("the table has no rows")
    keys = rows[0].keys()
    adj_col = _column(keys, cfg.get("adjusted"), ADJUSTED_COLUMNS)
    if adj_col is None:
        return not_run("no adjusted p-value column (p_adj, adj_p, adjusted_p or q_value)")
    raw_col, problem = _resolve_raw_column(keys, cfg.get("raw"), adj_col)
    if raw_col is None:
        if not explicit and problem.startswith("no raw"):
            return {}, [], []
        return not_run(problem) if explicit else ({}, [], [])
    family_col = _column(keys, cfg.get("family"), FAMILY_COLUMNS)
    method_col = _column(keys, cfg.get("method_column"), METHOD_COLUMNS)
    eff_tol = str(tol if tol is not None else cfg.get("tol", DEFAULT_TOL))
    groups: dict[str, list[int]] = {}
    for idx, row in enumerate(rows):
        name = (row.get(family_col) or "").strip() if family_col else ""
        groups.setdefault(name or "all rows", []).append(idx)

    by_row: dict[int, list[dict[str, Any]]] = {}
    findings: list[AuditFinding] = []
    summaries: list[dict[str, Any]] = []
    for name, members in groups.items():
        family_method = configured
        row_methods: list[str | None] | None = None
        if family_method is None and method_col:
            row_methods = [normalise_method(rows[i].get(method_col)) for i in members]
            declared = set(row_methods) - {None}
            if len(declared) == 1:
                family_method = declared.pop()
        checks, fam_findings, summary = audit_family(
            [labels[i] for i in members],
            [rows[i].get(raw_col, "") for i in members],
            [rows[i].get(adj_col, "") for i in members],
            method=family_method,
            alpha=alpha,
            tol=eff_tol,
            family_name=name,
            explicit=explicit,
            row_methods=row_methods,
        )
        for i, row_checks in zip(members, checks):
            by_row[i] = row_checks
        findings.extend(fam_findings)
        summaries.append(summary)
    return by_row, findings, summaries
