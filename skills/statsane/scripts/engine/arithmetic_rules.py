"""Exact Decimal arithmetic rules, CI/summary ordering, and GRIM/GRIMMER verification."""

from __future__ import annotations

import math
from decimal import Decimal, InvalidOperation, ROUND_HALF_EVEN, ROUND_HALF_UP, localcontext
from typing import Any

from .models import (
    STATUS_FAIL,
    STATUS_NOT_RUN,
    STATUS_PASS,
    STATUS_UNKNOWN,
    STATUS_WARNING,
    AuditFinding,
    CandidateFix,
    GrimResult,
)
from .stat_recompute import t_critical

_ROUNDING_MAP = {
    "half-even": ROUND_HALF_EVEN,
    "half-up": ROUND_HALF_UP,
}


def get_rounding_mode(rounding: str) -> str:
    if rounding not in _ROUNDING_MAP:
        raise ValueError(f"Unsupported rounding mode '{rounding}'. Expected 'half-even' or 'half-up'.")
    return _ROUNDING_MAP[rounding]


def parse_decimal(raw: Any) -> tuple[Decimal | None, int]:
    """Parse raw string/number into (Decimal, decimal_places) without binary float drift."""
    if raw is None:
        return None, 0
    s = str(raw).strip()
    if not s or s.upper() in ("NA", "N/A", "NAN", "NULL", "NONE", "?"):
        return None, 0
    if s.endswith("%"):
        s = s[:-1].strip()
    try:
        d = Decimal(s)
    except InvalidOperation:
        return None, 0
    if not d.is_finite():
        return None, 0
    if "." in s and "e" not in s.lower():
        frac = s.split(".", 1)[1]
        return d, len(frac)
    exp = d.as_tuple().exponent
    places = max(0, -exp) if isinstance(exp, int) else 0
    return d, places


def quantize_decimal(val: Decimal, places: int, rounding: str = "half-even") -> Decimal:
    """Quantize a Decimal to `places` decimal places with explicit rounding mode."""
    mode = get_rounding_mode(rounding)
    q = Decimal("1") if places <= 0 else Decimal("1." + "0" * places)
    return val.quantize(q, rounding=mode)


def _compare_decimal_with_rounding(
    reported: Decimal,
    expected: Decimal,
    places: int,
    tol: Decimal,
    rounding: str,
) -> tuple[str, str]:
    """Compare reported vs expected Decimal, distinguishing PASS, WARNING (rounding edge), and FAIL."""
    diff = abs(reported - expected)
    if diff <= tol:
        return STATUS_PASS, f"Exact within tol={tol}."

    # Check exact quantized match under requested rounding mode
    if quantize_decimal(expected, places, rounding) == reported:
        return STATUS_PASS, f"Matches expected value quantized to {places} decimal(s) ({rounding})."

    # Check if alternate rounding mode explains the difference (rounding-edge WARNING)
    other = "half-up" if rounding == "half-even" else "half-even"
    if quantize_decimal(expected, places, other) == reported:
        return (
            STATUS_WARNING,
            f"Rounding-edge mismatch: matches under '{other}' rounding, differs under '{rounding}'.",
        )

    # Check if within half-ULP at reported decimal places + small tol
    unit = Decimal("1") if places <= 0 else Decimal("1e-" + str(places))
    if diff <= max(tol * Decimal("2"), unit * Decimal("0.51")):
        return (
            STATUS_WARNING,
            f"Borderline rounding edge: reported {reported} vs expected {expected:.6f} (diff={diff:.6f}).",
        )

    return (
        STATUS_FAIL,
        f"Arithmetic mismatch: reported {reported} vs expected {expected:.6f} (diff={diff:.6f}).",
    )


def grim_check(
    *,
    label: str,
    mean_str: str,
    n: int | None,
    items: int = 1,
    rounding: str = "half-even",
    sd_str: str | None = None,
) -> GrimResult:
    """Run GRIM (and optional GRIMMER) granularity check for integer-item means/SDs."""
    mean_dec, decimals = parse_decimal(mean_str)
    if mean_dec is None:
        return GrimResult(
            label=label,
            mean_str=str(mean_str),
            n=n,
            items=items,
            decimals=0,
            rounding=rounding,
            grim_status=STATUS_UNKNOWN,
            grim_valid=None,
            sd_str=sd_str,
            grimmer_status=STATUS_NOT_RUN,
            note="Missing or non-numeric mean; GRIM cannot run.",
        )

    if n is None or n <= 0 or items <= 0:
        return GrimResult(
            label=label,
            mean_str=str(mean_str),
            n=n,
            items=items,
            decimals=decimals,
            rounding=rounding,
            grim_status=STATUS_UNKNOWN,
            grim_valid=None,
            sd_str=sd_str,
            grimmer_status=STATUS_NOT_RUN,
            note="Missing or non-positive sample size n; GRIM cannot run.",
        )

    denom = n * items
    granularity_limit = 10 ** decimals
    other_rounding = "half-up" if rounding == "half-even" else "half-even"

    # Find candidate integer sums S near mean * denom
    approx_s = int((mean_dec * Decimal(denom)).to_integral_value(rounding=ROUND_HALF_EVEN))
    valid_sums_primary: list[int] = []
    valid_sums_other: list[int] = []

    search_radius = max(3, int(denom // granularity_limit) + 3)
    for cand_s in range(approx_s - search_radius, approx_s + search_radius + 1):
        exact_mean = Decimal(cand_s) / Decimal(denom)
        if quantize_decimal(exact_mean, decimals, rounding) == mean_dec:
            valid_sums_primary.append(cand_s)
        if quantize_decimal(exact_mean, decimals, other_rounding) == mean_dec:
            valid_sums_other.append(cand_s)

    # Nearest valid mean under primary rounding
    best_s = approx_s
    best_mean = quantize_decimal(Decimal(best_s) / Decimal(denom), decimals, rounding)
    best_dist = abs(best_mean - mean_dec)
    for cand_s in range(approx_s - 3, approx_s + 4):
        m_q = quantize_decimal(Decimal(cand_s) / Decimal(denom), decimals, rounding)
        dist = abs(m_q - mean_dec)
        if dist < best_dist:
            best_dist = dist
            best_s = cand_s
            best_mean = m_q

    if valid_sums_primary:
        grim_status = STATUS_PASS
        grim_valid = True
        nearest_str = str(mean_dec)
        if denom >= granularity_limit:
            grim_note = f"n*items={denom} >= 10^{decimals}; all {decimals}-decimal means are granularly attainable."
        else:
            grim_note = f"GRIM passed: sum S={valid_sums_primary[0]} yields {mean_dec} at n={n}, items={items}."
    elif valid_sums_other:
        grim_status = STATUS_WARNING
        grim_valid = False
        nearest_str = str(best_mean)
        grim_note = (
            f"GRIM rounding edge: {mean_str} is invalid under '{rounding}' at n={n}, items={items}, "
            f"but valid under '{other_rounding}' (nearest under '{rounding}': {nearest_str})."
        )
    else:
        grim_status = STATUS_FAIL
        grim_valid = False
        nearest_str = str(best_mean)
        grim_note = (
            f"GRIM violation: mean {mean_str} is mathematically impossible for integer sum at n={n}, "
            f"items={items} (nearest valid mean: {nearest_str})."
        )

    # Optional GRIMMER check on SD
    grimmer_status = STATUS_NOT_RUN
    grimmer_valid: bool | None = None
    grimmer_note = ""
    if sd_str is not None and str(sd_str).strip() != "":
        sd_dec, sd_decimals = parse_decimal(sd_str)
        if sd_dec is None:
            grimmer_status = STATUS_UNKNOWN
            grimmer_note = "Non-numeric SD; GRIMMER skipped."
        elif sd_dec < 0:
            grimmer_status = STATUS_FAIL
            grimmer_valid = False
            grimmer_note = f"GRIMMER impossible: negative SD {sd_str}."
        elif n < 2:
            grimmer_status = STATUS_UNKNOWN
            grimmer_note = "GRIMMER requires n >= 2."
        elif not valid_sums_primary and not valid_sums_other:
            grimmer_status = STATUS_FAIL
            grimmer_valid = False
            grimmer_note = "GRIMMER failed because mean already violates GRIM."
        elif n > 250:
            grimmer_status = STATUS_PASS
            grimmer_valid = True
            grimmer_note = f"n={n} > 250; SD granularity is finer than reporting precision."
        else:
            candidate_sums = valid_sums_primary or valid_sums_other
            matched_primary = False
            matched_other = False
            unit_sd = Decimal("1") if sd_decimals <= 0 else Decimal("1e-" + str(sd_decimals))
            sd_lo = max(Decimal("0"), sd_dec - unit_sd * Decimal("0.6"))
            sd_hi = sd_dec + unit_sd * Decimal("0.6")

            with localcontext() as ctx:
                ctx.prec = 36
                for s_sum in candidate_sums:
                    # ss_scaled = sum((y_i * items)^2), and y_i*items is integer so ss_scaled === s_sum (mod 2)
                    # s^2 = (ss_scaled / items^2 - (s_sum^2) / (n * items^2)) / (n - 1)
                    # => ss_scaled = (n - 1) * items^2 * s^2 + s_sum^2 / n
                    base_term = Decimal(s_sum * s_sum) / Decimal(n)
                    ss_min_f = (Decimal(n - 1) * Decimal(items * items) * (sd_lo * sd_lo)) + base_term
                    ss_max_f = (Decimal(n - 1) * Decimal(items * items) * (sd_hi * sd_hi)) + base_term
                    lo_int = max(int(math.ceil(float(base_term))), int(math.floor(float(ss_min_f))) - 2)
                    hi_int = int(math.ceil(float(ss_max_f))) + 2
                    for ss_cand in range(lo_int, hi_int + 1):
                        if (ss_cand & 1) != (s_sum & 1):
                            continue
                        var_num = Decimal(ss_cand) - base_term
                        if var_num < 0:
                            continue
                        var_dec = var_num / Decimal((n - 1) * items * items)
                        sd_exact = var_dec.sqrt()
                        if quantize_decimal(sd_exact, sd_decimals, rounding) == sd_dec:
                            matched_primary = True
                            break
                        if quantize_decimal(sd_exact, sd_decimals, other_rounding) == sd_dec:
                            matched_other = True
                    if matched_primary:
                        break

            if matched_primary:
                grimmer_status = STATUS_PASS
                grimmer_valid = True
                grimmer_note = f"GRIMMER passed for SD={sd_str}."
            elif matched_other:
                grimmer_status = STATUS_WARNING
                grimmer_valid = False
                grimmer_note = f"GRIMMER rounding edge: SD={sd_str} matches under '{other_rounding}' rounding only."
            else:
                grimmer_status = STATUS_FAIL
                grimmer_valid = False
                grimmer_note = f"GRIMMER violation: SD={sd_str} is incompatible with integer scores at n={n}, mean={mean_str}."

    full_note = grim_note if not grimmer_note else f"{grim_note} {grimmer_note}"
    return GrimResult(
        label=label,
        mean_str=str(mean_str),
        n=n,
        items=items,
        decimals=decimals,
        rounding=rounding,
        grim_status=grim_status,
        grim_valid=grim_valid,
        nearest_valid_mean=nearest_str,
        sd_str=sd_str,
        grimmer_status=grimmer_status,
        grimmer_valid=grimmer_valid,
        note=full_note,
    )


def _first_present(row: dict[str, str], candidates: list[str]) -> str | None:
    for col in candidates:
        if col in row and row[col].strip() != "":
            return col
    return None


def _is_truthy(val: str | None) -> bool:
    if val is None:
        return False
    return val.strip().lower() in ("1", "true", "yes", "y", "likert", "integer", "ordinal")


def audit_row_arithmetic(
    row: dict[str, str],
    row_index: int,
    row_label: str,
    rules: dict[str, Any],
    *,
    tol: float,
    rounding: str,
) -> tuple[list[AuditFinding], list[GrimResult], list[CandidateFix], list[dict[str, Any]]]:
    """Run all deterministic Decimal arithmetic, range, CI, summary, and GRIM checks on a row."""
    findings: list[AuditFinding] = []
    grims: list[GrimResult] = []
    candidates: list[CandidateFix] = []
    checks_log: list[dict[str, Any]] = []
    tol_dec = Decimal(str(tol))

    def record(
        rule_id: str,
        category: str,
        status: str,
        severity: str,
        title: str,
        message: str,
        reported: Any = None,
        expected: Any = None,
        diff: Any = None,
        fix: str = "",
        quip: str = "",
        field_name: str | None = None,
    ) -> None:
        checks_log.append(
            {
                "rule_id": rule_id,
                "category": category,
                "status": status,
                "title": title,
                "message": message,
            }
        )
        if status != STATUS_PASS:
            findings.append(
                AuditFinding(
                    rule_id=rule_id,
                    category=category,
                    status=status,
                    severity=severity,
                    location=row_label,
                    title=title,
                    message=message,
                    reported=reported,
                    expected=expected,
                    difference=diff,
                    fix=fix,
                    quip=quip,
                )
            )
            if status == STATUS_FAIL and field_name and expected is not None:
                candidates.append(
                    CandidateFix(
                        location=row_label,
                        field=field_name,
                        reported=reported,
                        candidate_value=expected,
                        reason=title,
                        source=rule_id,
                    )
                )

    # 1. Percentage / proportion checks
    pct_specs = list(rules.get("percentage_checks", []))
    if not pct_specs:
        k_col = _first_present(row, ["k", "events", "successes", "numerator", "count", "hits"])
        n_col = _first_present(row, ["n", "total", "total_n", "denominator", "sample_size"])
        p_col = _first_present(row, ["pct", "percent", "percentage", "rate_pct", "rate"])
        if k_col and n_col and p_col:
            scale = 100
            p_dec, _ = parse_decimal(row[p_col])
            if p_col == "rate" and p_dec is not None and p_dec <= Decimal("1") and not row[p_col].endswith("%"):
                scale = 1
            pct_specs.append({"k": k_col, "n": n_col, "pct": p_col, "scale": scale})

    for spec in pct_specs:
        k_col, n_col, p_col = spec.get("k"), spec.get("n"), spec.get("pct")
        scale = int(spec.get("scale", 100))
        if not (k_col in row and n_col in row and p_col in row):
            continue
        k_dec, _ = parse_decimal(row[k_col])
        n_dec, _ = parse_decimal(row[n_col])
        rep_dec, rep_places = parse_decimal(row[p_col])
        if k_dec is None or n_dec is None or rep_dec is None:
            record(
                "STAT-PCT-001",
                "PERCENTAGE_CONSISTENCY",
                STATUS_UNKNOWN,
                "low",
                f"Incomplete percentage inputs ({k_col}/{n_col} -> {p_col})",
                "Missing numerator, denominator, or percentage value.",
            )
            continue
        if n_dec <= 0 or k_dec < 0 or k_dec > n_dec:
            record(
                "STAT-PCT-002",
                "PERCENTAGE_CONSISTENCY",
                STATUS_FAIL,
                "critical",
                f"Impossible count ratio {k_col}={k_dec} / {n_col}={n_dec}",
                f"Numerator {k_dec} cannot exceed denominator {n_dec} or be non-positive.",
                reported=str(k_dec),
                expected=f"0 <= {k_col} <= {n_dec}",
                fix=f"Verify {k_col} and {n_col} counts in {row_label}.",
                quip="More events than observations is a bold statistical flex.",
            )
            continue
        spec_tol = Decimal(str(spec.get("tol", tol)))
        expected = (k_dec / n_dec) * Decimal(scale)
        status, msg = _compare_decimal_with_rounding(rep_dec, expected, rep_places, spec_tol, rounding)
        exp_q = quantize_decimal(expected, rep_places, rounding)
        record(
            "STAT-PCT-001",
            "PERCENTAGE_CONSISTENCY",
            status,
            "high" if status == STATUS_FAIL else "medium",
            f"Percentage check {k_col}/{n_col}*{scale} vs {p_col}",
            msg,
            reported=str(rep_dec),
            expected=str(exp_q),
            diff=str(abs(rep_dec - expected)),
            fix=f"Replace {p_col}={rep_dec} with {exp_q} (exact {expected:.6f}).",
            quip="Pocket calculator check failed: k/n does not equal the reported percentage.",
            field_name=p_col,
        )

    # 2. Row / subgroup total sum checks
    sum_specs = list(rules.get("sum_checks", []))
    if not sum_specs:
        if "total_n" in row and "n_pos" in row and "n_neg" in row:
            sum_specs.append({"parts": ["n_pos", "n_neg"], "total": "total_n"})
        elif "total_n" in row and "n_treat" in row and "n_control" in row:
            sum_specs.append({"parts": ["n_treat", "n_control"], "total": "total_n"})

    for spec in sum_specs:
        parts = spec.get("parts", [])
        tot_col = spec.get("total")
        if not tot_col or tot_col not in row or not all(p in row for p in parts):
            continue
        part_vals = [parse_decimal(row[p])[0] for p in parts]
        tot_val, tot_places = parse_decimal(row[tot_col])
        if tot_val is None or any(v is None for v in part_vals):
            record(
                "STAT-SUM-001",
                "SUBGROUP_SUM",
                STATUS_UNKNOWN,
                "low",
                f"Incomplete subgroup sum ({'+'.join(parts)} vs {tot_col})",
                "Missing subgroup or total value.",
            )
            continue
        expected_sum = sum(v for v in part_vals if v is not None)
        spec_tol = Decimal(str(spec.get("tol", tol)))
        status, msg = _compare_decimal_with_rounding(tot_val, expected_sum, tot_places, spec_tol, rounding)
        record(
            "STAT-SUM-001",
            "SUBGROUP_SUM",
            status,
            "high" if status == STATUS_FAIL else "medium",
            f"Subgroup sum {' + '.join(parts)} == {tot_col}",
            msg,
            reported=str(tot_val),
            expected=str(expected_sum),
            diff=str(abs(tot_val - expected_sum)),
            fix=f"Reconcile subgroup counts ({[str(v) for v in part_vals]}) with {tot_col}={tot_val}.",
            quip="The parts refuse to add up to the whole.",
            field_name=tot_col,
        )

    # 3. Bounded metric ranges
    unit_bounds = rules.get(
        "bounded_metrics",
        {
            "accuracy": [0, 1],
            "precision": [0, 1],
            "recall": [0, 1],
            "f1": [0, 1],
            "auroc": [0, 1],
            "auc": [0, 1],
            "specificity": [0, 1],
            "sensitivity": [0, 1],
            "p_value": [0, 1],
            "reported_p": [0, 1],
        },
    )
    nonneg_cols = set(rules.get("non_negative_metrics", ["sd", "se", "rmse", "mae", "iqr", "n", "total_n", "df", "df1", "df2"]))

    for col, raw_val in row.items():
        low_col = col.lower()
        val_dec, _ = parse_decimal(raw_val)
        if val_dec is None:
            continue
        if low_col in unit_bounds:
            lo_b, hi_b = unit_bounds[low_col]
            # Auto-adapt [0, 100] if raw value uses % sign or rule specifies scale 100
            if raw_val.strip().endswith("%") and hi_b == 1:
                hi_b = 100
            if val_dec < Decimal(str(lo_b)) or val_dec > Decimal(str(hi_b)):
                record(
                    "STAT-BND-001",
                    "BOUNDED_RANGE",
                    STATUS_FAIL,
                    "critical",
                    f"Out-of-bounds metric {col}={raw_val}",
                    f"{col} must lie in [{lo_b}, {hi_b}], got {val_dec}.",
                    reported=raw_val,
                    expected=f"[{lo_b}, {hi_b}]",
                    fix=f"Correct {col} or verify whether unit scaling (% vs proportion) was mixed.",
                    quip=f"{col}={raw_val} broke mathematics itself.",
                )
            else:
                record(
                    "STAT-BND-001",
                    "BOUNDED_RANGE",
                    STATUS_PASS,
                    "info",
                    f"Bounds check for {col}",
                    f"{col}={val_dec} within [{lo_b}, {hi_b}].",
                )
        elif low_col in nonneg_cols:
            if val_dec < 0:
                record(
                    "STAT-BND-002",
                    "BOUNDED_RANGE",
                    STATUS_FAIL,
                    "critical",
                    f"Negative dispersion/count {col}={raw_val}",
                    f"{col} cannot be negative (got {val_dec}).",
                    reported=raw_val,
                    expected=">= 0",
                    fix=f"Fix sign or column mapping on {col}.",
                    quip=f"A negative {col} is either a typo or a portal to imaginary variance.",
                )
            else:
                record(
                    "STAT-BND-002",
                    "BOUNDED_RANGE",
                    STATUS_PASS,
                    "info",
                    f"Non-negative check for {col}",
                    f"{col}={val_dec} >= 0.",
                )

    # 4. Confidence interval ordering & SE consistency
    ci_specs = list(rules.get("ci_checks", []))
    if not ci_specs:
        est_c = _first_present(row, ["estimate", "mean", "effect", "point_estimate"])
        lo_c = _first_present(row, ["ci_low", "ci_lower", "low", "ci95_low"])
        hi_c = _first_present(row, ["ci_high", "ci_upper", "high", "ci95_high"])
        if est_c and lo_c and hi_c:
            ci_specs.append(
                {
                    "estimate": est_c,
                    "low": lo_c,
                    "high": hi_c,
                    "se": _first_present(row, ["se", "std_err"]),
                    "df": _first_present(row, ["df", "df1"]),
                    "n": _first_present(row, ["n", "total_n"]),
                    "level": 0.95,
                }
            )

    for spec in ci_specs:
        est_c, lo_c, hi_c = spec.get("estimate"), spec.get("low"), spec.get("high")
        if not (est_c in row and lo_c in row and hi_c in row):
            continue
        est_d, _ = parse_decimal(row[est_c])
        lo_d, _ = parse_decimal(row[lo_c])
        hi_d, _ = parse_decimal(row[hi_c])
        if est_d is None or lo_d is None or hi_d is None:
            continue
        if lo_d > hi_d or est_d < lo_d or est_d > hi_d:
            record(
                "STAT-CI-001",
                "CI_ORDERING",
                STATUS_FAIL,
                "critical",
                f"Inverted/invalid CI [{lo_d}, {hi_d}] for {est_c}={est_d}",
                f"Required {lo_c} <= {est_c} <= {hi_c}, got {lo_d} <= {est_d} <= {hi_d}.",
                reported=f"[{lo_d}, {hi_d}] (est={est_d})",
                expected=f"{min(lo_d, hi_d)} <= {est_d} <= {max(lo_d, hi_d)}",
                fix="Fix swapped CI bounds or mismatched point estimate.",
                quip="Your confidence interval is inside-out.",
                field_name=f"{lo_c}/{hi_c}",
            )
        else:
            record(
                "STAT-CI-001",
                "CI_ORDERING",
                STATUS_PASS,
                "info",
                f"CI ordering [{lo_d}, {hi_d}]",
                f"{lo_d} <= {est_d} <= {hi_d} holds.",
            )
            se_c = spec.get("se")
            if se_c and se_c in row:
                se_d, _ = parse_decimal(row[se_c])
                if se_d is not None and se_d > 0:
                    level = float(spec.get("level", 0.95))
                    df_val = None
                    if spec.get("df") and spec["df"] in row:
                        df_dec, _ = parse_decimal(row[spec["df"]])
                        if df_dec is not None and df_dec > 0:
                            df_val = float(df_dec)
                    elif spec.get("n") and spec["n"] in row:
                        n_dec, _ = parse_decimal(row[spec["n"]])
                        if n_dec is not None and n_dec > 1:
                            df_val = float(n_dec - 1)
                    crit = t_critical(level, df_val) if df_val else 1.959963984540054
                    expected_hw = Decimal(str(crit)) * se_d
                    actual_hw = (hi_d - lo_d) / Decimal("2")
                    hw_diff = abs(actual_hw - expected_hw)
                    rel_tol = max(tol_dec, expected_hw * Decimal("0.08"))
                    if hw_diff <= rel_tol:
                        record(
                            "STAT-CI-002",
                            "CI_SE_CONSISTENCY",
                            STATUS_PASS,
                            "info",
                            "CI half-width consistent with SE",
                            f"Half-width {actual_hw:.4f} matches crit*SE={expected_hw:.4f}.",
                        )
                    elif hw_diff <= expected_hw * Decimal("0.20"):
                        record(
                            "STAT-CI-002",
                            "CI_SE_CONSISTENCY",
                            STATUS_WARNING,
                            "medium",
                            "CI half-width mildly diverges from crit*SE",
                            f"Half-width {actual_hw:.4f} vs expected {expected_hw:.4f} (possible z vs t or bootstrap CI).",
                            reported=f"{actual_hw:.4f}",
                            expected=f"{expected_hw:.4f}",
                            fix="Verify whether CI used bootstrap/log-scale or exact t/z multiplier.",
                        )
                    else:
                        record(
                            "STAT-CI-002",
                            "CI_SE_CONSISTENCY",
                            STATUS_FAIL,
                            "high",
                            "CI half-width contradicts reported SE",
                            f"Half-width {actual_hw:.4f} differs sharply from crit*SE={expected_hw:.4f}.",
                            reported=f"{actual_hw:.4f}",
                            expected=f"{expected_hw:.4f}",
                            fix="Recompute CI = estimate +/- crit * SE or fix typo in SE/bounds.",
                            quip="Either your SE or your CI is telling tall tales.",
                        )

    # 5. Summary ordering (min <= q25 <= median <= q75 <= max, min <= mean <= max)
    order_cols = ["min", "q25", "median", "q75", "max"]
    present_order = [(c, parse_decimal(row[c])[0]) for c in order_cols if c in row and row[c].strip() != ""]
    valid_order = [(c, v) for c, v in present_order if v is not None]
    if len(valid_order) >= 2:
        broken = False
        for i in range(len(valid_order) - 1):
            c1, v1 = valid_order[i]
            c2, v2 = valid_order[i + 1]
            if v1 > v2:
                broken = True
                record(
                    "STAT-ORD-001",
                    "SUMMARY_ORDERING",
                    STATUS_FAIL,
                    "high",
                    f"Summary ordering violation ({c1}={v1} > {c2}={v2})",
                    f"Quantile monotonicity violated: {c1}={v1} exceeds {c2}={v2}.",
                    reported=f"{c1}={v1}, {c2}={v2}",
                    expected=f"{c1} <= {c2}",
                    fix=f"Verify quantile columns ({', '.join(c for c, _ in valid_order)}).",
                    quip="A median above Q75 defies Euclidean geometry.",
                )
        if not broken:
            record(
                "STAT-ORD-001",
                "SUMMARY_ORDERING",
                STATUS_PASS,
                "info",
                "Summary quantile ordering",
                " <= ".join(f"{c}={v}" for c, v in valid_order),
            )

    if "mean" in row and ("min" in row or "max" in row):
        m_val, _ = parse_decimal(row["mean"])
        lo_v = parse_decimal(row["min"])[0] if "min" in row else None
        hi_v = parse_decimal(row["max"])[0] if "max" in row else None
        if m_val is not None:
            if (lo_v is not None and m_val < lo_v) or (hi_v is not None and m_val > hi_v):
                record(
                    "STAT-ORD-002",
                    "SUMMARY_ORDERING",
                    STATUS_FAIL,
                    "critical",
                    f"Mean outside [min, max] ({m_val})",
                    f"Reported mean={m_val} lies outside [{lo_v}, {hi_v}].",
                    reported=str(m_val),
                    expected=f"[{lo_v}, {hi_v}]",
                    fix="Recompute mean, min, and max from the underlying sample.",
                    quip="Even Lake Wobegon cannot put the mean above the max.",
                )

    # 6. GRIM / GRIMMER checks
    grim_specs = list(rules.get("grim_checks", []))
    if not grim_specs:
        mean_col = _first_present(row, ["mean", "likert_mean", "score_mean"])
        n_col = _first_present(row, ["n", "total_n", "sample_size"])
        sd_col = _first_present(row, ["sd", "std"])
        scale_flag = row.get("integer_scale") or row.get("grim_check") or row.get("scale_type")
        if mean_col and n_col and _is_truthy(scale_flag):
            items_val = int(row.get("items", "1") or "1")
            grim_specs.append({"mean": mean_col, "n": n_col, "sd": sd_col, "items": items_val})

    for spec in grim_specs:
        m_col = spec.get("mean", "mean")
        n_col = spec.get("n", "n")
        sd_col = spec.get("sd")
        if m_col not in row:
            continue
        m_raw = row[m_col]
        if not m_raw.strip():
            continue
        n_dec, _ = parse_decimal(row.get(n_col, ""))
        n_int = int(n_dec) if n_dec is not None and n_dec == int(n_dec) else None
        items_val = int(spec.get("items", 1))
        sd_raw = row.get(sd_col) if sd_col and sd_col in row else None

        gres = grim_check(
            label=f"{row_label}:{m_col}",
            mean_str=m_raw,
            n=n_int,
            items=items_val,
            rounding=rounding,
            sd_str=sd_raw,
        )
        grims.append(gres)
        if gres.grim_status in (STATUS_FAIL, STATUS_WARNING, STATUS_UNKNOWN):
            record(
                "STAT-GRIM-001",
                "GRIM_GRANULARITY",
                gres.grim_status,
                "high" if gres.grim_status == STATUS_FAIL else "medium",
                f"GRIM check on {m_col}={m_raw} (n={n_int}, items={items_val})",
                gres.note,
                reported=m_raw,
                expected=gres.nearest_valid_mean,
                fix=f"Check raw integer sum or sample size n={n_int}; nearest valid mean is {gres.nearest_valid_mean}.",
                quip="Integers divided by N cannot conjure that decimal out of thin air.",
                field_name=m_col if gres.grim_status == STATUS_FAIL else None,
            )
        else:
            record("STAT-GRIM-001", "GRIM_GRANULARITY", STATUS_PASS, "info", f"GRIM check on {m_col}", gres.note)

        if gres.grimmer_status in (STATUS_FAIL, STATUS_WARNING):
            record(
                "STAT-GRIMMER-001",
                "GRIMMER_GRANULARITY",
                gres.grimmer_status,
                "high" if gres.grimmer_status == STATUS_FAIL else "medium",
                f"GRIMMER SD check on {sd_col}={sd_raw} (n={n_int})",
                gres.note,
                reported=sd_raw,
                fix=f"Recompute sample SD from raw integer scores at n={n_int}.",
                quip="The reported SD fails parity with the integer sum of squares.",
            )

    return findings, grims, candidates, checks_log
