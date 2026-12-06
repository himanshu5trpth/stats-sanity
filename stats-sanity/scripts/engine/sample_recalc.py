"""Non-destructive raw sample recalculation (mean, SD, SE, median, IQR, 95% t-CI)."""

from __future__ import annotations

import math
from decimal import Decimal
from typing import Any

from .arithmetic_rules import parse_decimal, quantize_decimal
from .models import (
    STATUS_FAIL,
    STATUS_PASS,
    STATUS_WARNING,
    AuditFinding,
    CandidateFix,
    SampleRecalcResult,
)
from .stat_recompute import t_critical


def _percentile_linear(sorted_vals: list[float], q: float) -> float:
    """Linear-interpolation quantile (matching numpy/R type=7 default)."""
    if not sorted_vals:
        raise ValueError("Empty sample")
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    pos = (len(sorted_vals) - 1) * q
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return sorted_vals[lo]
    frac = pos - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


def compute_sample_summary(group: str, values: list[float]) -> SampleRecalcResult:
    """Compute sample mean, sample SD (ddof=1), SE, median, Q25, Q75, IQR, and 95% t-CI."""
    n = len(values)
    if n == 0:
        raise ValueError(f"Group '{group}' has zero observations.")
    s_vals = sorted(values)
    mean_v = sum(values) / n
    if n > 1:
        var_v = sum((x - mean_v) ** 2 for x in values) / (n - 1)
        sd_v = math.sqrt(var_v)
        se_v = sd_v / math.sqrt(n)
        t_crit = t_critical(0.95, n - 1)
        ci_lo = mean_v - t_crit * se_v
        ci_hi = mean_v + t_crit * se_v
    else:
        sd_v = 0.0
        se_v = 0.0
        ci_lo = mean_v
        ci_hi = mean_v

    q25 = _percentile_linear(s_vals, 0.25)
    med = _percentile_linear(s_vals, 0.50)
    q75 = _percentile_linear(s_vals, 0.75)
    iqr = q75 - q25

    candidate_row = {
        "group": group,
        "n": n,
        "mean": round(mean_v, 6),
        "sd": round(sd_v, 6),
        "se": round(se_v, 6),
        "median": round(med, 6),
        "q25": round(q25, 6),
        "q75": round(q75, 6),
        "iqr": round(iqr, 6),
        "ci95_low": round(ci_lo, 6),
        "ci95_high": round(ci_hi, 6),
    }

    return SampleRecalcResult(
        group=group,
        n=n,
        mean=mean_v,
        sd=sd_v,
        se=se_v,
        median=med,
        q25=q25,
        q75=q75,
        iqr=iqr,
        ci95_low=ci_lo,
        ci95_high=ci_hi,
        candidate_row=candidate_row,
    )


def compare_samples_to_table(
    samples: dict[str, list[float]],
    rows: list[dict[str, str]],
    *,
    tol: float = 1e-3,
    rounding: str = "half-even",
) -> tuple[list[SampleRecalcResult], list[AuditFinding], list[CandidateFix], int]:
    """Compare recalculated sample statistics to matching table rows without modifying source files."""
    recalcs: list[SampleRecalcResult] = []
    findings: list[AuditFinding] = []
    candidates: list[CandidateFix] = []
    passed_checks = 0

    row_by_key: dict[str, tuple[int, dict[str, str]]] = {}
    for idx, row in enumerate(rows, start=1):
        for key_col in ("group", "row_id", "model", "condition", "arm", "name", "id"):
            if key_col in row and row[key_col].strip():
                row_by_key[row[key_col].strip()] = (idx, row)
                break

    tol_dec = Decimal(str(tol))
    field_map = [
        ("n", "n", True),
        ("mean", "mean", False),
        ("sd", "sd", False),
        ("se", "se", False),
        ("median", "median", False),
        ("q25", "q25", False),
        ("q75", "q75", False),
        ("iqr", "iqr", False),
        ("ci95_low", "ci_low", False),
        ("ci95_high", "ci_high", False),
    ]

    for grp, vals in samples.items():
        if not vals:
            continue
        res = compute_sample_summary(grp, vals)
        matched = row_by_key.get(grp)
        if matched:
            row_idx, row = matched
            loc = f"row {row_idx} ({grp})"
            for attr, col_name, is_int in field_map:
                # Also check ci95_low / ci_lower aliases
                actual_col = col_name
                if actual_col not in row:
                    if col_name == "ci_low" and "ci95_low" in row:
                        actual_col = "ci95_low"
                    elif col_name == "ci_high" and "ci95_high" in row:
                        actual_col = "ci95_high"
                    else:
                        continue
                rep_dec, places = parse_decimal(row[actual_col])
                if rep_dec is None:
                    continue
                exp_float = getattr(res, attr)
                exp_dec = Decimal(str(exp_float))
                exp_q = quantize_decimal(exp_dec, 0 if is_int else max(places, 4), rounding)
                diff = abs(rep_dec - exp_dec)
                eff_tol = Decimal("0") if is_int else max(tol_dec, Decimal("1e-" + str(places)) * Decimal("0.51") if places > 0 else tol_dec)
                if diff > eff_tol:
                    status = STATUS_WARNING if (not is_int and diff <= eff_tol * Decimal("2")) else STATUS_FAIL
                    disc = {
                        "field": actual_col,
                        "reported": str(rep_dec),
                        "recalculated": str(exp_q),
                        "difference": f"{float(diff):.6g}",
                    }
                    res.discrepancies.append(disc)
                    findings.append(
                        AuditFinding(
                            rule_id="STAT-RAW-001",
                            category="RAW_SAMPLE_RECALC",
                            status=status,
                            severity="high" if status == STATUS_FAIL else "medium",
                            location=loc,
                            title=f"Raw sample mismatch on {actual_col}",
                            message=(
                                f"Recalculated {actual_col}={exp_q} from {res.n} raw observations "
                                f"disagrees with reported {actual_col}={rep_dec}."
                            ),
                            reported=str(rep_dec),
                            expected=str(exp_q),
                            difference=f"{float(diff):.6g}",
                            fix=f"Update {actual_col} in candidate copy to {exp_q} (source CSV left untouched).",
                            quip="The raw numbers refused to corroborate your summary table.",
                        )
                    )
                    candidates.append(
                        CandidateFix(
                            location=loc,
                            field=actual_col,
                            reported=str(rep_dec),
                            candidate_value=str(exp_q),
                            reason="Raw sample recalculation mismatch",
                            source="STAT-RAW-001",
                        )
                    )
                else:
                    passed_checks += 1
        recalcs.append(res)

    return recalcs, findings, candidates, passed_checks
