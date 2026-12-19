"""Pure-Python statistical CDFs (normal, t, F, chi2) + optional SciPy cross-check."""

from __future__ import annotations

import math
from decimal import Decimal, InvalidOperation
from typing import Any

from .models import (
    STATUS_FAIL,
    STATUS_PASS,
    STATUS_UNKNOWN,
    STATUS_WARNING,
    PValueCheck,
    scipy_available,
)

_FPMIN = 1e-300
_EPS = 3e-14
_MAXIT = 300


def _betacf(a: float, b: float, x: float) -> float:
    """Evaluates continued fraction for incomplete beta via modified Lentz's method."""
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < _FPMIN:
        d = _FPMIN
    d = 1.0 / d
    h = d
    for m in range(1, _MAXIT + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < _FPMIN:
            d = _FPMIN
        c = 1.0 + aa / c
        if abs(c) < _FPMIN:
            c = _FPMIN
        d = 1.0 / d
        h *= d * c

        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < _FPMIN:
            d = _FPMIN
        c = 1.0 + aa / c
        if abs(c) < _FPMIN:
            c = _FPMIN
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < _EPS:
            break
    return h


def betainc(a: float, b: float, x: float) -> float:
    """Regularized incomplete beta function I_x(a, b) for a > 0, b > 0, 0 <= x <= 1."""
    if a <= 0.0 or b <= 0.0:
        raise ValueError("betainc requires a > 0 and b > 0")
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0

    log_bt = (
        math.lgamma(a + b)
        - math.lgamma(a)
        - math.lgamma(b)
        + a * math.log(x)
        + b * math.log(1.0 - x)
    )
    bt = math.exp(log_bt)
    if x < (a + 1.0) / (a + b + 2.0):
        return max(0.0, min(1.0, bt * _betacf(a, b, x) / a))
    return max(0.0, min(1.0, 1.0 - bt * _betacf(b, a, 1.0 - x) / b))


def gammaincc(a: float, x: float) -> float:
    """Regularized upper incomplete gamma function Q(a, x) for a > 0, x >= 0."""
    if a <= 0.0:
        raise ValueError("gammaincc requires a > 0")
    if x <= 0.0:
        return 1.0

    log_prefactor = -x + a * math.log(x) - math.lgamma(a)
    if x < a + 1.0:
        # Series representation for lower P(a, x), then Q = 1 - P
        ap = a
        term = 1.0 / a
        total = term
        for _ in range(_MAXIT):
            ap += 1.0
            term *= x / ap
            total += term
            if abs(term) <= abs(total) * _EPS:
                break
        p_lower = total * math.exp(log_prefactor)
        return max(0.0, min(1.0, 1.0 - p_lower))

    # Continued fraction for upper Q(a, x)
    b = x + 1.0 - a
    c = 1.0 / _FPMIN
    d = 1.0 / b if abs(b) >= _FPMIN else 1.0 / _FPMIN
    h = d
    for i in range(1, _MAXIT + 1):
        an = -i * (i - a)
        b += 2.0
        d = an * d + b
        if abs(d) < _FPMIN:
            d = _FPMIN
        c = b + an / c
        if abs(c) < _FPMIN:
            c = _FPMIN
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < _EPS:
            break
    return max(0.0, min(1.0, math.exp(log_prefactor) * h))


def norm_p_value(z: float, *, tails: str = "two") -> float:
    """Exact normal p-value using math.erfc."""
    one_tail = 0.5 * math.erfc(abs(z) / math.sqrt(2.0))
    if tails == "one":
        return one_tail
    return min(1.0, 2.0 * one_tail)


def t_p_value(t_stat: float, df: float, *, tails: str = "two") -> float:
    """Exact Student's t p-value using regularized incomplete beta."""
    if df <= 0.0:
        raise ValueError("t-test requires df > 0")
    x = df / (df + t_stat * t_stat)
    p_two = betainc(0.5 * df, 0.5, x)
    if tails == "one":
        return 0.5 * p_two
    return p_two


def f_p_value(f_stat: float, df1: float, df2: float, *, tails: str = "one") -> float:
    """Exact Snedecor's F upper-tail p-value using regularized incomplete beta."""
    if df1 <= 0.0 or df2 <= 0.0:
        raise ValueError("F-test requires df1 > 0 and df2 > 0")
    if f_stat <= 0.0:
        return 1.0
    x = df2 / (df2 + df1 * f_stat)
    p_upper = betainc(0.5 * df2, 0.5 * df1, x)
    # F-tests are inherently upper-tail; if someone requests two-tailed explicitly, keep upper-tail standard
    return p_upper


def chi2_p_value(chi2_stat: float, df: float, *, tails: str = "one") -> float:
    """Exact chi-square upper-tail p-value using regularized upper incomplete gamma."""
    if df <= 0.0:
        raise ValueError("chi2 test requires df > 0")
    if chi2_stat <= 0.0:
        return 1.0
    return gammaincc(0.5 * df, 0.5 * chi2_stat)


def t_critical(conf_level: float, df: float) -> float:
    """Compute two-sided Student's t critical value t_{1-(1-level)/2, df} in pure Python."""
    if not (0.0 < conf_level < 1.0) or df <= 0.0:
        raise ValueError("Invalid confidence level or df")
    target_two_tail_p = 1.0 - conf_level
    lo, hi = 0.0, 100.0
    while t_p_value(hi, df, tails="two") > target_two_tail_p and hi < 1e6:
        hi *= 2.0
    for _ in range(90):
        mid = 0.5 * (lo + hi)
        if t_p_value(mid, df, tails="two") > target_two_tail_p:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _scipy_cross_check(
    test_type: str,
    statistic: float,
    df1: float | None,
    df2: float | None,
    tails: str,
) -> float | None:
    if not scipy_available():
        return None
    try:
        from scipy import stats  # type: ignore

        if test_type == "z":
            p_one = float(stats.norm.sf(abs(statistic)))
            return p_one if tails == "one" else min(1.0, 2.0 * p_one)
        if test_type == "t" and df1 is not None:
            p_one = float(stats.t.sf(abs(statistic), df1))
            return p_one if tails == "one" else min(1.0, 2.0 * p_one)
        if test_type == "F" and df1 is not None and df2 is not None:
            return float(stats.f.sf(statistic, df1, df2))
        if test_type == "chi2" and df1 is not None:
            return float(stats.chi2.sf(statistic, df1))
    except Exception:
        return None
    return None


def normalize_test_type(raw: str) -> str:
    low = raw.strip().lower().replace("²", "2").replace("^2", "2")
    if low in ("z", "z-test", "norm", "normal"):
        return "z"
    if low in ("t", "t-test", "student", "welch"):
        return "t"
    if low in ("f", "f-test", "anova"):
        return "F"
    if low in ("chi2", "chi", "chisq", "x2", "chi-square", "chi_square"):
        return "chi2"
    return raw.strip()


def recompute_and_compare(
    *,
    label: str,
    test_type: str,
    statistic: float | None,
    df1: float | None = None,
    df2: float | None = None,
    n: int | None = None,
    reported_p: float | None = None,
    reported_op: str = "=",
    tails: str | None = "two",
    alpha: float = 0.05,
    tol: float = 0.002,
) -> PValueCheck:
    """Recompute exact p-value and flag numerical errors and alpha decision flips."""
    kind = normalize_test_type(test_type)
    eff_tails = tails or ("one" if kind in ("F", "chi2") else "two")
    if kind in ("F", "chi2"):
        # F and chi-square are inherently upper-tail omnibus tests
        eff_tails = "one"

    if statistic is None:
        return PValueCheck(
            label=label,
            test_type=kind,
            statistic=None,
            df1=df1,
            df2=df2,
            n=n,
            tails=eff_tails,
            reported_p=reported_p,
            reported_op=reported_op,
            recomputed_p=None,
            alpha=alpha,
            status=STATUS_UNKNOWN,
            note="Missing test statistic; cannot recompute p-value.",
        )

    if kind == "t" and (df1 is None or df1 <= 0):
        return PValueCheck(
            label=label,
            test_type=kind,
            statistic=statistic,
            df1=df1,
            df2=df2,
            n=n,
            tails=eff_tails,
            reported_p=reported_p,
            reported_op=reported_op,
            recomputed_p=None,
            alpha=alpha,
            status=STATUS_UNKNOWN,
            note="Missing or non-positive df for t-test; cannot recompute p-value.",
        )

    if kind == "F" and (df1 is None or df2 is None or df1 <= 0 or df2 <= 0):
        return PValueCheck(
            label=label,
            test_type=kind,
            statistic=statistic,
            df1=df1,
            df2=df2,
            n=n,
            tails=eff_tails,
            reported_p=reported_p,
            reported_op=reported_op,
            recomputed_p=None,
            alpha=alpha,
            status=STATUS_UNKNOWN,
            note="Missing or non-positive (df1, df2) for F-test; cannot recompute p-value.",
        )

    if kind == "chi2" and (df1 is None or df1 <= 0):
        return PValueCheck(
            label=label,
            test_type=kind,
            statistic=statistic,
            df1=df1,
            df2=df2,
            n=n,
            tails=eff_tails,
            reported_p=reported_p,
            reported_op=reported_op,
            recomputed_p=None,
            alpha=alpha,
            status=STATUS_UNKNOWN,
            note="Missing or non-positive df for chi2 test; cannot recompute p-value.",
        )

    if kind not in ("z", "t", "F", "chi2"):
        return PValueCheck(
            label=label,
            test_type=kind,
            statistic=statistic,
            df1=df1,
            df2=df2,
            n=n,
            tails=eff_tails,
            reported_p=reported_p,
            reported_op=reported_op,
            recomputed_p=None,
            alpha=alpha,
            status=STATUS_UNKNOWN,
            note=f"Unsupported test type '{test_type}'.",
        )

    if kind == "z":
        recomputed = norm_p_value(statistic, tails=eff_tails)
    elif kind == "t":
        recomputed = t_p_value(statistic, float(df1), tails=eff_tails)
    elif kind == "F":
        recomputed = f_p_value(statistic, float(df1), float(df2), tails=eff_tails)
    else:
        recomputed = chi2_p_value(statistic, float(df1), tails=eff_tails)

    scipy_p = _scipy_cross_check(kind, statistic, df1, df2, eff_tails)
    backend = "pure-python+scipy" if scipy_p is not None else "pure-python"
    scipy_diff = abs(recomputed - scipy_p) if scipy_p is not None else None

    if reported_p is None:
        return PValueCheck(
            label=label,
            test_type=kind,
            statistic=statistic,
            df1=df1,
            df2=df2,
            n=n,
            tails=eff_tails,
            reported_p=None,
            reported_op=reported_op,
            recomputed_p=recomputed,
            alpha=alpha,
            status=STATUS_PASS,
            recomputed_sig=(recomputed < alpha),
            backend=backend,
            scipy_max_diff=scipy_diff,
            note="Recomputed p-value without a reported p-value to compare.",
        )

    if reported_p < 0.0 or reported_p > 1.0:
        return PValueCheck(
            label=label,
            test_type=kind,
            statistic=statistic,
            df1=df1,
            df2=df2,
            n=n,
            tails=eff_tails,
            reported_p=reported_p,
            reported_op=reported_op,
            recomputed_p=recomputed,
            alpha=alpha,
            status=STATUS_FAIL,
            backend=backend,
            scipy_max_diff=scipy_diff,
            note=f"Reported p={reported_p} is outside [0, 1].",
        )

    # A bound implies a decision only if all p-values it allows
    # fall on the same side of the strict significance threshold.
    if reported_op == "<":
        rep_sig = True if reported_p <= alpha else None
    elif reported_op == "<=":
        rep_sig = True if reported_p < alpha else None
    elif reported_op in (">", ">="):
        rep_sig = False if reported_p >= alpha else None
    else:
        rep_sig = reported_p < alpha
    rec_sig = recomputed < alpha
    decision_flip = rep_sig is not None and (rep_sig != rec_sig)

    op_ok = True
    note_parts: list[str] = []
    if reported_op == "<":
        op_ok = recomputed < reported_p
    elif reported_op == "<=":
        op_ok = recomputed <= reported_p + tol
    elif reported_op == ">":
        op_ok = recomputed > reported_p
    elif reported_op == ">=":
        op_ok = recomputed >= reported_p - tol
    else:
        diff = abs(recomputed - reported_p)
        op_ok = diff <= tol

    # Check if a 1-tailed vs 2-tailed mix-up explains the discrepancy
    alt_note = ""
    if not op_ok and kind in ("z", "t"):
        other_tails = "one" if eff_tails == "two" else "two"
        alt_p = norm_p_value(statistic, tails=other_tails) if kind == "z" else t_p_value(statistic, float(df1), tails=other_tails)
        if abs(alt_p - reported_p) <= max(tol, 0.003):
            alt_note = f" Matches {other_tails}-tailed p={alt_p:.6g}; check tail specification."

    if decision_flip:
        status = STATUS_FAIL
        note_parts.append(
            f"ALPHA DECISION FLIP at alpha={alpha}: reported p {reported_op} {reported_p:g} "
            f"({'significant' if rep_sig else 'not significant'}), recomputed p={recomputed:.6g} "
            f"({'significant' if rec_sig else 'not significant'})."
        )
    elif not op_ok:
        diff = abs(recomputed - reported_p)
        # Check whether it is just a rounding edge (e.g. reported rounded to 2/3 decimals or within 5*tol)
        if reported_op == "=" and diff <= max(tol * 2.5, 0.005) and round(recomputed, 2) == round(reported_p, 2):
            status = STATUS_WARNING
            note_parts.append(
                f"Rounding-edge discrepancy: reported {reported_p:g}, recomputed {recomputed:.6g} (diff={diff:.6g})."
            )
        else:
            status = STATUS_FAIL
            note_parts.append(
                f"Numeric mismatch: reported p {reported_op} {reported_p:g}, recomputed {recomputed:.6g}."
            )
    else:
        if reported_op == "=" and reported_p == 0.0 and recomputed > 0.0:
            status = STATUS_WARNING
            note_parts.append(
                f"Reported exact p=0; prefer inequality p < 0.001 (recomputed {recomputed:.3e})."
            )
        else:
            status = STATUS_PASS
            note_parts.append(f"Consistent ({eff_tails}-tailed, recomputed p={recomputed:.6g}).")

    if alt_note:
        note_parts.append(alt_note.strip())

    return PValueCheck(
        label=label,
        test_type=kind,
        statistic=statistic,
        df1=df1,
        df2=df2,
        n=n,
        tails=eff_tails,
        reported_p=reported_p,
        reported_op=reported_op,
        recomputed_p=recomputed,
        alpha=alpha,
        status=status,
        decision_flip=decision_flip,
        reported_sig=rep_sig,
        recomputed_sig=rec_sig,
        backend=backend,
        scipy_max_diff=scipy_diff,
        note=" ".join(note_parts),
    )


def _probability(value: float | str) -> Decimal:
    try:
        p = Decimal(str(value))
    except InvalidOperation as exc:
        raise ValueError("Expected a probability in [0, 1]") from exc
    if not p.is_finite() or not 0 <= p <= 1:
        raise ValueError("Expected a probability in [0, 1]")
    return p


def holm_adjust(raw_p: list[float | str]) -> list[Decimal]:
    """Holm-Bonferroni adjusted p-values for one family, in the input order.

    Inputs are converted with ``Decimal(str(p))`` so decimal literals such as
    ``0.011`` are not distorted by binary floats. Adjusted values use the
    running maximum over the sorted raw values and are capped at 1.
    """
    if not raw_p:
        raise ValueError("A Holm family cannot be empty")
    values = [_probability(p) for p in raw_p]
    m = len(values)
    order = sorted(range(m), key=lambda i: values[i])
    adjusted: list[Decimal] = [Decimal(0)] * m
    running = Decimal(0)
    for rank, idx in enumerate(order):
        running = max(running, min(Decimal(1), values[idx] * (m - rank)))
        adjusted[idx] = running
    return adjusted


def bonferroni_adjust(raw_p: list[float | str]) -> list[Decimal]:
    """Bonferroni adjusted p-values for one family, in the input order.

    Each raw value is multiplied by the family size and capped at 1.
    """
    if not raw_p:
        raise ValueError("A Bonferroni family cannot be empty")
    values = [_probability(p) for p in raw_p]
    m = Decimal(len(values))
    return [min(Decimal(1), v * m) for v in values]


def bh_adjust(raw_p: list[float | str]) -> list[Decimal]:
    """Benjamini-Hochberg adjusted p-values (q-values) for one family.

    Step-up procedure: ``p_(i) * m / i`` on the sorted raw values, then a
    running minimum from the largest rank down, capped at 1. Results are in
    the input order.
    """
    if not raw_p:
        raise ValueError("A Benjamini-Hochberg family cannot be empty")
    values = [_probability(p) for p in raw_p]
    m = len(values)
    order = sorted(range(m), key=lambda i: values[i])
    adjusted: list[Decimal] = [Decimal(0)] * m
    running = Decimal(1)
    for rank in range(m, 0, -1):
        idx = order[rank - 1]
        running = min(running, values[idx] * m / rank)
        adjusted[idx] = running
    return adjusted


ADJUSTERS = {
    "bonferroni": bonferroni_adjust,
    "holm": holm_adjust,
    "bh": bh_adjust,
}


def _check_family(
    adjusted_values: list[Decimal],
    raw_p: list[float | str],
    reported_adj: list[float | str],
    alpha: float | str,
    tol: float | str,
) -> list[dict[str, Any]]:
    if len(raw_p) != len(reported_adj):
        raise ValueError("raw_p and reported_adj must have the same length")
    cutoff = _probability(alpha)
    if not 0 < cutoff < 1:
        raise ValueError("alpha must be strictly between 0 and 1")
    tolerance = _probability(tol)
    rows: list[dict[str, Any]] = []
    for raw, rep, adj in zip(raw_p, reported_adj, adjusted_values):
        raw_d = Decimal(str(raw))
        rep_d = _probability(rep)
        rows.append(
            {
                "raw_p": raw_d,
                "reported_adj": rep_d,
                "recomputed_adj": adj,
                "value_mismatch": abs(rep_d - adj) > tolerance,
                "decision_flip": (raw_d < cutoff) != (adj < cutoff),
            }
        )
    return rows


def holm_check(
    raw_p: list[float | str],
    reported_adj: list[float | str],
    alpha: float | str = "0.05",
    tol: float | str = "0.0005",
) -> list[dict[str, Any]]:
    """Compare reported adjusted p-values with a Holm recomputation, row by row.

    value_mismatch compares reported and recomputed adjusted p-values
    using an absolute tolerance. decision_flip compares the raw decision
    with the recomputed Holm decision, using strict p < alpha throughout.
    """
    if len(raw_p) != len(reported_adj):
        raise ValueError("raw_p and reported_adj must have the same length")
    return _check_family(holm_adjust(raw_p), raw_p, reported_adj, alpha, tol)


def adjustment_check(
    raw_p: list[float | str],
    reported_adj: list[float | str],
    method: str,
    alpha: float | str = "0.05",
    tol: float | str = "0.0005",
) -> list[dict[str, Any]]:
    """Row-by-row check against Bonferroni, Holm or Benjamini-Hochberg.

    ``method`` is ``"bonferroni"``, ``"holm"`` or ``"bh"``. The two flags
    mean the same as in :func:`holm_check`.
    """
    try:
        adjust = ADJUSTERS[method.lower()]
    except (KeyError, AttributeError):
        raise ValueError("method must be one of: bonferroni, holm, bh") from None
    if len(raw_p) != len(reported_adj):
        raise ValueError("raw_p and reported_adj must have the same length")
    return _check_family(adjust(raw_p), raw_p, reported_adj, alpha, tol)


def diagnose_adjustment(
    raw_p: list[float | str],
    reported_adj: list[float | str],
    tol: float | str = "0.0005",
) -> dict[str, bool]:
    """Which procedure, if any, reproduces every reported adjusted value.

    Returns one flag per method plus ``unadjusted``, true when the reported
    values equal the raw values, which catches raw p-values labelled as
    corrected. Several methods can match when a family is small or the values
    coincide, so this narrows the choice rather than naming a single method.
    """
    if len(raw_p) != len(reported_adj):
        raise ValueError("raw_p and reported_adj must have the same length")
    tolerance = _probability(tol)
    reported = [_probability(v) for v in reported_adj]

    def matches(values: list[Decimal]) -> bool:
        return all(abs(r - v) <= tolerance for r, v in zip(reported, values))

    result = {name: matches(adjust(raw_p)) for name, adjust in ADJUSTERS.items()}
    result["unadjusted"] = matches([_probability(p) for p in raw_p])
    return result
