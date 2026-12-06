# Statistical Audit Rules Reference

Stats Sanity enforces deterministic checks across five audit families using `decimal.Decimal` arithmetic (`ROUND_HALF_EVEN` or `ROUND_HALF_UP`).

## 1. Status Taxonomy

| Status | Meaning | Exit code impact |
| --- | --- | --- |
| `PASS` | Exact match within configured tolerance and rounding rule | `0` |
| `FAIL` | Mathematical impossibility, broken ordering, GRIM/GRIMMER failure, or wrong/flipping p-value | `1` |
| `WARNING` | Rounding knife-edge (e.g., valid under `half-up` when `half-even` is set, or `p=0.000`) | `0` (`1` with `--fail-on-warn`) |
| `UNKNOWN` | Required input missing (`df`, `df1`/`df2`, `n`, or non-numeric cell) | `0` |
| `NOT_RUN` | Check not applicable to this row (e.g., GRIMMER omitted when `sd` is absent) | `0` |

## 2. Arithmetic & Structural Checks

1. **Numerator / Denominator / Percentage (`STAT-PCT-001`, `STAT-PCT-002`)**
   - Verifies `0 <= k <= n`, `n > 0`, and `abs(reported_pct - (k / n * scale)) <= tol`.
   - Default `scale = 100` for percentages (`pct`, `percent`, `rate_pct`) or `1` for unit proportions.
2. **Row / Subgroup Sums (`STAT-SUM-001`)**
   - Verifies `sum(parts) == total_n` within `tol`.
3. **Bounded Metric Ranges (`STAT-BND-001`, `STAT-BND-002`)**
   - Unit-bounded metrics (`accuracy`, `precision`, `recall`, `f1`, `auroc`, `auc`, `specificity`, `sensitivity`, `p_value`, `reported_p`) must lie in `[0, 1]` (or `[0, 100]` when `%`-suffixed).
   - Non-negative metrics (`sd`, `se`, `rmse`, `mae`, `iqr`, `n`, `total_n`, `df`, `df1`, `df2`) must be `>= 0`.
4. **Confidence Interval Ordering & SE Consistency (`STAT-CI-001`, `STAT-CI-002`)**
   - Enforces `ci_low <= estimate <= ci_high`.
   - When `se` is present and positive, compares `(ci_high - ci_low) / 2` to `t_crit(0.95, df) * se` (or `1.96 * se` when `df`/`n` is absent).
5. **Summary Quantile Ordering (`STAT-ORD-001`, `STAT-ORD-002`)**
   - Enforces `min <= q25 <= median <= q75 <= max` and `min <= mean <= max`.

## 3. Rules File Schema (`rules.json` / `rules.yaml`)

```json
{
  "alpha": 0.05,
  "tol": 0.0005,
  "p_tol": 0.002,
  "rounding": "half-even",
  "tails": "two",
  "percentage_checks": [{"k": "k", "n": "n", "pct": "pct", "scale": 100, "tol": 0.01}],
  "sum_checks": [{"parts": ["n_pos", "n_neg"], "total": "total_n", "tol": 0}],
  "ci_checks": [{"estimate": "estimate", "low": "ci_low", "high": "ci_high", "se": "se", "n": "n", "level": 0.95}],
  "sample_mapping": {"group_col": "group", "value_col": "value"}
}
```
