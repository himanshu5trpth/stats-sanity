# GRIM, GRIMMER, and Pure-Python P-Value Recomputation

## GRIM (Granularity-Related Inconsistency of Means)

For `n` respondents answering an `items`-item integer scale (such as a 1–5 Likert item, `items=1`), the raw sum `S` is an integer, so the true mean must equal `S / (n * items)`.

- When `n * items < 10^d` (where `d` is the number of reported decimal places in the mean string), only a subset of `d`-decimal strings are mathematically attainable.
- Example: At `n = 10`, `items = 1`, `mean = 3.33` is **impossible** (`33 / 10 = 3.30`, `34 / 10 = 3.40`).
- Rounding boundaries matter: at `n = 8`, `25 / 8 = 3.125`. Under `half-even`, `3.125 -> 3.12`. Under `half-up`, `3.125 -> 3.13`. Stats Sanity flags mismatches that hold only under the alternate rounding rule as `WARNING`.

## GRIMMER (SD Granularity Check)

For integer observations `x_i`, `sum(x_i^2) ≡ sum(x_i) (mod 2)` because `x_i^2` and `x_i` always have the same parity. Stats Sanity uses high-precision `Decimal.sqrt()` over valid integer sums `S` and parity-consistent `SS` values to detect impossible sample SDs.

## Pure-Python Statistical CDFs

All distribution functions run using the Python standard library (`math.lgamma`, `math.erf`, `math.erfc`, and modified Lentz continued fractions):

- **Normal (`z`)**: `0.5 * erfc(|z| / sqrt(2))` (1-tailed) or `erfc(|z| / sqrt(2))` (2-tailed).
- **Student's `t`**: `betainc(df / 2, 0.5, df / (df + t^2))` (2-tailed), `0.5 * p_two` (1-tailed).
- **Snedecor's `F`**: `betainc(df2 / 2, df1 / 2, df2 / (df2 + df1 * F))` (upper-tail).
- **Chi-square (`chi2`)**: `gammaincc(df / 2, chi2 / 2)` (upper-tail).

When `scipy` is installed, `statsane` cross-checks pure-Python results against `scipy.stats` and records the difference.

## Alpha-Threshold Decision Flips (`STAT-PVAL-002`)

A `p`-value error is flagged as a critical **Alpha Decision Flip** when `(reported_p < alpha)` disagrees with `(recomputed_p < alpha)`. For example, `t(28) = 1.85` yields two-tailed `p = 0.07489 >= 0.05`, so reporting `p = 0.042` flips a non-significant result into a false discovery.
