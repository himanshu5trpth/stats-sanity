# Worked Example: Auditing `examples/submission-eve-results`

## Input Snapshot

- `results.csv`: 5 rows (`Baseline`, `Model-A`, `Model-B`, `Survey-Arm`, `Subgroup-C`)
- `raw_folds.csv`: 10 raw fold values each for `Baseline` and `Model-A`
- `manuscript_stats.md`: 4 APA test claims (`F`, `t`, `chi2`, and a missing-`df` `t` test)

## Command

```shell
statsane audit examples/submission-eve-results --verbose
```

## Expected Findings

1. **`Baseline`** — `PASS`: Percentage `8/10 = 80.00%`, subgroup sum `8 + 2 = 10`, CI `[0.7969, 0.8231]`, raw folds match (`mean=0.8100`, `sd=0.0183`), and `t(28) = 2.50, p = 0.0185` matches (`0.01853`).
2. **`Model-A`** — `FAIL`:
   - `STAT-PCT-001`: `17 / 25 * 100 = 68.00%`, not `71.20%`.
   - `STAT-RAW-001`: `raw_folds.csv` has `n=10` (`mean=0.8300`), disagreeing with reported `n=25, mean=0.8550`.
3. **`Model-B`** — `FAIL`:
   - `STAT-SUM-001`: `14 + 5 = 19 != 20`.
   - `STAT-CI-001`: Inverted CI `[0.8900, 0.7900]` (`ci_low > ci_high`).
4. **`Survey-Arm`** — `FAIL`:
   - `STAT-GRIM-001`: Integer-scale `mean=3.33` at `n=10` is impossible (nearest valid `3.30`).
   - `STAT-PVAL-002`: `t(28) = 1.85` has two-tailed `p = 0.07489 >= 0.05`, flipping reported `p = 0.0420` across `alpha = 0.05`.
5. **`Subgroup-C`** — `UNKNOWN`:
   - `STAT-PVAL-001`: Missing `df` (`NA`) prevents recomputing `t = 2.31, p = 0.0290`.

## Non-Destructive Output

Use `--candidate-output fixes.json` or `--format html --output ledger.html` to inspect candidate corrections while keeping `results.csv` completely untouched.
