---
name: statsane
description: "Audit scientific tables, summary metrics, confidence intervals, GRIM/GRIMMER integer-scale means, and APA statistical test p-values before submission. Use when verifying results CSV/TSV/JSON tables, checking manuscript p-values for alpha decision flips, recalculating raw sample statistics non-destructively, or running /statsane."
---

# Stats Sanity (`/statsane`)

*Your p-value crossed 0.05 in the wrong direction, and those percentages do not add up to 100.*

Stats Sanity is a pure-Python statistical copy-editor that catches impossible percentages, subgroup sum drift, out-of-bounds metrics, inverted confidence intervals, GRIM/GRIMMER integer granularity violations, and recomputed `p`-value decision flips without altering your original data files.

## Short Command and Host Syntax

- **Terminal CLI**: `statsane --help` (or `python <skill-dir>/scripts/statsane.py --help`)
- **Antigravity**: `/statsane`
- **Claude**: `/stats-sanity:statsane`
- **ChatGPT / Codex**: Mention `Stats Sanity` or `$statsane` with your table or manuscript path

## Four-Stage Statistical Audit Workflow

### 1. Audit Results Tables (`audit`)
Run exact `Decimal` arithmetic, bounds, confidence interval ordering, quantile monotonicity, GRIM/GRIMMER, and `p`-value recomputation checks on any CSV, TSV, JSON, or experiment directory:

```shell
python <skill-dir>/scripts/statsane.py audit <target-path> --rules rules.json --verbose
python <skill-dir>/scripts/statsane.py audit <target-path> --raw-samples raw_folds.csv --format html --output ledger.html
```

Key flags: `--alpha 0.05`, `--tol 1e-4`, `--rounding {half-even,half-up}`, `--tails {two,one}`, `--fail-on-warn`, `--candidate-output fixes.json`.

### 2. Audit Manuscript Prose (`check-text`)
Scan Markdown, text drafts, or inline APA strings (`t(df) = val, p = ...`, `F(d1, d2) = val, p = ...`, `chi2(df, N=n) = val, p = ...`, `z = val, p = ...`):

```shell
python <skill-dir>/scripts/statsane.py check-text manuscript_stats.md --alpha 0.05
python <skill-dir>/scripts/statsane.py check-text --text "t(28) = 1.85, p = 0.042"
```

### 3. Standalone GRIM & P-Value Checks (`grim`, `recompute`)
Inspect suspicious integer-scale means/SDs or isolated test statistics directly:

```shell
python <skill-dir>/scripts/statsane.py grim --mean 3.33 --n 10 --sd 0.88
python <skill-dir>/scripts/statsane.py recompute --test t --stat 1.85 --df 28 --reported-p 0.042
```

### 4. Review Non-Destructive Candidate Fixes
Stats Sanity never overwrites user tables. Every discrepancy emits `PASS`, `FAIL`, `WARNING` (rounding edge), `UNKNOWN` (missing `df`/`n`/tails), or `NOT_RUN`, plus non-destructive candidate corrections in JSON, Markdown, or the offline dark-mode **Statistical Sanity Ledger** (`--format html`).

Consult `references/statistical-rules.md`, `references/grim-and-pvalues.md`, `references/worked-example.md`, and `assets/statsane.config.example.json` before customizing rules.

## Offline Demo

Try the bundled submission-eve fixture with zero setup:

```shell
python <skill-dir>/scripts/statsane.py demo --verbose
```
