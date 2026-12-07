<div align="center">

<img src="assets/logo.png" alt="Stats Sanity logo" width="220" />

# Stats Sanity

*Your p-value crossed 0.05 in the wrong direction, and those percentages do not add up to 100.*

[![MIT license](https://img.shields.io/badge/license-MIT-287c65)](LICENSE) [![Version 0.1.1](https://img.shields.io/badge/version-0.1.1-4268b2)](#status) [![Platforms](https://img.shields.io/badge/platforms-ChatGPT%20%7C%20Codex%20%7C%20Claude%20%7C%20Antigravity-6957a0)](#platform-packages) [![CI workflow](https://img.shields.io/badge/CI-unittest-3b82f6)](.github/workflows/ci.yml)

</div>

Stats Sanity audits scientific result tables, confidence intervals, integer-scale summaries, raw fold observations, and manuscript test strings before you submit or publish. You run `statsane` in the terminal or `/statsane` inside supported AI hosts.

## Why it matters and who benefits

A paper or experiment dashboard can look polished while hiding silent arithmetic drift. A percentage column disagrees with its own numerator and denominator, a confidence interval prints upside down, a Likert mean violates integer granularity, or a `t`-test `p`-value flips across `alpha = 0.05` after copy-pasting from draft notes. Stats Sanity catches those errors mechanically with exact `Decimal` math and pure-Python statistical distributions, and writes candidate fixes to a separate report without modifying your original CSV files.

- **Researchers and lab teams** catch GRIM/GRIMMER violations, `p`-value decision flips, and subgroup sum errors before peer review or preprint upload.
- **Developers and ML engineers** gate experiment summary exports in CI so broken metrics, inverted bounds, or stale averages fail the build before reaching a benchmark table.
- **Students and thesis authors** verify APA strings (`t`, `F`, `chi2`, `z`) and raw fold summaries (`mean`, `SD`, `SE`, `IQR`, `95% t-CI`) with zero external dependencies.
- **Journal copy-editors and readers** inspect a single offline dark-mode HTML **Statistical Sanity Ledger** showing row-level cards, recomputed `p`-values, and candidate corrections.

## How it works

![Quick overview of the Stats Sanity five-stage statistical audit workflow](assets/overview.png)

## See it run

![Stats Sanity terminal and Statistical Sanity Ledger walkthrough](assets/demo.gif)

[Read the original v0.1.0 demo transcript](assets/demo-transcript.txt)

## Platform packages

| Platform | Skill location | Invocation |
| --- | --- | --- |
| Claude | `skills/statsane/SKILL.md` with `.claude-plugin/plugin.json` | `/stats-sanity:statsane` where plugin skills are supported |
| Antigravity | `skills/statsane/SKILL.md` with `plugin.json` | `/statsane` where skill slash commands are supported |
| ChatGPT / Codex | `skills/stats-sanity/SKILL.md` with `plugin.json` | Mention `Stats Sanity` or `$statsane` with your target path |
| GitHub / CLI | `stats-sanity/SKILL.md` with runtime, launchers, and tests | Run `statsane --help` locally or load the skill in a compatible host |

All Python scripts, reference guides, config templates, and test fixtures ship inside this repository. The core runtime requires Python 3.10 or newer and zero third-party packages. When `scipy`, `pydantic`, or `PyYAML` are installed, Stats Sanity enables optional cross-checks and adapters automatically.

## Install from GitHub or direct download

One repository works for **Claude**, **Antigravity**, **ChatGPT / Codex**, and local CLI execution.

```shell
# Claude (run inside Claude)
/plugin marketplace add himanshu5trpth/stats-sanity
/plugin install stats-sanity@stats-sanity-marketplace

# Antigravity (Windows PowerShell)
git clone https://github.com/himanshu5trpth/stats-sanity.git "$HOME\.gemini\config\plugins\stats-sanity"

# Antigravity (macOS / Linux)
git clone https://github.com/himanshu5trpth/stats-sanity.git ~/.gemini/config/plugins/stats-sanity

# ChatGPT / Codex (Windows PowerShell)
git clone https://github.com/himanshu5trpth/stats-sanity.git "$HOME\.codex\skills\stats-sanity"

# Local CLI install via pip
git clone https://github.com/himanshu5trpth/stats-sanity.git
cd stats-sanity
python -m pip install .
statsane --help

# Direct ZIP download
curl -L -o stats-sanity.zip https://github.com/himanshu5trpth/stats-sanity/archive/refs/heads/main.zip
```

After extracting the ZIP archive, run `python stats-sanity/scripts/statsane.py --help` or add the folder to `PATH` to invoke `statsane.cmd` on Windows and `sh ./statsane` on macOS or Linux.

## Quick start

Run the bundled offline demo first to inspect a full audit on `examples/submission-eve-results/`.

```shell
statsane --version
statsane doctor
statsane demo --verbose
statsane audit examples/submission-eve-results/clean_results.csv --rules examples/submission-eve-results/rules.json
statsane audit examples/submission-eve-results/results.csv --rules examples/submission-eve-results/rules.json --raw-samples examples/submission-eve-results/raw_folds.csv --format html --output ledger.html
statsane check-text examples/submission-eve-results/manuscript_stats.md
statsane grim --mean 3.33 --n 10 --sd 0.88
statsane recompute --test t --stat 1.85 --df 28 --reported-p 0.042
```

## Detailed workflow

![Full component architecture showing loaders, Decimal rules, pure-Python CDFs, sample recalculator, and offline HTML ledger](assets/architecture.png)

1. **Load tables, rules, samples, and prose (`schema_loader.py`).** Stats Sanity reads CSV, TSV, and JSON tables while keeping raw decimal strings intact so trailing zeros never disappear during rounding checks. It loads JSON or YAML rule specs (using a built-in pure-Python YAML subset parser or `PyYAML`), reads long-format or wide-format raw sample CSVs, and extracts APA test strings (`t`, `F`, `chi2`, `z`) from Markdown or plain text.
2. **Audit exact arithmetic and granularity (`arithmetic_rules.py`).** Using `decimal.Decimal` under configurable `--rounding` (`half-even` or `half-up`) and `--tol`, the engine verifies numerator-denominator percentages (`k / n * 100`), subgroup sums, bounded metric ranges (`[0, 1]` or `[0, 100]`, non-negative dispersion), confidence interval ordering (`ci_low <= estimate <= ci_high`) plus `SE` half-width consistency, quantile ordering (`min <= q25 <= median <= q75 <= max`), and GRIM/GRIMMER integer granularity.
3. **Recompute exact `p`-values in pure Python (`stat_recompute.py`).** High-precision incomplete beta (`betainc` via modified Lentz continued fractions), regularized upper incomplete gamma (`gammaincc`), and normal `math.erfc` functions recompute 1-tailed and 2-tailed `p`-values for `z`, `t`, `F`, and `chi2` tests without requiring `scipy`. When `scipy` is installed, results are cross-checked against `scipy.stats`. Every check flags both numeric errors and **alpha-threshold decision flips** where `p < alpha` reverses.
4. **Recalculate raw samples and export the ledger (`sample_recalc.py`, `reporters.py`).** When raw observations are supplied, Stats Sanity computes `mean`, sample `SD`, `SE`, `median`, `IQR`, and `95% t-CI`, highlights drift from summary tables, and writes candidate fixes to a separate file or offline dark-mode HTML **Statistical Sanity Ledger** without touching your original data files.

## Commands and options

| Command | Purpose |
| --- | --- |
| `statsane audit TARGET` | Audit a CSV/TSV/JSON table or experiment folder |
| `statsane check-text SOURCE` | Audit APA test strings in a Markdown/text file or `--text` string |
| `statsane grim` | Run GRIM and optional GRIMMER SD checks on integer-scale means |
| `statsane recompute` | Recompute 1-tailed or 2-tailed `p`-values for `z`, `t`, `F`, or `chi2` |
| `statsane demo` | Run an offline showcase against `examples/submission-eve-results/` |
| `statsane install-host HOST` | Copy the portable `/statsane` skill into `claude`, `antigravity`, `codex`, or `cursor` |
| `statsane doctor` | Inspect Python runtime, optional adapters, and demo fixture status |

Supported options: `--rules`, `--raw-samples`, `--alpha`, `--tol`, `--rounding {half-even,half-up}`, `--tails {two,one}`, `--fail-on-warn`, `--config`, `--output`, `--candidate-output`, `--format {terminal,json,markdown,html}`, `--verbose`, `--quiet`, `--dry-run`, `--help`, and `--version`.

## Status taxonomy

- **`PASS`**: Value matches exact arithmetic, ordering, GRIM/GRIMMER parity, or recomputed `p`-value within tolerance.
- **`FAIL`**: Mathematical impossibility, inverted CI, GRIM/GRIMMER failure, or wrong/`alpha`-flipping `p`-value (exits `1`).
- **`WARNING`**: Rounding knife-edge (for example, valid under `half-up` when `half-even` is active) or exact `p = 0.000` (exits `1` only with `--fail-on-warn`).
- **`UNKNOWN`**: Required input such as `df`, `df1`/`df2`, or `n` is missing (`NA`), preventing silent guessing.
- **`NOT_RUN`**: Check did not apply to that row (such as GRIMMER when `sd` is omitted).

## Status

Version 0.1.1 runs with zero third-party dependencies on Python 3.10 and newer and includes a `unittest` suite in `tests/test_statsane.py` plus a GitHub Actions workflow in `.github/workflows/ci.yml`.

## What's new in 0.1.1

A reported bound like `p < .10` no longer triggers a false significance flip at `alpha = .05`. Stats Sanity still checks whether the recomputed p-value satisfies the reported bound and flags real decision flips.

[Full changelog](CHANGELOG.md)

## License

MIT. Copyright (c) 2026 Himanshu Tripathi.
