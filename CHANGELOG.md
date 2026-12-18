# Changelog

## Unreleased

- When the adjustment method is inferred (no method named), a family whose reported values are reproduced by Bonferroni, Holm or Benjamini-Hochberg is now also checked for alpha decision flips. Rows that cross alpha after correction get the same STAT-ADJ-006 warning an explicit method gives; a family without a flip still passes. Added regression tests for inferred Holm and Bonferroni families, the alpha option, the strict `p < alpha` rule and the `adjust` command.

## 0.1.1

- Fixed false significance-flip warnings when a reported p-value bound does not settle the decision at the selected alpha. At alpha .05, `p < .05` implies significance, but `p <= .05` and `p < .10` do not.
- Kept numeric mismatch checks and failures for genuine decision flips. Added regression tests for strict and inclusive bounds, exact values, and the command-line example.

## 0.1.0

- Initial release.
