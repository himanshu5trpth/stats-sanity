# Changelog

## 0.1.1

- Fixed false significance-flip warnings when a reported p-value bound does not settle the decision at the selected alpha. At alpha .05, `p < .05` implies significance, but `p <= .05` and `p < .10` do not.
- Kept numeric mismatch checks and failures for genuine decision flips. Added regression tests for strict and inclusive bounds, exact values, and the command-line example.

## 0.1.0

- Initial release.
