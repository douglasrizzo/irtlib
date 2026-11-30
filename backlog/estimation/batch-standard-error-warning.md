---
title: Give a matrix's standard errors without the overflow warning a row alone does not raise
kind: fix
status: ready
priority: 3
effort: XS
blocked_by: []
raised_by: [review of the numerical domain PR on 2026-11-30]
---

# Give a matrix's standard errors without the overflow warning a row alone does not raise

## Problem

`irtlib.ability.maximum_likelihood` and `weighted_likelihood` warn `RuntimeWarning: overflow
encountered in divide` for a matrix of examinees when one estimate sits where the test information is
a subnormal float, above 0 and below the reciprocal of the largest float. The same examinee alone
gets the same standard error, $\infty$, with no warning. The ability estimators' page says a row gives
the same result alone as in a matrix, and ADR-0014 counts a warning at a value within the domain as a
bug. A caller who turns warnings into errors, as irtlib's test suite does, gets an error from the
matrix only.

## Evidence

Measured on 2026-11-30 on the numerical domain branch, and the same on `dev` at `3cb6b82`. The item
is `[38.22909834976266, 3.6434910802221747, 0.23818743069639164, 1.0]`, with `bounds=(-6, 6)`:

| Responses | Estimates | Standard errors | Warning |
|---|---|---|---|
| `[[1.0]]` | 6 | 1.0936e18 | none |
| `[[0.0]]` | -6 | $\infty$ | none |
| `[[1.0], [0.0]]` | 6, -6 | | `RuntimeWarning: overflow encountered in divide` |

At -6 the logit is about -368.7 and the information 2.8e-317, a subnormal float. For this item the
information falls below the reciprocal of the largest float at a logit of about -359; where it does
depends on the slope and the guessing parameter.

## What irtlib and catsim have now

- `src/irtlib/ability.py`: `_inverse_root_information`, which the matrix paths of maximum likelihood
  and of the WLE call, divides 1 by the information with `numpy.divide`, which warns when the
  quotient overflows.
- `src/irtlib/irt.py`: `var`, which a row alone reaches through `see`, divides Python floats, and
  `1 / 1e-310` is `inf` with no warning.
- catsim estimates one examinee per call, so it takes the path that does not warn.

## Proposal

1. **Quiet the overflow in the matrix path.** Divide inside `numpy.errstate(over="ignore")`, so the
   matrix gives $\infty$ with no warning, as a row alone does.
2. **Give the finite standard error in both paths.** Compute $1 / \sqrt{I}$ instead of
   $\sqrt{1 / I}$, finite for every positive information: about 1e155 for an information of 1e-310.
   It changes the standard errors a row alone reports, from $\infty$ to a finite number, where the
   information is subnormal.

Recommendation: option 1, which keeps every reported value and fixes only the warning.

## Tests

- The two rows above, as a matrix and alone, give the same estimates and standard errors with
  warnings as errors; today the matrix raises the `RuntimeWarning`.

## Open Questions

1. Should a standard error past the largest float be $\infty$, as today, or the finite $1/\sqrt{I}$
   of option 2? The card assumes $\infty$.
