---
title: Refuse items whose discrimination overflows the ability estimators
kind: fix
status: ready
priority: 3
effort: S
blocked_by: []
raised_by: [review of the WLE's root search PR on 2026-11-29]
---

# Refuse items whose discrimination overflows the ability estimators

## Problem

`irtlib.ability.weighted_likelihood` can raise `ValueError: The function value at x=… is NaN;
solver cannot continue.` for valid responses to finite items. That is SciPy's `brentq`'s error, and
it comes when one item's discrimination is above about 2.68e154. The docstring's Raises section does
not list it. The method page's first guarantee is an estimate within the bounds "whatever the
responses". The message names neither the examinee nor the item.

From a discrimination of about 1.34e154 up, the standard errors also go wrong, with no error:

- the WLE's are NaN, and maximum likelihood's are by 2.7e154; MAP's are infinite;
- NumPy warns of overflow, and the test suite turns those warnings into errors.

No calibration gives such a discrimination, but `ItemBank` accepts one, so a bank can carry it to
every estimator.

## Evidence

Measured on 2026-11-29 at `a097675`, with `a` the discrimination. An item's terms multiply powers
of `a` by the logistic's P·Q, which rounds to 0 away from the difficulty. Once the power of `a`
overflows, the product is ∞ × 0, NaN, where P·Q is 0, and ±∞ where it is not:

- `irt.information` computes `a**2` times P·Q. Above the square root of the largest float,
  1.341e154, `a**2` is ∞, and the information is NaN wherever P·Q is 0, such as one unit of
  ability from the difficulty.
- `irt.icc_derivatives` computes the second derivative as `a * first * (complement - logistic)`.
  At the difficulty it is 0 for `a` = 1.4e154 and NaN for 2.7e154, where `a * first` is ∞ and
  `complement - logistic` is 0.
- The log-likelihood's second derivative in `_search.py`, `slope * first * (rest * falling -
  rising)`, is -∞ at the difficulty from 2.7e154 up, with an overflow warning.
- `_WarmTerms.of` computes the item's term of J as `a * first * (falling - rising) * ratio`, of
  order `a**3`:
  - above twice the square root, 2.682e154, it is NaN at the difficulty, and so is the modified
    score;
  - with the difficulty at 0, at the ability 1/`a`, it is -9.09e307 for `a` = 1e103. For 1e120
    and for 1.3e154 it is -∞, with an overflow warning. The cube root of the largest float is
    5.644e102.

The WLE raises when Brent's method tries the difficulty itself. `tests/test_ability.py` builds that
case in `_nan_on_first_step`:

- the items are `[1, -0.4, 0, 1]`, `[1.3, 0.9, 0, 1]` and `[a, b, 0, 1]`, answered 1, 0, 1;
- `b` is 0.31155950639035457, `brentq`'s first step in the bracket [0.3, 0.4].

The examinee gets the same results alone as in a matrix:

| Discrimination `a` | WLE estimate | WLE standard error |
|---|---|---|
| 1.3e154 | 0.311728 | 1.3051 |
| 1.4e154 and 2.6e154 | 0.311728 | NaN |
| 2.7e154, 1e200 and 1e300 | `ValueError`: "The function value at x=0.31155950639035457 is NaN; solver cannot continue." | |

A second case has two examinees, answering `10` and `01` to `[a, 0, 0, 1]` and `[1, 0.5, 0, 1]`.
The WLE's estimates, -0.5986 and 1.5986, do not change with `a`. Nor do EAP's, 0.6158 and -0.5695,
with standard errors 0.4914 and 0.4689. Maximum likelihood and MAP give the same estimates as each
other, about 2/`a` from the difficulty, until the second derivative overflows:

| Discrimination `a` | ML and MAP estimates | ML standard errors | MAP | WLE |
|---|---|---|---|---|
| 5.6e102 | ±3.571e-103 | 5.511e-103 | 5.511e-103 | 2.3094 |
| 1.3e154 | ±1.538e-154 | 2.374e-154 | 2.374e-154 | 2.3094 |
| 1.4e154 | ±1.429e-154 | 0 | inf | NaN |
| 2.7e154, 1e160 and 1e300 | ±7.153e-07 | NaN | inf | NaN |

From 1.4e154 up, maximum likelihood, MAP and the WLE warn of overflow. EAP does not warn.

## What irtlib and catsim have now

- `src/irtlib/irt.py`: `information` multiplies `a**2` by the curve's terms, and `icc_derivatives`
  multiplies `a * first`.
- `src/irtlib/_search.py`:
  - `_Examinee.derivatives` and the matrix path's `derivatives` give the log-likelihood's
    derivatives;
  - `_WarmTerms.of` builds the terms of the modified score;
  - `_root` calls `scipy.optimize.brentq`, which raises at a NaN value;
  - the matrix path searches a row alone where a bracket's search fails, at a NaN score
    (`_of_row`) or out of iterations (`_SearchError`), so the row raises as it does alone.
- `src/irtlib/_responses.py`: `responses_and_items` checks the items' shape, not their values. The
  `estimation/non-finite-items` card proposes that it refuse parameters that are not finite.
- `src/irtlib/bank.py`: `_violations` refuses parameters that are not finite, and `a <= 0`, with no
  upper limit on `a`.
- `tests/test_ability.py`: `test_a_row_whose_root_search_meets_a_nan_score_raises_as_alone` and
  `test_rows_warn_and_raise_in_their_order` expect SciPy's error from an item of discrimination
  1e300.
- catsim passes the items of an `ItemBank`, so a bank with such a discrimination reaches it.

## Proposal

1. **Refuse the discriminations whose cube overflows**, above the cube root of the largest float,
   5.644e102, below which every product measured above is finite. The limit goes in two places:
   - in `responses_and_items`, beside the check for parameters that are not finite from
     `estimation/non-finite-items`, naming the rows;
   - in `ItemBank`'s rules, so that a bank and the estimators accept the same items.

   Every estimator then raises one documented `ValueError` before it searches. EAP's results do not
   change with `a` today, and it would refuse these items too.
2. **Order the products so that the factor that vanishes comes first.** The information becomes
   `(a * P * Q …) * a`, and the term of J multiplies `first` by `falling - rising` before the
   discriminations. At the points measured above, this gives:
   - an information of 0 away from the difficulty; at it, a finite one, or ∞ above 2.68e154, a
     standard error of 0;
   - a J of 0 at the difficulty.

   The second derivatives need the same treatment, and the -∞ of J near the difficulty remains, so
   a limit is still needed for the overflow warnings. It does change the response functions that
   every method uses, so the parity tests and the benchmarks need a rerun.
3. **Document the error.** The WLE raises its own `ValueError` naming the row and the ability, and
   its Raises section lists that error. The method page's first guarantee then holds only for
   discriminations below 2.68e154. The NaN standard errors remain.

Recommendation: option 1, in the same PR as `estimation/non-finite-items`, which adds the first
check of the items' values to `responses_and_items`. Each estimator's Raises section, and
`ItemBank`'s, names the limit.

Under option 1, no accepted item may make the modified score NaN. The PR then removes the NaN check
in `_of_row` and the test built on it, and rebuilds `test_rows_warn_and_raise_in_their_order` on a
row whose search runs out of iterations, which still searches alone.

## Tests

- Each of the four estimators, and `ItemBank`, refuses an item of discrimination 5.7e102 with a
  `ValueError` naming its row, and accepts 5.6e102, either side of the cube root of the largest
  float. The estimators do so for one examinee and for several.
- The same refusal for 1.4e154 and 2.7e154. Today, at 1.4e154, the WLE returns NaN standard errors
  and MAP infinite ones, and all three warn. From 2.7e154, the WLE raises SciPy's error and maximum
  likelihood's standard errors are NaN too.

## Open Questions

1. The limit could be the cube root of the largest float, or the square root, 1.341e154, where the
   NaNs and SciPy's error start. The square root accepts discriminations whose J overflows to -∞
   near a difficulty of 0, with a warning a user sees but no error. The card assumes the cube root.
