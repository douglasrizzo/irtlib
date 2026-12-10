---
title: Should weighted_likelihood offer a standard error from the observed information?
kind: decision
status: needs-research
priority: 4
effort: S
blocked_by: []
raised_by: [observed information investigation on 2026-12-10]
---

# Should weighted_likelihood offer a standard error from the observed information?

## Problem

`maximum_likelihood` and `maximum_a_posteriori` take `se`, an `Information`, whose `"observed"`
uses the observed information $\mathcal{J} = -(\log L)''$ (ADR-0020). `weighted_likelihood` has
three formulas (`WleStandardError`), all built on the test information $I$: `"fisher"`,
$1/\sqrt{I}$; `"corrected"`, $1/\sqrt{I - F}$; and `"sandwich"`, $\sqrt{I}/|I - F|$, with $F$ the
derivative of Warm's term $J/(2I)$ (the Weighted Likelihood page; Magis, 2016, Section 3.1,
Equations 19 and 20). The observed analogue of `"corrected"` is $1/\sqrt{\mathcal{J} - F}$:
$\mathcal{J} - F$ is minus the derivative of Warm's modified score $\ell' + J/(2I)$. At the root
irtlib returns, where the score goes from positive to negative, that derivative is not positive, so
$\mathcal{J} - F \ge 0$ there. `"corrected"`, which can be negative on 3PL items, gives NaN on
some patterns.

## Evidence

On random 3PL and 4PL tests of 5, 10, 20 and 40 items, with slopes from 0.5 to 2.5, difficulties
from the standard normal distribution, guessing parameters from 0.1 to 0.3 and, on the 4PL, upper asymptotes from 0.9 to 1, twelve tests of each,
at the abilities $-2$ to 2. Every response pattern of 5 and 10 items was weighted by its
probability, and 3,000 patterns of 20 and 40 items were drawn. The scripts are not in the
repository (measured 2026-12-10):

| Ratio of the RMS standard error to the RMSE | `"fisher"` | `"corrected"` | `"sandwich"` | $1/\sqrt{\mathcal{J} - F}$ |
|---|---|---|---|---|
| 3PL, 5 items | 1.29 | 1.16 | 1.12 | 1.04 |
| 3PL, 40 items | 1.20 | 1.40 | 11.3 | 1.09 |
| 4PL, 5 items | 1.53 | 1.32 | 1.53 | 1.10 |
| 4PL, 40 items | 1.27 | 1.96 | 72.2 | 1.11 |

- **Calibration:** $1/\sqrt{\mathcal{J} - F}$ came closest to 1 at every length and model.
- **NaN:** it was never NaN. `"corrected"` was undefined on up to 1.2% of the probability.
- **Coverage on short tests:** its 95% intervals covered the ability 91% to 93% of the time on 5
  to 10 items, against 95% to 96% for `"fisher"`.
- **Long tests:** from 20 items on, all four covered 93.5% to 96%.
- **2PL:** $\mathcal{J} = I$, so it equals `"corrected"`.

## What irtlib and catsim have now

- `irtlib.ability.weighted_likelihood(..., se="fisher")` and `_modified_information`, which returns
  $I$ and $I - F$. The searches' second derivative (`_Examinee.derivatives`, `_Rows.derivatives` in
  `src/irtlib/_search.py`) gives $\mathcal{J}$.
- catsim's `WarmLikelihoodEstimator` passes no `se` (catsim's card
  `backlog/estimation/wle-standard-error.md` plans to pass it).

## Proposal

Find a source that uses the observed derivative of an M-estimator's estimating equation, the
empirical "bread", for the WLE or for M-estimators of ability. Magis (2016), on the shelf, has none:
its text never mentions the observed information (search of `papers/text/magis_2016/` for
"observed", 2026-12-10). Then decide:

- an `"observed"` member of `WleStandardError`; or
- no change, if no source supports it or the undercoverage on short tests rules it out.

## Open Questions

1. **The source:** whether any source uses the observed form for the WLE. Magis (2016) does not;
   the card assumes none until one is read.

## References

- Magis, D. (2016). Efficient standard error formulas of ability estimators with dichotomous item
  response models. *Psychometrika, 81*(1), 184-200. https://doi.org/10.1007/s11336-015-9443-3. Not
  openly available; on the paper shelf, as Online First (2015), with no printed pages.
