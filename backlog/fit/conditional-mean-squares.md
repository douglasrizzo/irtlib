---
title: Find the sources for conditional mean squares, which compare responses with their expectation given the score
kind: research
status: needs-research
priority: 4
effort: S
blocked_by: []
raised_by: [conditional maximum likelihood PR on 2026-11-27, maintainer on 2026-12-01]
---

# Find the sources for conditional mean squares, which compare responses with their expectation given the score

## Why this card exists

The conditional maximum likelihood PR (#30) left `irtlib.fit.mean_squares` refusing a calibration
without a grid. On 2026-12-01 the maintainer chose that the mean squares take the caller's abilities,
so a conditional calibration is scored at maximum likelihood or WLE estimates. eRm 1.0-10 scores one
at maximum likelihood estimates (`R/itemfit.ppar.R:6-10`; `R/person.parameter.eRm.R:104-149`).
Mean squares that need no abilities at all, as iarm computes them, wait for their sources.

## Problem

At the caller's abilities, the item mean squares of a conditional calibration still rest on ability
estimates:

- maximum likelihood leaves the zero and perfect scores out, with no finite estimate;
- the abilities come from the same responses as the residuals, which lowers the mean squares'
  expectation below 1 (Wright & Masters, 1982, p. 101;
  [discovery/mean-squares-eap.md](../discovery/mean-squares-eap.md)).

A conditional calibration integrates over no abilities, and fit statistics that need none would
match it.

## Evidence

- **iarm 0.4.3** computes its `out_infit` without ability estimates (source `R/Item-Fit.R:118-138,
  153`, read on 2026-11-28):
  - it compares each response with its expectation "under the conditional distribution of responses
    given the total score", from an eRm fit, "to avoid bias";
  - it cites Christensen, Kreiner and Mesbah (2013, pp. 86-90) and Kreiner and Christensen (2011),
    neither on the shelf.
- Those expectations are the probabilities $\pi_{ri}$ of a correct response given $r$ correct, which
  `irtlib.cml` already computes in its likelihood equations.
- Müller (2020), by iarm's author, is open (doi:10.1186/s40488-020-00108-7) and not on the shelf.

## What irtlib and catsim have now

- `irtlib.fit.mean_squares(calibration, responses, *, theta=None)` takes the caller's abilities, and
  without them refuses a calibration with no grid. An examinee whose ability is infinite or NaN is
  left out of every item's sums.
- `irtlib.cml` computes $\pi_{ri}$ for its likelihood equations.
- catsim has no mean squares.

## Proposal

Put the sources on the shelf and read them for the residuals against $\pi_{ri}$, their variance and
their standardization. Then write a technique card for conditional mean squares of a conditional
calibration, with no abilities, and bring the maintainer the choice of default.

## Tests

- The card's technique, once written, reproduces a published value or iarm's output on the same
  responses.

## References

- Christensen, K. B., Kreiner, S., & Mesbah, M. (Eds.). (2013). *Rasch models in health*. ISTE and
  Wiley. doi:10.1002/9781118574454. Not openly available.
- Kreiner, S., & Christensen, K. B. (2011). Exact evaluation of bias in Rasch model residuals.
  *Advances in Mathematics Research, 12*, 19-40, as iarm 0.4.3 cites it (`R/Item-Fit.R:138`). No
  DOI found.
- Müller, M. (2020). Item fit statistics for Rasch analysis: can we trust them? *Journal of
  Statistical Distributions and Applications, 7*, 5. doi:10.1186/s40488-020-00108-7. Open access.
- Wright, B. D., & Masters, G. N. (1982). *Rating scale analysis*. MESA Press. Open copy:
  https://www.rasch.org/BTD_RSA/pdf/Rating%20Scale%20Analysis.pdf
- eRm 1.0-10 and iarm 0.4.3, CRAN source packages. <https://cran.r-project.org/package=eRm>,
  <https://cran.r-project.org/package=iarm>
