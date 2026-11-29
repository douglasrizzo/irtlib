---
title: Draw the item response plots the maintainer chose
kind: feature
status: ready
priority: 3
effort: L
blocked_by: []
raised_by: [maintainer on 2026-11-28 after the plot catalogue]
---

# Draw the item response plots the maintainer chose

## Problem

On 2026-11-28 the maintainer chose to draw in `irtlib.plot` every plot of the catalogue below
(ADR-0011): the item response plots of the literature and of the R packages on the shelf, for the
unidimensional dichotomous 1PL to 4PL. The plots irtlib draws are listed below; the plots in the
tables remain. catsim deletes its copy of a plot once irtlib has it.

## What irtlib and catsim have now

- `irtlib.plot.item_curve`, with the calling conventions of ADR-0011. Called once per curve with
  one `theta`, it draws the curves of several items, or an item's generating and calibrated curves,
  on one range.
- `irtlib.plot.bank_information` (with each item's peak and the information over an interval),
  `standard_error`, `expected_score`, `reliability` and `relative_efficiency`: the test functions.
- `irtlib.plot.item_person_map`, `likelihood` (of one examinee's responses), `ability_histogram`,
  `prior_posterior`, `population_posterior` and `precision`: the examinees on the scale.
- The fit plots `empirical_icc`, `sx2_item`, `pathway_map`, `invariance`, `person_profile` and
  `person_fit_map`.
- `irtlib.plot.number_correct_histogram` (with the counts a model expects), `item_statistics` and
  `rest_score_curve` (with a kernel smooth): the screening of the responses; and
  `number_correct_conversion`, the EAP by number correct.
- The calibration diagnostics `parameter_recovery`, `item_estimates_ci`, `estimator_bias`,
  `convergence` and `mcmc_trace`.
- catsim's `catsim.plot` draws `bank_information`, `expected_score`, `item_person_map` and
  `likelihood` (of a CAT session), which irtlib has.
- A plot whose "Needs" column is filled waits for that quantity in irtlib's results.

## Proposal

One pull request per family, each plot with a figure in its docstring and tests on closed forms or
hand-worked cases. A PR that draws a plot deletes its row; the last one deletes the card.

### Item curves

| Plot | What it draws | catsim | Needs | Sources |
|---|---|---|---|---|
| Characteristic curve with a confidence envelope (`item_envelope`) | An item's estimated curve with a 95% band from the uncertainty of its parameter estimates. |  |  | mirt 1.48 manual, p. 94, itemplot CE, CEalpha, CEdraws |

## Tests

- Each plot draws what its sources draw, checked on closed forms or hand-worked cases.
- `uv run pytest -q`, the strict docs build and pre-commit pass.

## References

Every location above was read on the shelf on 2026-11-28.

- R packages, read on the shelf as their manuals and help pages: mirt 1.48 (CRAN reference manual of 2026-10-06).
