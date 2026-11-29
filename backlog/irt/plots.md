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
- The calibration diagnostics `parameter_recovery`, `item_estimates_ci`, `estimator_bias` and
  `convergence`.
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

### Calibration diagnostics

| Plot | What it draws | catsim | Needs | Sources |
|---|---|---|---|---|
| MCMC trace (`mcmc_trace`) | The draws of one item parameter from three chains with dispersed starting values. |  | a Markov chain Monte Carlo calibration (card estimation/bayesian-mcmc) | Kim & Bolt 2007, p. 43, Fig. 2; p. 45, Fig. 3; sirt 4.2-133, plot.mcmc.sirt |

## Tests

- Each plot draws what its sources draw, checked on closed forms or hand-worked cases.
- `uv run pytest -q`, the strict docs build and pre-commit pass.

## References

Every location above was read on the shelf on 2026-11-28.

- Kim, J.-S., & Bolt, D. M. (2007). Estimating item response theory models using Markov chain Monte Carlo methods. Educational Measurement: Issues and Practice, 26(4), 38-51. doi:10.1111/j.1745-3992.2007.00107.x
- R packages, read on the shelf as their manuals and help pages: mirt 1.48 (CRAN reference manual of 2026-10-06), sirt 4.2-133.
