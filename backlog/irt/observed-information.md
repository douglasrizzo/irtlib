---
title: Investigate an observed information function
kind: research
status: ready
priority: 3
effort: S
blocked_by: []
raised_by: [catsim MEI review on 2026-12-03]
---

# Investigate an observed information function

## Problem

van der Linden's Bayesian item selection criteria score items by observed information: the negative
second derivative of the log-likelihood of the responses given, at an ability (van der Linden, 1998,
p. 205, Equation 10). His maximum posterior-weighted information criterion (p. 205, Equation 12) and
his maximum expected information criterion (p. 206, Equation 14) use it. irtlib computes only Fisher
information, so catsim's `MPWISelector` and `MEISelector` use Fisher information instead, a departure
their pages state.

The two measures are equal under the two-parameter logistic model, and so under the one-parameter
model: its log-likelihood's second derivative does not depend on the responses (van der Linden, 1998,
p. 205, Equation 11). With guessing or slipping they differ. van der Linden and Pashley (2000, p. 15)
note that the distinction "makes practical sense only for the 3PL model", and call observed
information "a more Bayesian choice". catR's `MEI` uses observed information by default (Magis &
Raîche, 2012, p. 17).

This card finds out whether irtlib should offer observed information, in what form, and what its
callers would gain, before anyone writes it.

## Evidence

Observed information of one item for a correct and an incorrect response, from the definition under
Proposal, at three hand-worked points:

| Item $[a, b, c, d]$ | $\theta$ | Correct | Incorrect | Fisher |
|---|---|---|---|---|
| $[1.5, 0.5, 0, 1]$ | 0 | 0.490264 | 0.490264 | 0.490264 |
| $[1, 0, 0.2, 1]$ | −3 | −0.114414 | 0.045177 | 0.007204 |
| $[1, 0, 0, 0.9]$ | 3 | 0.045177 | −0.176729 | 0.013514 |

A central finite difference of the item's log-likelihood, with a step of $10^{-4}$, gives the same
values to six decimals. With guessing, a correct response far below the difficulty has negative
observed information, because the log-likelihood curves upward there; slipping does the same to an
incorrect response far above it. A test's sum can therefore be negative, which a criterion that
maximizes information, or a standard error taken from its reciprocal, has to handle.

## What irtlib and catsim have now

- irtlib: `irt.information`, `irt.total_information` and `ItemBank.total_information` return Fisher
  information. `irt.icc_derivatives` returns the first and second derivatives of the characteristic
  curve. The ability searches in `src/irtlib/_search.py` already compute the log-likelihood's second
  derivative at an ability, for Newton's step (`_Examinee.derivatives` and `_Rows.derivatives`), in a
  form that stays finite where $P$ or $1 - P$ underflows. No public function returns it.
- catsim, at commit e3cf0ee9: `MPWISelector` (`src/catsim/selection/weighted_info.py`) and
  `MEISelector` (`src/catsim/selection/expected_info.py`) use Fisher information, through
  `irt.information` and `ItemBank.total_information`.

## Proposal

Investigate the points below, then write a feature card from the findings or delete this one.

1. **The definition.** Differentiating the log-likelihood of response $u$ to item $i$ twice gives
   its observed information,

   $$
   J_i(\theta; u)
   = u\,\frac{P_i'^2 - P_i P_i''}{P_i^2}
   + (1 - u)\,\frac{P_i''(1 - P_i) + P_i'^2}{(1 - P_i)^2},
   $$

   with $P_i'$ and $P_i''$ the derivatives of the characteristic curve. Its expectation over the
   response, with $\Pr(u = 1) = P_i$, is Fisher's $P_i'^2 / (P_i(1 - P_i))$. catR 3.17's `OIi`
   computes the same quantity for the four-parameter logistic model, in another arrangement of the
   same terms (catR manual, pp. 68–69; `R/OIi.R`, lines 1–9), and its manual states the equality
   with Fisher information under the two-parameter model, citing van der Linden (1998). No journal
   article or book on the shelf writes the per-item formula: add a row to
   `discovery/sources-wanted.md` if the function is written.
2. **The form.** A per-item function beside `irt.information`, such as
   `irt.observed_information(theta, responses, items)`, with the responses broadcast as
   `irt.log_likelihood` takes them, or only a test-level sum. The card assumes the per-item function,
   from which a caller sums a test.
3. **Negative values.** Return them as the definition gives them (assumed), or clip them at 0, or
   raise. Callers decide what a negative value means for them.
4. **One implementation.** The searches' private derivatives and the new function should share one
   formula, in its stable form.
5. **Who would use it.** catsim's MEI and MPWI selectors, as an option or by default, which is
   catsim's decision, and possibly standard errors from observed information. Each use is its own
   card.

## Tests

- Under the two-parameter logistic model, the function equals `irt.information` for either response,
  $a^2 P (1 - P)$: the table's first row.
- For any four-parameter item, its expectation over the response, with $\Pr(u = 1) = P$, equals
  `irt.information` (the identity under Proposal).
- The table's three rows, which central finite differences reproduce, and catR 3.17's `OIi` at the
  same points.
- It stays finite at abilities far from the difficulty, where $P$ or $1 - P$ underflows.

## Open Questions

1. **The name:** `observed_information` (assumed). irtlib names functions by what they compute.
2. **Standard errors:** whether the ability estimators should offer standard errors from observed
   information. The card leaves them out unless the investigation finds a source that uses them.

## References

- Magis, D., Raîche, G., & Barrada, J. R. catR: Generation of IRT response patterns under
  computerized adaptive testing, version 3.17. CRAN reference manual and source package.
  https://CRAN.R-project.org/package=catR.
- Magis, D., & Raîche, G. (2012). Random generation of response patterns under computerized adaptive
  testing with the R package catR. *Journal of Statistical Software*, 48(8), 1–31.
  https://doi.org/10.18637/jss.v048.i08. Open access.
- van der Linden, W. J. (1998). Bayesian item selection criteria for adaptive testing.
  *Psychometrika*, 63(2), 201–216. https://doi.org/10.1007/BF02294775. Not openly available; the
  research report of the same title (van der Linden, 1996, https://files.eric.ed.gov/fulltext/ED424235.pdf)
  describes the criteria.
- van der Linden, W. J., & Pashley, P. J. (2000). Item selection and ability estimation in adaptive
  testing. In W. J. van der Linden & C. A. W. Glas (Eds.), *Computerized adaptive testing: Theory
  and practice* (pp. 1–25). Kluwer. https://doi.org/10.1007/0-306-47531-6_1. Not openly available;
  the research report van der Linden (1996) describes the same criteria.
