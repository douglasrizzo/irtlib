---
title: Compute the conditional mean squares of a Rasch calibration, which compare each response with its expectation given the score
kind: technique
status: ready
priority: 3
effort: M
blocked_by: []
raised_by: [conditional maximum likelihood PR on 2026-11-27, maintainer on 2026-12-01, maintainer on 2026-12-02]
---

# Compute the conditional mean squares of a Rasch calibration, which compare each response with its expectation given the score

## Problem

`irtlib.fit.mean_squares` compares each response with its probability at an ability estimated from
the same responses. That lowers the mean squares' expectation below the 1 their tests assume, by an
amount that depends on the test's length and on the estimator, so that a researcher reading an
outfit of 0.85 cannot tell good fit from this lowering (Evidence). Under the Rasch model the number
correct is sufficient for the ability, and the probability of a correct response given the number
correct needs no ability at all (Christensen & Kreiner, 2013, p. 89). Mean squares built on it have
expectation 1 under the model (p. 86), as Müller's simulations of 10 to 20 items confirm (2020, p. 8,
Table 3), and they suit a calibration by conditional maximum likelihood, which estimates no
abilities.

## Evidence

- **The lowering at estimated abilities.** Wright and Masters (1982, p. 101) give the factor
  $(M - 1)(N - 1)/(MN)$ for their estimates and have "not mastered the statistical details of these
  effects well enough to provide useful corrections", though they find fit statistics computed from
  estimates "entirely satisfactory" in practice. Wright and Stone (1979, p. 79) divide the item's sum
  of squared standardized residuals by $N - 1$, not $N$. Christensen and Kreiner (2013, p. 88) know of
  "no published results about the degree to which the differences between person parameter
  estimates influence the error and the bias" of the expected responses.
- **Müller's measurement** (2020, p. 8, Table 3): on Rasch data with 10, 15 and 20 items of
  difficulties equally spaced on $[-2, 2]$, abilities $N(0, 1)$, items by conditional maximum
  likelihood and abilities by weighted likelihood (p. 4), the mean outfit is 0.91, 0.94 or 0.95, and
  0.96, and the mean infit 0.94, 0.96 and 0.97, at every sample size from 150 to 10,000; the
  conditional ones are 1.00 throughout. With the cube-root standardization, the unconditional
  statistics reject a fitting item far more often than 5% as the sample grows, 93% to 98% of the
  time for the outfit of 10 items and 10,000 examinees, while the conditional ones reject 0% to 7%
  of the time (Table 3).
- **irtlib's measurements.**
  - At EAP abilities on the calibration's grid, the default (measured 2026-11-27, 10 replications,
    difficulties on $[-2, 2]$, slope 1, abilities $N(0, 1)$, calibrated as a 1PL):

    | Items | Examinees | Outfit | Infit | $(M - 1)/M$ |
    |---|---|---|---|---|
    | 20 | 2,000 | 0.893 | 0.939 | 0.950 |
    | 30 | 2,000 | 0.921 | 0.956 | 0.967 |
    | 40 | 2,000 | 0.939 | 0.965 | 0.975 |
    | 20 | 5,000 | 0.892 | 0.938 | 0.950 |

    With 40 items, the standardized infit averaged −1.58 (standard deviation 0.99) and the
    standardized outfit −1.74 (0.98), against the 0 and 1 of Wright and Masters' Table 5.4a
    (1982, p. 100).
  - On LSAT6 and LSAT7, five items each, the outfit is 0.71 to 0.83 under both irtlib and mirt 1.48
    (`tests/parity/mirt/item_fit.json`, the `mean_squares` cases), the only measurement on real
    data.
  - On Müller's design, items by `irtlib.cml`, 2,000 examinees, 5 replications (measured
    2026-12-02):

    | Items | WLE, all examinees | WLE, extreme scores left out | Maximum likelihood |
    |---|---|---|---|
    | 10 | 0.872, 0.917 | 0.888, 0.921 | 0.919, 0.937 |
    | 15 | 0.916, 0.950 | 0.922, 0.950 | 0.944, 0.962 |
    | 20 | 0.939, 0.962 | 0.943, 0.962 | 0.960, 0.971 |

    (mean outfit, mean infit). irtlib's maximum likelihood values are within 0.01 of Müller's
    weighted likelihood ones, and irtlib's weighted likelihood values up to 0.04 below them; Müller
    does not say how his abilities treat the extreme scores, and the difference is not explained.
- **Other packages** (sources read on 2026-11-28):
  - mirt 1.48's own example notes that maximum likelihood abilities agree better with eRm
    (`R/itemfit.R:198-199`);
  - TAM 4.3-25 evaluates the residuals at "the individual posterior" (`man/msq.itemfit.Rd`,
    `msq.itemfit`), by simulation from it (`tam.fit`), or at weighted likelihood estimates
    (`msq.itemfitWLE`, `R/msq.itemfitWLE.R:1-24`);
  - eRm 1.0-10 evaluates them at maximum likelihood estimates, leaving out the extreme scores
    (`R/itemfit.ppar.R:6-10, 21-28`);
  - iarm 0.4.3 at the conditional probabilities given the score, "to avoid bias"
    (`R/Item-Fit.R:118-138, 153`).

## What irtlib and catsim have now

- `irtlib.fit.mean_squares(calibration, responses, *, theta=None)` evaluates the outfit and infit at
  the abilities passed in, by default the EAP estimates on the calibration's grid, standardized by
  Wright and Masters' cube root; a calibration with no grid needs the abilities. `MeanSquares` holds
  `outfit`, `outfit_t`, `infit` and `infit_t`; `irtlib.plot.pathway_map` and the command line's
  `irtlib fit mean-squares` take it.
- `irtlib.cml` computes the probability of a correct response to each item given each number
  correct, inside `_derivatives`, from the elementary symmetric functions of
  `_log_symmetric_functions`.
- catsim has no mean squares.

## Proposal

Add `irtlib.fit.conditional_mean_squares(calibration, responses)`, which returns a `MeanSquares`
whose outfit and infit are the conditional ones and whose standardized values are
$(\text{mean square} - 1)/\text{SD}$, so that `pathway_map` and the printed table take it as they
take the mean squares at abilities; the docstring of `MeanSquares` describes both standardizations.
It takes any calibration of the 1PL, with or without a grid, and no abilities.

The conditional mean squares get a method page of their own, which states the lowering at
estimated abilities with Müller's values and irtlib's measurement at EAP abilities. irtlib
documents that lowering and offers the conditional mean squares, which have none, under the Rasch
model; no source on the shelf gives a correction for the 2PL to 4PL, whose number correct is not
sufficient.

## Tests

- **Brute force.** On four items, the probability of a correct response to each item given each
  number correct equals the sum of $\prod_j \varepsilon_j^{x_j}$ over the response patterns with that
  number correct and the item correct, over the same sum for every pattern with that number correct.
- **Hand-worked.** Two items of difficulty 0 and $\ln 3$: the one number correct that is not extreme,
  1, gives the probabilities $.75$ and $.25$; four examinees answering $(1, 0)$, $(1, 0)$, $(0, 1)$
  and $(1, 1)$ give the outfit and infit of each item by hand, the last examinee left out.
- **Closed form.** A response of probability $.1$ has $\operatorname{VAR}(Z^2) = 7.111$, the 7.1 of
  Christensen and Kreiner (2013, p. 87).
- **Published values.** On Müller's design with 10 and 20 items, the conditional outfit and infit
  average 1.00 over the items and the data sets, against 0.91 and 0.96 for the outfit at weighted
  likelihood abilities (Müller, 2020, p. 8, Table 3), and reject a fitting item at the 5% level at
  most 7% of the time, the largest conditional rate of Table 3. Christensen and Kreiner's outfit of 1.237 with a standard deviation
  of 0.107 has a $p$-value of .027 (2013, p. 90, Table 5.1).
- **Guarantees.** Each guarantee below has its test.

## Open Questions

1. **Bootstrap $p$-values.** Müller finds the asymptotic standard deviations too large, so the
   standardized values too small (2020, pp. 8, 10), and recommends parametric bootstrap for the
   conditional outfit (p. 1). The card assumes the asymptotic standard deviations of Christensen and
   Kreiner, which need no draws; a bootstrap, with its `rng` (ADR-0005), would be a later card.
2. **The command line.** The card assumes no option of `irtlib fit mean-squares` for the
   conditional mean squares until the maintainer asks for one.

% -----------------------------------------------------------------------------------------------------

**Module:** `irtlib.fit.conditional_mean_squares` (planned)
**Reference:** Christensen & Kreiner (2013); Müller (2020)
**Last validated:** 2026-12-02, against Christensen and Kreiner (2013, pp. 85-90), Müller (2020,
pp. 1-12) and Wright and Masters (1982, pp. 38, 97-101), and iarm 0.4.3's source.
**Implementation guidance:** written against ADR-0006 to ADR-0008 on 2026-12-02.

## Motivation

The mean squares compare each response with its expectation, which is unknown and must be
estimated. Plugging in estimates of the abilities biases the residuals, and with them the outfit
and infit (Müller, 2020, p. 4; Christensen & Kreiner, 2013, p. 88). Under the Rasch model the
expectation of a response given the examinee's number correct depends on the items alone, so "we do
not have to be concerned about how person parameters are estimated" (Christensen & Kreiner, 2013,
p. 89). The conditional mean squares built on it have expectation 1 on data that fit the model
(p. 86), as Müller's simulations of 10 to 20 items confirm (2020, p. 8, Table 3), and Müller
concludes that "conditional residuals should be used" (p. 1). They apply to the Rasch model only; for the 2PL to 4PL, S-X² groups
the examinees by their number correct instead.

## Definition

For $M$ Rasch items of parameters $\beta_i$, write $\varepsilon_i = \exp(-\beta_i)$ and $\gamma_r$ for
the elementary symmetric function of order $r$ of the $\varepsilon_i$. An examinee with $r$ correct
responses answers item $i$ correctly with probability

$$
\pi_{ri} = P(X_{vi} = 1 \mid R_v = r) = \frac{\varepsilon_i \, \gamma_{r-1}(\varepsilon^{(i)})}{\gamma_r(\varepsilon)},
$$

with $\varepsilon^{(i)}$ those of every item but $i$ (Müller, 2020, p. 4, Equation 7, written here in
the $\varepsilon_i$;
Christensen & Kreiner, 2013, p. 89, Equation 5.13, for polytomous items). The probability depends on
the number correct, not on an estimate of the ability (p. 89). The residual of a response, its
variance and its standardized value are

$$
R_{vi} = X_{vi} - \pi_{r_v i}, \quad W_{ri} = \pi_{ri}(1 - \pi_{ri}), \quad Z_{vi} = R_{vi} / W_{r_v i}^{1/2}
$$

(Christensen & Kreiner, 2013, p. 86, Equations 5.6-5.7). Over the $n$ examinees whose number correct
is neither 0 nor $M$, who carry no information on the items' fit (p. 85), $n_r$ of them with $r$
correct, the outfit and infit of item $i$ are

$$
\text{OUTFIT}_i = \frac{1}{n} \sum_v Z_{vi}^2 = \sum_{r=1}^{M-1} \frac{n_r}{n} V_{ri}, \quad
\text{INFIT}_i = \frac{\sum_v R_{vi}^2}{\sum_v W_{r_v i}}
$$

with $V_{ri}$ the mean of $Z_{vi}^2$ over the examinees with $r$ correct (pp. 86, 89-90,
Equations 5.8, 5.9 and 5.14). Both have expectation 1 under the model (p. 86). The $Z_{vi}^2$ of the
examinees with $r$ correct are identically distributed, so the outfit is asymptotically normal, with
variance

$$
\operatorname{VAR}(\text{OUTFIT}_i) = \sum_{r=1}^{M-1} \left(\frac{n_r}{n}\right)^2 \frac{\operatorname{VAR}(Z^2 \mid r)}{n_r},
\quad
\operatorname{VAR}(Z^2 \mid r) = \frac{(1 - \pi_{ri})^2}{\pi_{ri}} + \frac{\pi_{ri}^2}{1 - \pi_{ri}} - 1
$$

(p. 90, Equation 5.15). The second expression is the variance of $Z^2$, which is
$(1 - \pi)/\pi$ with probability $\pi$ and $\pi/(1 - \pi)$ otherwise, as in Christensen and
Kreiner's example: at $\pi = .1$, $Z^2$ is 0.1111 or 9 and its variance 7.1 (p. 87). It equals
$C_{ri}/W_{ri}^2 - 1$, with $C_{ri} = W_{ri}(\pi_{ri}^3 + (1 - \pi_{ri})^3)$ the kurtosis of Wright and
Masters (1982, p. 98, Equation 5.4.4).

Christensen and Kreiner say the infit's distribution "can be derived in the same way" (2013, p. 90)
and print no formula. irtlib derives it so: given the numbers correct, the infit's denominator is
fixed, and the $R_{vi}^2$ of the examinees with $r$ correct are identically distributed with mean
$W_{ri}$ and variance $C_{ri} - W_{ri}^2$, so that

$$
\operatorname{VAR}(\text{INFIT}_i) = \frac{\sum_r n_r (C_{ri} - W_{ri}^2)}{\left(\sum_r n_r W_{ri}\right)^2},
$$

Wright and Masters' $q_i^2$ (1982, p. 101, Equation 5.4.8) at the conditional probabilities. Each
mean square is standardized to $(\text{mean square} - 1) / \operatorname{VAR}^{1/2}$ and compared with
the standard normal distribution, two-sided: Christensen and Kreiner's outfit of 1.237 with a
standard deviation of 0.107 has the $p$-value .027 of their Table 5.1 (2013, p. 90), and Müller uses
no cube root for the conditional statistics, which it did not improve (2020, p. 6).

## Implementation

**The model.** The number correct is sufficient for the ability under the Rasch model only
(Christensen & Kreiner, 2013, p. 89), so the conditional mean squares take a calibration of the
1PL: every item with the same slope $a$, $c = 0$ and $d = 1$, whose Rasch parameters are
$\beta_i = a b_i$ (Wright & Masters, 1982, p. 38, Equation 3.1.1). Any likelihood serves, marginal,
conditional or joint, since no ability and no grid is used.

**Extreme scores and missing responses.** The examinees with no or every response correct are left
out of every count (Christensen & Kreiner, 2013, p. 85). The sums run over complete responses, as in
both sources; a missing response is refused, as for the mean squares at abilities
(ADR-0006).

**The probabilities.** irtlib computes $\pi_{ri}$ from the logarithms of the elementary symmetric
functions, by the summation algorithm `irtlib.cml` uses, so that long tests do not overflow.

**Departures.** The infit's variance is irtlib's derivation above, since Christensen and Kreiner print
none. Müller finds the asymptotic standard deviations too large, the squared residuals being
negatively correlated, so that the standardized values come out too small and a misfitting item is
flagged too rarely (2020, pp. 8, 10); irtlib reports the asymptotic values, with no bootstrap.

## Parameters

```{list-table}
:header-rows: 1
:widths: 18 14 42 26

* - Parameter
  - Default
  - Description
  - Default from
* - `calibration`
  - (required)
  - A calibration of the 1PL, of any likelihood.
  - Christensen and Kreiner (2013, p. 89)
* - `responses`
  - (required)
  - The complete response matrix the calibration estimated its items from.
  - Christensen and Kreiner (2013, pp. 85-86)
```

## Guarantees

1. Each item gets its conditional outfit and infit and their standardized values, without
   abilities, from a calibration of any likelihood.
2. On data drawn from the Rasch model, the outfit and infit average 1 whatever the number of items.
3. The examinees with no or every response correct are left out of every item's sums, without a
   warning; an item with no examinee left has NaN for all four values.
4. A calibration of a model other than the 1PL, or a missing response, raises an error.

## References

- Christensen, K. B., & Kreiner, S. (2013). Item fit statistics. In K. B. Christensen, S. Kreiner
  & M. Mesbah (Eds.), *Rasch models in health* (pp. 83-104). ISTE and Wiley.
  doi:10.1002/9781118574454.ch5. Not openly available; Müller (2020) describes the method.
- Müller, M. (2020). Item fit statistics for Rasch analysis: can we trust them? *Journal of
  Statistical Distributions and Applications, 7*, 5. doi:10.1186/s40488-020-00108-7. Open access.
- Wright, B. D., & Masters, G. N. (1982). *Rating scale analysis*. MESA Press. Open copy:
  https://www.rasch.org/BTD_RSA/pdf/Rating%20Scale%20Analysis.pdf
- Wright, B. D., & Stone, M. H. (1979). *Best test design*. MESA Press. Open copy:
  https://www.rasch.org/BTD_RSA/pdf/Best%20Test%20Design.pdf
- iarm 0.4.3, eRm 1.0-10 and TAM 4.3-25, CRAN source packages.
  <https://cran.r-project.org/package=iarm>, <https://cran.r-project.org/package=eRm>,
  <https://cran.r-project.org/package=TAM>

## Implementation Guidance

**Proposed location:** `src/irtlib/fit.py`, with the conditional probabilities shared with
`irtlib.cml`.

**Mock implementation:**

```python
def conditional_mean_squares(calibration: Calibration, responses: FloatArray) -> MeanSquares:
  items = calibration.estimates  # refuse unless every slope is equal, c = 0 and d = 1
  matrix = _complete_responses(calibration, responses, "the conditional mean squares", _REMOVE_MISSING)
  score = matrix.sum(axis=1)
  kept = (score > 0) & (score < matrix.shape[1])
  # items by numbers correct 1 to M - 1, from cml's symmetric functions at log easiness -a b
  pi = conditional_probabilities(-items[:, 0] * items[:, 1])
  p = pi[:, score[kept] - 1].T  # examinees by items
  ...  # W, C, Z² and R² per response; sums per item; the two variances by score group; (MS - 1) / SD
```

**Implementation notes:**

- Extract the probability of a correct response given each number correct from
  `irtlib.cml._derivatives` into a function both modules call, so that the two share one
  computation (`AGENTS.md`, YAGNI and DRY).
- The variances group the examinees by their number correct: `numpy.bincount` of the scores gives
  $n_r$.
- An item whose examinees are all left out has NaN for the four values, as for the mean squares at
  abilities.
- iarm 0.4.3 computes the same statistics (`out_infit`, `R/Item-Fit.R:118-138, 153`), a check for
  the implementer, not a parity reference (ADR-0003): its outfit's standard error is
  $\sqrt{\sum_r n_r \operatorname{VAR}(Z^2 \mid r) / n^2}$ (`R/Item-Fit.R:225`), as above; its
  infit's weights $W_{ri}/\sum_r n_r W_{ri}$ give
  $\sqrt{\sum_r n_r W_{ri}^2 \operatorname{VAR}(Z^2 \mid r)}/\sum_r n_r W_{ri}$
  (`R/Item-Fit.R:231-235`), which equals the derivation above; its $p$-values are two-sided normal on
  $(\text{mean square} - 1)/\text{SD}$ (`R/Item-Fit.R:227`). mirt 1.48 computes the mean squares at
  ability estimates (`R/itemfit.R:535-538`), so the method page has no mirt dropdown.
