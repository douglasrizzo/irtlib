---
title: Add Owen's sequential Bayesian ability estimate
kind: technique
status: ready
priority: 3
effort: M
blocked_by: []
raised_by: [catsim technique-wave report on 2026-12-03]
---

# Add Owen's sequential Bayesian ability estimate

## Problem

catsim's `OwenEstimator` is the one ability estimator whose mathematics is not irtlib's. It chains
irtlib's EAP estimate of one response at a time, on grids it places itself, and its definition,
standard error and computation live on catsim's technique page. catsim's ADR-0024 kept the
estimator out of irtlib because its estimate depends on the order in which the items were given.
That order exists for a fixed form too, and the column order of the response matrix can carry it.
On 2026-12-03 the maintainer decided to move the estimation here first. catsim then calls it
(catsim's card `estimation/owen-from-irtlib`). One owner validates the formula once (ADR-0001).

## What irtlib and catsim have now

- irtlib: `irtlib.ability` has EAP, MAP, ML, WLE and the EAP by number correct. Every estimator
  ignores the order of the columns. `expected_a_posteriori` takes any grid and log-prior, which is
  what each of Owen's updates needs.
- catsim, at commit e3cf0ee9: `OwenEstimator` in `src/catsim/estimation/bayesian.py`. `_update`
  calls `irtlib.ability.expected_a_posteriori` on a grid that `_first_grid` places and a loop
  recentres. Its constants are `_MAX_GRIDS = 30`, `_MAX_WIDTH_RATIO = 1.5`, `_MIN_SD = 1e-5` and
  `_MIN_LOCAL_NODES = 5`. Its tests (`TestOwenEstimator`, `_owen_moments` in
  `tests/test_estimation.py`) check the updates against chained exact integrals. Its page,
  `sphinx/api/techniques/estimation/owen-estimator.md`, holds the definition and the computation
  that this card moves.

## Proposal

Add `irtlib.ability.sequential_bayes` (the name is Open Question 1), under the contract of ADR-0010.
It applies the answered items to each row in column order, the order in which they were given. Port
catsim's computation and its tests, write the method page from the sections below, and record the
column order in ADR-0010. ADR-0001 needs no change: the estimate is meaningful for a fixed form given
in order.

## Tests

- **Chained exact integrals:** each update's mean and variance equal SciPy's adaptive quadrature of
  the normal approximation times the response's likelihood, chained over the responses. catsim's
  `_owen_moments` is the reference to port. The tolerance is the measured accuracy under
  Implementation.
- **A closed form:** with $c = 0$, $d = 1$ and a nearly vertical item ($a = 1000$), a correct
  response truncates the normal approximation below $b$. The update has the truncated normal's
  moments, $\mu + \sigma\lambda$ and $\sigma^2(1 + z\lambda - \lambda^2)$, with $z = (b - \mu)/\sigma$
  and $\lambda = \phi(z)/(1 - \Phi(z))$. 21 nodes resolve it to about $0.05\sigma$, and more nodes
  resolve it closer.
- **Order:** a correct response to an item at $b = 1.5$ and an incorrect one to an item at
  $b = -1.5$, both with $a = 2.5$, mirror each other about the mean of a $\mathcal{N}(0, 1)$ prior.
  EAP gives 0 in either order. The chained integrals give about 0.17 with the correct response
  first and about −0.17 with it second; the function must match both.
- **Direction:** over random items and priors, one correct response never moves the mean down, and
  one incorrect response never moves it up, by more than $10^{-12}$ prior standard deviations. In
  samples of 20,000 random updates of catsim's computation (slopes from $10^{-6}$ to $10^3$, prior
  standard deviations from $10^{-4}$ to 3), the largest move against the response was about
  $1.3 \times 10^{-13}$ prior standard deviations.
- **The matrix:** a row gives the same estimate alone as in any matrix, and a NaN column is skipped
  as if absent.
- **No parity case** is planned: the card names no reference implementation to compare with.

## Open Questions

1. **The name:** `sequential_bayes` (assumed), `owen`, or `owen_sequential`. irtlib names its
   estimators by what they compute, never by their author.
2. **Estimates past the scale:** hard, discriminating items can carry the mean past 6. The card
   assumes irtlib returns the mean as is, since it is the method's estimate. catsim keeps the
   estimate within its scale (catsim's ADR-0018).

**Module:** `irtlib.ability.sequential_bayes` (planned)
**Reference:** Owen (1975), as described by Jensema (1977) and McBride (1977)
**Last validated:** 2026-12-03, against Jensema (1977), McBride (1977) and van der Linden (1998) on
the paper shelf, and catsim's `OwenEstimator` at e3cf0ee9.
**Implementation guidance:** written against ADR-0010, ADR-0014 and ADR-0016 on 2026-12-03.

## Motivation

Owen's sequential Bayesian procedure (Owen, 1975) carries only two numbers from one response to the
next, a mean and a variance. After each response the posterior is replaced by the normal
distribution with that mean and variance, which serves as the prior for the next item (McBride,
1977, p. 122). EAP, by contrast, computes the posterior of all the responses at once. Owen motivated
the approximation by showing that, under his item selection rule (Definition), for mild bounds on
its tolerance $\delta$, the mean goes to the true ability in mean square as the number of items
grows, as described by van der Linden (1998, p. 203), who cites Owen's (1975) Theorem 2.

The estimate depends on the order of the responses, and it differs from EAP's estimate of the same
responses under the same prior. Researchers use it to replicate the adaptive-testing studies that
used it, or to compare it with the full posterior.

## Definition

Write the approximation after $n$ responses as the normal distribution
$\mathcal{N}(\mu_n, \sigma_n^2)$, with mean $\mu_n$ and standard deviation $\sigma_n$. It starts
from the prior, $\mathcal{N}(\mu_0, \sigma_0^2)$. Jensema (1977, p. 113) starts from
$\mathcal{N}(0, 1)$, the ability distribution assumed for the population. The next response, $u_i$
to item $i$, updates the approximation by Bayes' theorem (Jensema, 1977, pp. 111–112, Equations 3
and 10):

$$
p(\theta \mid u_i)
\propto
\phi\left(\frac{\theta - \mu_n}{\sigma_n}\right)
P_i(\theta)^{u_i}\, Q_i(\theta)^{1 - u_i},
$$

where $\phi$ is the standard normal density. The approximation after the update is the normal
distribution with the same mean and variance:

$$
\mu_{n+1} = \mathrm{E}[\theta \mid u_i],
\qquad
\sigma_{n+1}^2 = \mathrm{Var}[\theta \mid u_i].
$$

The responses enter in the order they were given. The estimate after $n$ responses is
$\hat{\theta} = \mu_n$, and its standard error is $\sigma_n$ (Jensema, 1977, p. 113). A correct
response moves the mean up and an incorrect one moves it down, as van der Linden (1998, p. 215)
notes of Owen's closed forms.

Owen's procedure assumes normal-ogive item characteristic curves with a guessing parameter (Jensema,
1977, p. 111, Equations 1 and 2), under which both moments have closed forms (p. 112, Equations 7 to
18). van der Linden (1998, pp. 214–215, Appendix, Equations A1 to A6) also writes out Owen's updates
of the mean and variance. irtlib keeps Owen's update but not his model. $P_i(\theta)$ is the
four-parameter logistic, whose moments have no closed form, so irtlib computes them numerically.
Jensema selects the next item by its smallest expected posterior variance (pp. 112–113, Equations 19
to 22). van der Linden (1998, p. 203) describes Owen's own rule as an item whose difficulty lies
within a small distance $\delta$ of the current mean (his Equation 9), and the smallest expected
posterior variance as an alternative Owen mentioned. Selection is catsim's.

## Implementation

Each update is the EAP estimate of the one response under the prior
$\mathcal{N}(\mu_n, \sigma_n^2)$, on `n_nodes` equally spaced nodes. The log-likelihood's slope lies
between 0 and $a_i$, so the response moves the mean by at most $a_i\sigma_n^2$, and not much past
$b_i$, where the likelihood levels off.

- **The first grid.** With $h$ for `half_width`, it runs $h\sigma_n$ either side of $\mu_n$. On the
  response's side (above after a correct response), it runs further by
  $\min(a_i\sigma_n^2, \delta + \sigma_n)$, where $\delta \ge 0$ is how far $b_i$ lies beyond
  $\mu_n$ on that side.
- **Recentring.** A grid is accepted when it holds the update's mean $\pm h$ of its standard
  deviations, to within half a node spacing, and is at most 1.5 times that wide. Otherwise the
  update is computed again on a grid around its mean, $2h$ of its standard deviations wide, or half
  the last grid's width if that is wider. At most 30 grids are used.

**Accuracy.** catsim measured this computation with the defaults, 21 nodes and $h = 5$, against
numerical integration. Each update's mean and standard deviation were within $2 \times 10^{-3}\sigma_n$
for items with $a_i\sigma_n \le 4$, $|b_i - \mu_n| \le 3\sigma_n$, $c_i \le 0.25$ and $d_i$ of 0.95
or 1. They were within $10^{-3}\sigma_n$ for $a_i\sigma_n$ from 4 to 8 and $b_i$ from 5 to
$40\sigma_n$ away. A nearly vertical curve, such as $a_i = 1000$, is a step that 21 nodes resolve to
about $0.05\sigma_n$; more nodes reduce the error.

**Rows.**

- A missing response, NaN, is skipped.
- A row with no response has the prior's mean and standard deviation.
- The evaluation count adds up the nodes of every grid of every update.
- The standard deviation is never reported below $10^{-5}$.

## Parameters

```{list-table}
:header-rows: 1
:widths: 18 14 42 26

* - Parameter
  - Default
  - Description
  - Default from
* - `prior_mean`
  - `0.0`
  - Mean of the normal prior, $\mu_0$.
  - Jensema (1977, p. 113)
* - `prior_sd`
  - `1.0`
  - Standard deviation of the normal prior, $\sigma_0$; finite and at least $10^{-5}$.
  - Jensema (1977, p. 113)
* - `n_nodes`
  - `21`
  - Number of nodes of each grid, both ends included; at least 5.
  - catsim's `OwenEstimator`, with the accuracy above
* - `half_width`
  - `5.0`
  - How many standard deviations, $h$, a grid reaches either side of the mean; finite and at least
    1.
  - catsim's `OwenEstimator`, with the accuracy above
```

## Guarantees

1. A row with no response has the prior's mean as its estimate and the prior's standard deviation
   as its standard error.
2. After each answered column, in column order, the estimate is the mean of one update of the
   approximation from the answered columns before it, and its standard error is that update's
   standard deviation.
3. The same responses in the same column order always give the same estimate. Another order of the
   columns can give another. A row gives the same estimate alone as in any matrix.
4. The estimate is finite for any responses, all correct and all incorrect included, and its
   standard error is finite and positive.

## References

- Jensema, C. J. (1977). Bayesian tailored testing and the influence of item bank characteristics.
  *Applied Psychological Measurement*, 1(1), 111–120. https://doi.org/10.1177/014662167700100117.
  Open copy: https://hdl.handle.net/11299/98433.
- McBride, J. R. (1977). Some properties of a Bayesian adaptive ability testing strategy. *Applied
  Psychological Measurement*, 1(1), 121–140. https://doi.org/10.1177/014662167700100119. Open copy:
  https://hdl.handle.net/11299/98434.
- Owen, R. J. (1975). A Bayesian sequential procedure for quantal response in the context of
  adaptive mental testing. *Journal of the American Statistical Association*, 70(350), 351–356.
  https://doi.org/10.1080/01621459.1975.10479871. Not openly available; Jensema (1977,
  pp. 111–113) and McBride (1977, p. 122) describe the method.
- van der Linden, W. J. (1998). Bayesian item selection criteria for adaptive testing.
  *Psychometrika*, 63(2), 201–216. https://doi.org/10.1007/BF02294775. Not openly available; the
  research report of the same title (van der Linden, 1996,
  https://files.eric.ed.gov/fulltext/ED424235.pdf) gives the same account of Owen's procedure.

## Implementation Guidance

**Proposed location:** `src/irtlib/ability.py`

**Mock implementation:**

```python
def sequential_bayes(
  responses: npt.ArrayLike,
  items: FloatArray,
  *,
  prior_mean: float = 0.0,
  prior_sd: float = 1.0,
  n_nodes: int = 21,
  half_width: float = 5.0,
) -> AbilityEstimates:
  """Return each examinee's Owen estimate, the answered items taken in column order."""
  matrix, items = responses_and_items(responses, items)
  mean = numpy.full(len(matrix), float(prior_mean))
  sd = numpy.full(len(matrix), float(prior_sd))
  evaluations = numpy.zeros(len(matrix), dtype=numpy.int64)
  for column, item in enumerate(items):
    answered = ~numpy.isnan(matrix[:, column])
    # catsim's _first_grid and _update, over every row that answered the item at once
    mean[answered], sd[answered], counts = _updates(mean[answered], sd[answered], item, matrix[answered, column])
    evaluations[answered] += counts
  return AbilityEstimates(mean, numpy.maximum(sd, _MIN_SD), evaluations, ...)
```

**Implementation notes:**

- Port `_first_grid` and `_update` from catsim's `src/catsim/estimation/bayesian.py` at e3cf0ee9,
  with their constants and comments. The rows that answered a column can share one array of
  `n_nodes` nodes per row, and the recentring loop masks the rows whose grid is accepted.
- The method page `sphinx/methods/ability/owen.md` comes from the sections above. The ability index
  lists it and says it is the one estimator whose estimate depends on the order of the columns.
  ADR-0010 states that order.
