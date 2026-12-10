# ADR-0020: Standard Errors from the Observed Information

## Status

Accepted 2026-12-10

## Context

The maximum likelihood and MAP estimators took their standard errors from the test information,
Fisher's, the expectation of the log-likelihood's negative second derivative over the responses
(van der Linden, 1998, p. 202, Equation 4). The observed information is that second derivative at
the responses given (p. 205, Equation 10). The two are equal on items with $c = 0$ and $d = 1$
(Equation 11), and differ with guessing or slipping. Efron and Hinkley (1978, p. 457) give a
frequentist justification for preferring the inverse of the observed information as the maximum
likelihood estimate's variance: for independent and identically distributed observations, it
approximates the variance conditional on an ancillary statistic (p. 459, Equation 1.5), verified for
translation families and supported mostly by numerical evidence otherwise (pp. 459, 481).

mirt 1.48 takes both standard errors from `nlm`'s numerical Hessian, the observed information
(source `R/fscores.internal.R:1064-1068, 1083-1101`); catR 3.17 takes them from the Fisher information
(source `R/semTheta.R:42, 78-81`). On the 4PL bank of the parity tests, of six items, irtlib's
standard errors were up to 39% away from mirt's for maximum likelihood and 16% for MAP.

A review of catsim's maximum expected information selector, which van der Linden (1998, p. 206,
Equation 14) defines with the observed information, asked whether irtlib should offer the observed
information at all. The searches' Newton's method already computes the second derivative, in a
form that stays finite where $P$ or $1 - P$ underflows.

## Decision

- `maximum_likelihood` and `maximum_a_posteriori` take `se`, an `Information`: `"observed"` or
  `"fisher"`. Maximum likelihood defaults to the observed information, MAP to the Fisher information.
- The observed information is the searches' second derivative, one implementation, and no public
  function returns it.

## Consequences

- Maximum likelihood's standard errors are mirt's on 3PL and 4PL items, and MAP's are with
  `se="observed"`; the catR parity tests compare maximum likelihood with `se="fisher"`.
- On items with guessing or slipping, maximum likelihood's default standard errors differ from
  catR's. catsim's maximum likelihood estimator, and the stopping rules that read its standard error,
  take the observed information unless catsim passes `se="fisher"`.
- At a bound where the log-likelihood curves upward, the observed information is negative and the
  standard error $\infty$.
- Either information is evaluated once per examinee, at its estimate, against the many evaluations
  of the search.

## Alternatives Considered

- A public observed-information function, for catsim's maximum expected information (MEI) and
  maximum posterior-weighted information (MPWI) selectors: no caller needs it. In simulated adaptive
  tests of 4,000 examinees on 300-item 3PL and 4PL banks, with look-ahead MAP estimates, MEI with the
  observed information left a larger posterior standard deviation after 5 to 20 items than MEI with
  the Fisher information, by 0.002 to 0.016, and never a smaller RMSE (measured 2026-12-10). MPWI
  weights the observed information of the item not yet answered in van der Linden (1998, p. 205,
  Equation 12) and its Fisher information in van der Linden and Pashley (2000, p. 15, Equation 25);
  the expectation of the first over the item's response is the second (van der Linden, 1998, p. 202,
  Equation 4).
- The Fisher information for maximum likelihood by default: its intervals covered the
  ability as often overall, and less evenly pattern by pattern (the maximum likelihood page).
- The observed information for MAP by default: closer to each pattern's posterior standard
  deviation, but further below it on average (the MAP page), which stops a test on its standard
  error early.
- The observed information for the weighted likelihood's standard errors: no source yet, a card in
  `backlog/estimation/`.
