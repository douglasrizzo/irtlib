---
title: Should Markov chain Monte Carlo tune its proposals during the burn-in?
kind: decision
status: needs-decision
priority: 4
effort: S
blocked_by: []
raised_by: [Markov chain Monte Carlo PR on 2026-11-28, maintainer on 2026-12-02]
---

# Should Markov chain Monte Carlo tune its proposals during the burn-in?

## Problem

`irtlib.mcmc.MCMCCalibrator` takes fixed spreads for its random-walk steps, by default Patz and
Junker's (1999b, p. 353) for 3,000 examinees and 12 items. On a smaller sample they mixed slowly
(Evidence). The calibration reports the acceptance rates, and a caller tunes the spreads toward
Gelman, Roberts and Gilks's (1996) rates, about 50% for one parameter and decreasing toward 25% for
a block, as Patz and Junker (1999a, p. 159) describe them, which Patz and Junker reached by hand in
preliminary runs (1999a, p. 163; 1999b, p. 353). A calibration that tuned its own steps would need
no preliminary runs.

## Evidence

Measured on 2026-11-28 with the 2PL defaults (0.8 for the abilities, 0.09 for the log slopes and the
intercepts):

- 20 items and 1,000 examinees: 49% of the steps of the abilities and of the items accepted, and a
  largest potential scale reduction of 1.01 after the default 10,000 iterations of 5 chains.
- 8 items and 300 examinees, 1,000 iterations of 5 chains: a largest potential scale reduction of
  1.29 with the defaults, and 1.05 with steps of 0.2 for the slopes and intercepts, accepted 42% of
  the time.
- The same design over five other data sets, measured on 2026-12-02 with the code of the PR that
  corrects `potential_scale_reduction` by Brooks and Gelman's factor (1998, p. 438), which lowered
  the largest value by at most 0.016 on the same draws: 1.10 to 1.32 with the defaults, which
  accepted 69% to 70% of the item steps, and 1.07 to 1.19 with steps of 0.2, which accepted 41% to
  42%. The 2026-11-28 data set, with its 1.05, is not among the five.

## What irtlib and catsim have now

`irtlib.mcmc.Proposals` holds fixed spreads; the result's `ability_acceptance`, `item_acceptance`
and `slope_acceptance` report how often each step was accepted after the burn-in. catsim samples
nothing.

## Proposal

Options:

1. **Keep the spreads fixed** (now): the sources' practice, with the acceptance rates reported.
2. **Tune during the burn-in** by Roberts and Rosenthal's adaptive Metropolis-within-Gibbs (2009,
   preprint pp. 7-8). Each parameter's step adds a normal increment whose standard deviation has a
   logarithm starting at 0. After the $n$th batch of 50 iterations, that logarithm rises by
   $\delta(n) = \min(0.01, n^{-1/2})$ if more than 0.44 of the batch's steps were accepted, and
   falls by $\delta(n)$ if fewer, within bounds $[-M, M]$ (p. 8). 0.44 is "optimal for
   one-dimensional proposals in certain settings" (p. 8). Roberts and Rosenthal adapt for the whole
   run, which keeps the chain's convergence under their Diminishing Adaptation and bounded
   convergence conditions (p. 2), which $\delta(n) \to 0$ and the bounds meet (p. 8).
   irtlib would adapt during the burn-in only, then hold the spreads fixed, so that the draws kept
   come from one Markov chain, as with fixed spreads: a departure the implementing PR measures.
   mirt 1.48 tunes the ability proposal of its Metropolis-Hastings Robbins-Monro algorithm toward
   acceptance rates between .1 and .4 (manual, p. 131; source `R/utils.R:125-139`), a reference
   implementation for a different algorithm.

Recommended: option 2. With $\delta(n) = 0.01$ up to the 10,000th batch, the default burn-in of
5,000 iterations, 100 batches, moves a spread by a factor of at most $e \approx 2.7$; the small
sample's item steps needed about 2.2, from 0.09 to 0.2 (Evidence). A burn-in of $B$ iterations moves
a spread by at most $e^{B/5000}$: the Evidence's runs of 1,000 iterations, whose burn-in is 500,
by at most 11%. Starting from irtlib's defaults rather than from 1, as Roberts and Rosenthal do,
keeps the large samples' spreads where Patz and Junker set them.

## Tests

- A small sample, where the defaults mix slowly, reaches the targets' acceptance rates after a
  burn-in of at least 4,000 iterations, long enough for the spreads to move by the factor of 2.2 the
  Evidence needed, and its potential scale reduction falls below the limit in fewer iterations.
- The draws kept have the posterior of a brute-force integral, as the fixed spreads' do.

## Open Questions

1. **One spread per parameter or per kind.** Roberts and Rosenthal adapt each variable's spread
   (2009, preprint p. 7); `Proposals` holds one per kind of parameter, the abilities, the slopes,
   the intercepts and the guessing parameters. The card assumes one per parameter during the
   burn-in, as the source does, with the spreads reached reported in the result.
2. **The target of a block step.** 0.44 is for one-dimensional steps (p. 8): the steps of the
   abilities, and of the 1PL's intercepts and shared slope. The 2PL's and 3PL's item steps draw an
   item's parameters together, for which Gelman, Roberts and Gilks's rates decrease toward 25%, as
   Patz and Junker (1999a, p. 159) describe them. The card assumes 0.44 for the one-dimensional
   steps and leaves the block steps' target to the maintainer.
3. **The adaptation's step on a short burn-in.** With Roberts and Rosenthal's $\delta(n)$, a burn-in
   shorter than about 4,000 iterations cannot move a spread by the factor the small sample needed. A
   larger step early, or shorter batches, would depart from the source. The card assumes the
   source's rule and documents the burn-in it needs.

## References

- Brooks, S. P., & Gelman, A. (1998). General methods for monitoring convergence of iterative
  simulations. *Journal of Computational and Graphical Statistics, 7*(4), 434-455.
  doi:10.1080/10618600.1998.10474787. Open copy:
  https://sites.stat.columbia.edu/gelman/research/published/brooksgelman2.pdf
- Patz, R. J., & Junker, B. W. (1999a). A straightforward approach to Markov chain Monte Carlo
  methods for item response models. *Journal of Educational and Behavioral Statistics, 24*(2),
  146-178. doi:10.3102/10769986024002146. Not openly available; Kim and Bolt (2007) describe the
  method.
- Patz, R. J., & Junker, B. W. (1999b). Applications and extensions of MCMC in IRT: Multiple item
  types, missing data, and rated responses. *Journal of Educational and Behavioral Statistics,
  24*(4), 342-366. doi:10.3102/10769986024004342. Not openly available; Kim and Bolt (2007) describe
  the sampling it extends.
- Roberts, G. O., & Rosenthal, J. S. (2009). Examples of adaptive MCMC. *Journal of Computational
  and Graphical Statistics, 18*(2), 349-367. doi:10.1198/jcgs.2009.06134. Open copy, the authors'
  preprint of January 2008, whose pages are cited: https://probability.ca/jeff/ftpdir/adaptex.pdf
