---
title: Should Markov chain Monte Carlo tune its proposals during the burn-in?
kind: decision
status: needs-decision
priority: 4
effort: S
blocked_by: []
raised_by: [Markov chain Monte Carlo PR on 2026-11-28]
---

# Should Markov chain Monte Carlo tune its proposals during the burn-in?

## Problem

`irtlib.mcmc.MCMCCalibrator` takes fixed spreads for its random-walk steps, by default Patz and
Junker's (1999b, p. 353) for 3,000 examinees and 12 items. A posterior narrows as examinees are
added, so on smaller samples the default steps are short, accepted too often, and mix slowly; on
larger ones they are long and rejected too often. The calibration reports the acceptance rates, and
a caller tunes the spreads toward about 50% for one parameter and 25% for a block (Patz & Junker,
1999a, p. 159), as Patz and Junker did by hand in preliminary runs (1999a, p. 163; 1999b, p. 353).
A calibration that tuned its own steps would need no preliminary runs.

## Evidence

Measured on 2026-11-28 with the 2PL defaults (0.8 for the abilities, 0.09 for the log slopes and the
intercepts):

- 20 items and 1,000 examinees: 49% of the steps of the abilities and of the items accepted, and a
  largest potential scale reduction of 1.01 after the default 10,000 iterations of 5 chains.
- 8 items and 300 examinees, 1,000 iterations of 5 chains: a largest potential scale reduction of
  1.29 with the defaults, and 1.05 with steps of 0.2 for the slopes and intercepts, accepted 42% of
  the time.

## What irtlib and catsim have now

`irtlib.mcmc.Proposals` holds fixed spreads; the result's `ability_acceptance`, `item_acceptance`
and `slope_acceptance` report how often each step was accepted after the burn-in. catsim samples
nothing.

## Proposal

Options:

1. **Keep the spreads fixed** (now): the sources' practice, with the acceptance rates reported.
2. **Tune during the burn-in**: every so many iterations of the burn-in, widen a step accepted more
   often than its target and narrow one accepted less often, then hold the spreads fixed for the
   draws kept, so that these still come from one Markov chain. The rule needs a source; none on the
   shelf gives one. mirt 1.48 tunes the ability proposal of its Metropolis-Hastings Robbins-Monro
   algorithm toward acceptance rates between .1 and .4 (manual, p. 131; source `R/utils.R:125-139`),
   a reference implementation for a different algorithm.

Recommended: option 2, once the maintainer has a source for the rule, such as one on adaptive
Metropolis sampling.

## Tests

- A small sample, where the defaults mix slowly, reaches the targets' acceptance rates after the
  burn-in, and its potential scale reduction falls below the limit in fewer iterations.
- The draws kept have the posterior of a brute-force integral, as the fixed spreads' do.

## Open Questions

1. **The rule and its source**: which adaptation rule, from which source on the shelf.
