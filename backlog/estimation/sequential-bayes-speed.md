---
title: Make the sequential Bayesian estimate as fast as catsim's on one session
kind: feature
status: ready
priority: 4
effort: S
blocked_by: []
raised_by: [sequential_bayes implementation on 2026-12-08]
---

# Make the sequential Bayesian estimate as fast as catsim's on one session

## Problem

`irtlib.ability.sequential_bayes` is 2.2 times slower than catsim's `OwenEstimator` on catsim's
shape, one session at a time, past the 1.2 times that AGENTS.md allows a function that catsim also
has. catsim calls it once per adaptive step (catsim's card `estimation/owen-from-irtlib`), so the
cost repeats at every step of every simulated session.

## Evidence

Measured on 2026-12-08, on one session of 20 responses to the first 20 items of
`ItemBank.generate(500, model="4PL", rng=20261127)`, with the defaults: irtlib 1,754 µs, catsim at
e3cf0ee9 811 µs. Both give the same estimate, 0.36134494, from the same 420 evaluations: each update
of that session takes one grid of 21 nodes, which already reaches as far as the update's tails need.

cProfile over 50 such sessions (0.120 s): the check of each update's tails, `_Update.tail_reach`,
takes 0.050 s, and the sums over the grids, `_Update.moments`, 0.048 s, the part catsim also
computes. With one row per update, the tail check's cost is NumPy's per-call overhead: dozens of
calls per update to evaluate the closed-form bounds at the two ends of the grid, on arrays of one
element, and a search past 8 of the session's 40 ends.

## What irtlib and catsim have now

- irtlib: `sequential_bayes` in `src/irtlib/ability.py` checks after each grid that the mass of the
  update past each end is at most `_TAIL_MASS` (1e-6) of its whole mass, by `_CorrectTails.past`, and
  where it is not, searches how far past that end the grid must reach (`_CorrectTails.reach`).
- catsim, at e3cf0ee9: `OwenEstimator` in `src/catsim/estimation/bayesian.py` has no tail check; its
  grids end at the update's mean plus or minus `half_width` of its standard deviations, which misses
  the moments of updates far from normal (the method page's "The tails").

## Proposal

Cut the tail check's calls, keeping its bound and its result:

- evaluate the bounds at both ends in one call on stacked arrays, rather than one call per end;
- compute the bounds of an update with one row in Python floats with `math` and SciPy's scalar
  functions, where NumPy's overhead dominates, and keep the arrays for many rows; or
- skip the check on a grid whose update cannot leave mass past its ends: an item whose likelihood
  varies by less than a factor the normal tail absorbs, a bound that needs its own derivation.

Recommendation: the first, then measure; the second only if the first is not enough.

## Tests

- The estimates and evaluation counts of `tests/test_ability.py::TestSequentialBayes` are unchanged,
  to the bit where the arithmetic is unchanged.
- The benchmark against catsim, once its pin has `OwenEstimator`, shows at most 1.2 times catsim's
  time on catsim's shape.

## Open Questions

1. **The benchmark's catsim pin.** `benchmarks/catsim_baseline.py` pins catsim at 97b89f50, which
   lacks `OwenEstimator`. Moving the pin times every function against a newer catsim; the card
   assumes the pin moves with this card.
