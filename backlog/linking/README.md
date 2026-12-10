# Linking and Equating

Every calibration sets its own ability scale, so the items of two calibrations, of two forms or two
years, cannot be compared or pooled into one bank until they are put on one scale. This project
brings that into irtlib: linking two calibrations through the items they share, calibrating so that
the scale is shared from the start, and equating the number-correct scores of two forms once their
items are on one scale. ADR-0001 includes it; kernel equating stays outside, as a parked card.

Written on 2026-12-10 from the research in this folder:

- [literature-review.md](literature-review.md): the methods, what their sources establish, how the
  R packages implement them, and which published values can test them;
- [design.md](design.md): the modules and call contracts, the maintainer's decisions on them, and
  what the project reuses from irtlib;
- the paper shelf (`papers/`, local), where the sources and the packages' notes are.

## How the cards are laid out

The cards form a tree, drawn in the [backlog index](../README.md) (the README's "Projects" section
says how to read it). The milestones, in order:

1. **Scope and contracts.** The parity harness, item names on calibrations, the full covariance of
   a calibration's items, and the sources still to fetch.
2. **Separate-calibration linking.** The transformation and its result, the moment methods, the
   characteristic-curve methods, and the standard errors of the coefficients.
3. **Calibration-based linking.** Items fixed at given values in marginal maximum likelihood, fixed
   parameter calibration with the ability distribution estimated, concurrent calibration of
   several groups, and later an empirical histogram for the ability distribution.
4. **Score equating.** True-score and observed-score equating, then their standard errors.
5. **Many forms and robustness.** Chains of links, linking many forms at once, the robust z screen
   for drifting items, the jackknife linking error, and Haebara's criterion with the
   least-absolute-values loss.
6. **Interfaces.** The command line, files and a guide.

Five lines of work can start in parallel: the parity harness (1.4); the calibration result
(1.3, then 1.6); separate-calibration linking (2.1, then 2.2 and 2.3 side by side);
calibration-based linking (3.1, then 3.2 and 3.3); and score equating (4.1 and 4.2 side by side).
1.6 and 3.1 both change `irtlib.mml`, so the second to land rebases on the first; the other points
of contact are listed in [design.md](design.md).

## Priorities

The classical methods, the ones every package implements and the literature compares, are
priority 3: the transformation, mean/mean and mean/sigma, Haebara and Stocking-Lord, fixed parameter
and concurrent calibration, true-score and observed-score equating, and the parity harness. The
standard errors and the full covariance they need, the empirical histogram, the methods for many
forms, robust linking and the interfaces are priority 4 (design.md, decision 2).

## Questions for the maintainer

The maintainer's answers of 2026-12-10 are design.md's "Decisions". Still open: the sources of
[1.5](1-scope-and-contracts/1.5-fetch-paywalled-sources.md). The other cards' "Open Questions"
sections assume an answer until the maintainer gives one.
