# ADR-0001: irtlib Implements Item Response Theory for Unidimensional Dichotomous Items

## Status

Accepted 2026-11-26; scope widened 2026-11-27, 2026-11-28 and 2026-12-10

## Context

The package began as pyitemcal, a calibrator importing its response functions, grid, priors and item
bank from catsim, a computerized adaptive testing (CAT) package. A calibration library depending on
a CAT library inverts their relation: a CAT is a sequential design built on an item response model,
and calibrating items and estimating abilities are both inference on that model. In R, mirtCAT
builds on mirt, which holds the models and their estimation.

That mathematics is a body of knowledge of its own, validated against reference implementations,
published values and parity fixtures; split across two packages, it is written and checked twice.
Each calibration sets its own scale; linking bridges them.

## Decision

- irtlib implements item response theory for the unidimensional dichotomous logistic models, 1PL to
  4PL:
  - the response functions and their derived quantities, such as information, likelihoods,
    standard errors, reliability and score scales;
  - calibration: item parameters with standard errors, from a response matrix that may have missing
    entries;
  - ability estimation for many examinees at once;
  - the fit of a calibrated model, by item, by examinee and between models;
  - the item bank format, with its validation, CSV file and random banks, and drawing responses
    from the model;
  - linking and equating: calibrations on one scale through common items, separately or jointly,
    and number-correct scores equated through the model, with standard errors.
- Classical item statistics belong here: they fit no model but screen responses before a
  calibration.
- The line between irtlib and catsim is the fixed-form test. What is meaningful when every examinee
  answers the same items belongs here. What only makes sense when the next item is chosen from
  earlier answers belongs to catsim: item selection, stopping rules, exposure control,
  initialization, sessions, and the simulation and evaluation of adaptive tests. The ability
  estimators split along the same line: their mathematics is irtlib's, and catsim adapts it to one
  examinee's session.
- irtlib owns quantities only catsim uses today, such as the ability of maximum information: one
  owner validates each formula once.
- Estimates use the $a$, $b$, $c$ and $d$ of the four-parameter logistic model with no scaling
  constant.
- The calibration methods and their order follow a review of their primary sources
  (`backlog/discovery/literature-review.md`).
- Outside its scope: polytomous and multidimensional models, equating that uses no item response
  model, kernel equating, online calibration of items seeded into adaptive tests, adaptive testing
  itself, serving or storing tests, and a graphical or web interface.

## Consequences

- Its readers, in order: researchers who calibrate item banks, compare methods or score
  examinees; method authors; packages built on it, catsim first; and contributors.
- Every design question is settled for one model family: dichotomous responses and one ability per
  examinee.
- catsim depends on irtlib for its item response theory (ADR-0004).
- Out-of-scope work stays as parked cards in `backlog/scope/`; bringing it into scope changes this
  ADR first.

## Alternatives Considered

- Calibration only, with the item response functions in catsim: the dependency runs from the
  estimation library to its application, and the shared mathematics is validated twice.
- A third package for the shared mathematics: irtlib with this scope is that package.
- One package for both: each half has an audience the other does not need.
- Linking left to R: banks pooled only outside Python.
- Polytomous or multidimensional models from the start: each multiplies parameterizations,
  estimation methods and parity cases before one model family works end to end.
