# ADR-0015: The Scaling Constant at the Item Bank's Boundary

## Status

Accepted 2026-12-01

## Context

Parameters published or calibrated elsewhere are often written for a model with a scaling constant
$D$ multiplying each discrimination: "taken as 1 by some writers for convenience and as 1.7 by
others", so that the logistic models approximate the normal ogive models (Mislevy, 1986, p. 183).
irtlib's models have no constant (ADR-0001). $D$ and $a$ enter the models only as the product $Da$,
so an item with discrimination $a$ under a constant $D$ is the irtlib item with discrimination $Da$.

Nothing in the API said so. A bank built from parameters written with $D = 1.7$, as they were
written, held items 1.7 times flatter, with about a third of their information at its peak, and no
error. `ItemBank.generate` drew the discriminations of Barrada et al. (2010, p. 445), whose model
carries $D = 1.7$ (p. 443, Equations 9 and 10), as if they were irtlib's.

## Decision

- `ItemBank`, `ItemBank.from_csv` and `ItemBank.to_csv` take the scaling constant of the model the
  parameters are written for, as the keyword `D`. A bank multiplies every
  discrimination by it as it is built or read, a filled-in $a = 1$ included, and `to_csv` divides by
  it as it writes. $b$, $c$ and $d$ do not change.
- The default, 1, converts nothing.
- Inside irtlib every item is on the models without the constant, and no other function takes one.
- `ItemBank.generate` draws the discriminations as its source publishes them, under $D = 1.7$, and
  converts them in the same way.

## Consequences

- Parameters written for a model with a constant enter and leave irtlib through one argument, and
  the item matrix alone still defines an item (ADR-0009): no result depends on a constant passed
  elsewhere.
- The default keeps every result on the parameterization of mirt, which the parity tests compare
  irtlib with (ADR-0003), and of the sources written without the constant.
- A calibration's standard errors and covariances stay on irtlib's models; the caller converts them.

## Alternatives Considered

- The constant as an argument of every function: every function, prior and starting value would
  carry it, and a bank written for $D = 1.7$ passed to a function left at its default would still
  fail silently.
- The constant in the documentation alone: every user converts by hand at every boundary, and
  `generate` would draw from a converted distribution that no source publishes.
- A default of 1.7: results would move away from mirt's, and the sources disagree on the value, 1.7
  (Mislevy, 1986, p. 183) or 1.702 (Cai, 2010, p. 38), so the caller states the one its parameters
  were written for.
- An argument named in words, such as `scaling_constant` or `scaling_factor`: practitioners know the
  constant as $D$, the symbol of the sources and of the R packages that take it as an argument, such
  as catR. `D` breaks Python's rule of lowercase argument names, and differs from the upper
  asymptote's `d` only by case, but a mistyped `d=` raises a TypeError.
