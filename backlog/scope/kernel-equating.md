---
title: Equate IRT observed scores by kernel equating
kind: technique
status: parked
priority: 4
effort: L
blocked_by: []
raised_by: [linking research on 2026-12-10, scope set by ADR-0001]
---

# Equate IRT observed scores by kernel equating

## Problem

IRT observed-score equating (linking 4.2) builds each form's number-correct distribution from the
model and equates the two by the equipercentile method. Kernel equating continuizes the two
distributions with a kernel and a bandwidth instead, and has its own framework of standard errors;
fed with the model's score probabilities, it is IRT observed-score kernel equating (Andersson &
Wiberg, 2022 vignette, pp. 1-2 and 3). ADR-0001 keeps kernel equating outside irtlib's scope, and
the maintainer parked it on 2026-12-10 until a user asks for it.

## What the shelf has

- Andersson and Wiberg (2017), from the shelf's location map, cited by PDF page since the copy
  prints none: the score probabilities are those of IRT observed-score equating, by the
  Lord-Wingersky recursion over quadrature points (PDF p. 4); what differs is the continuization,
  $F_h(x) = \sum_j r_j \Phi\bigl((x - a x_j - (1 - a)\mu)/(a h)\bigr)$,
  $a = \sqrt{\sigma^2 / (\sigma^2 + h^2)}$ (PDF p. 3, Equations 3-4), with the bandwidth fixed or
  chosen by a penalty (PDF p. 4). A uniform kernel essentially gives linear interpolation, and large
  bandwidths a linear equating (PDF p. 2). Chained and post-stratification designs, the second with
  the new group's points at $\beta_1 t + \beta_2$ (PDF pp. 4-6, Equations 13-14), and standard
  errors by the delta method from the items' covariance and the coefficients' derivatives (PDF
  pp. 4-7). In their simulation (normal abilities, 3,000 examinees), kernel and linear interpolation
  equatings differ by less than half a score point everywhere, linear interpolation's standard
  errors irregular in shape (PDF p. 15). 3PL without a scaling constant; no 4PL; no printed values,
  figures only.
- kequate 1.6.4's `irtose()` implements it for the 2PL and 3PL, with the score distributions from
  the Lord-Wingersky recursion on 121 points of $[-6, 6]$ with normal weights, Gaussian, logistic or
  uniform kernels, penalized bandwidths and analytical standard errors
  (`papers/software/kequate-1.6.4/NOTES.md`, `R/kernel.R:4520-4548`); no 4PL.
- The vignette's worked 2PL and 3PL examples print the bandwidths and the equated scores with their
  standard errors (Andersson & Wiberg, 2022 vignette, pp. 6-8).

## Proposal

Moving this into scope changes ADR-0001. The method would reuse linking 4.2's score distributions
and population weights, and add the kernel continuization, the bandwidth selection and the
standard errors of the kernel framework, with kequate as the parity reference.

## References

- Andersson, B., & Wiberg, M. (2017). Item response theory observed-score kernel equating.
  *Psychometrika, 82*(1), 48-66. doi:10.1007/s11336-016-9528-7. On the shelf, the OnlineFirst
  version, which prints no page numbers.
- Andersson, B., & Wiberg, M. *IRT observed-score kernel equating with the R package kequate*
  [Package vignette]. kequate 1.6.4, CRAN.
