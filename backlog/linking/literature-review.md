# Linking and Equating: Literature Review

> What the sources on the paper shelf establish about linking IRT scales and equating scores, how
> the R and Python packages implement it, and which published values can test an implementation.
> Written on 2026-12-10 for the linking project's cards; each card cites its own sources, and this
> review is where the project's choices among them are argued. Locations marked "read" were read by
> the review's author on the page or its rendering; the others come from the shelf's location maps
> (`papers/notes/<slug>.md`), to verify at revalidation. The sources not on the shelf are listed for
> the maintainer in [linking 1.5](1-scope-and-contracts/1.5-fetch-paywalled-sources.md).

## The problem

Marginal maximum likelihood fixes each calibration's scale by its group's abilities, $N(0, 1)$, so
two calibrations of forms given to different groups put the same item on two scales, which differ by
a linear map when the model fits (Kim & Lee, 2004, p. 7, read). The literature separates three
tasks, which the cards follow:

- **Separate-calibration linking** estimates that map, $\theta_O = A\theta_N + B$, from the common
  items' estimates in both calibrations; each new item becomes $a/A$, $Ab + B$, $c$ (Stocking &
  Lord, 1983, p. 202, Equations 1-3; Kim & Lee, 2004, pp. 7-8, Equations 9-15, read).
- **Calibration-based linking** puts the items on one scale in the calibration itself: concurrent
  calibration of both groups, or fixed parameter calibration of the new group with the common items
  held at their base values (von Davier & von Davier, 2004, pp. 2 and 5, which place both, with the
  separate methods, in one family of restrictions on a joint likelihood).
- **Equating** maps number-correct scores of one form to another once their items share a scale:
  true-score equating (Lord & Wingersky, 1984, p. 454, read) and observed-score equating (pp.
  454-455, read).

## Separate-calibration linking

### The moment methods

Mean/sigma chooses $A$ and $B$ so that the common items' difficulties have the same mean and
standard deviation on both scales (Marco, 1977, p. 141; Haebara, 1980, p. 146, Equations 6-7, read
rendered); mean/mean so that the slopes' and the difficulties' means agree (Baker & Al-Karni, 1991,
p. 152, Equation 7; Kim & Lee, 2004, p. 10, Equations 21-22, read), the 3PL form of Loyd and
Hoover's (1980, p. 180) Rasch linking, whose slope is the ratio of the two calibrations' single
discriminations; mean/geometric mean takes $A$ as the geometric mean of the slopes' ratios
(Ogasawara, 2000, p. 5, Equation 8, read; Battauz, 2015, p. 4, Equation 7). All three share
$B = M(\hat b_O) - A\,M(\hat b_N)$. Ogasawara (2001b, pp. 374-376, Equations 3-5 and 15) fits the
items' slope ratios and intercepts by least squares, unweighted or weighted by their sampling
variances.

What the comparisons found:

- Estimation error inflates the variances of the estimates' distributions, which mean/sigma
  compares, when the estimates' quality differs between the calibrations (Vale, 1986, p. 337, read).
- With 10 common items, mean/sigma's results were inferior to mean/mean's and mean/geometric mean's,
  the differences decreasing with more common items; Ogasawara recommends mean/mean for its
  simplicity (2000, p. 19, read).
- The moment methods use $a$ or $b$ alone and ignore $c$, and an outlying estimate distorts them
  (Stocking & Lord, 1983, p. 203).
- Mean/mean was acceptable for most purposes, Stocking-Lord preferable for data that are hard to
  calibrate (Baker & Al-Karni, 1991, pp. 147 and 161); Stocking-Lord did best overall among
  Ogasawara's least-squares variants and the moment methods (2001b, p. 381).

### The characteristic-curve methods

Haebara (1980, p. 146, read rendered) minimizes the squared differences between each common item's
response functions on the two scales, summed over the items and over histograms of both groups'
estimated abilities, a symmetric criterion, solved by Gauss-Newton with step halving, started
from mean/sigma, and stops when the coefficients change by less than $10^{-4}$ (pp. 147-148, read
rendered). Stocking and Lord (1983, p. 204, Equations 5-12, read) minimize the squared difference
between the common items' true scores, over the estimated abilities of a spaced sample of about 200
examinees from the first calibration, by Davidon-Fletcher-Powell (p. 205, read); Baker and Al-Karni
(1991, p. 152, read) start that search at the mean/mean values. Kim and Lee (2004, pp. 12-15,
Equations 25-28, read rendered) and Kim and Kolen (2007, pp. 377-380, Equations 14-17) write both in
a general form with weights on any points, and the symmetric criterion as the sum of the two
directions; Ogasawara (2001a, p. 55, Equations 6-10, and p. 56, Equations 12-13) integrates the
non-symmetric criteria over a normal density on the base scale.

What the comparisons found:

- The characteristic-curve methods had lower mean squared error than the moment methods, and
  Haebara's usually the lowest (Kim & Lee, 2004, p. 24, read); Hanson and Béguin (2002, p. 13) find
  the same, from lower variance, and conclude that they should be preferred (p. 18).
- The lower error was mainly lower variance (Kim & Lee, 2004, p. 24, read; Hanson & Béguin, 2002,
  p. 13).
- **Symmetry and weights** (Kim & Kolen, 2007, a 3PL simulation of forward, backward and symmetric
  criteria with weights from each group's estimated distribution or equal weights on 50 points):
  only the symmetric criteria give the identity when a scale is linked and linked back (p. 386,
  read); under normal groups, the forward criterion with the distribution's weights had the least
  mean squared error and the symmetric the second least (p. 386, read); the authors recommend the
  symmetric criterion as the more stable, between the two directions, and leave the weights to the
  user, the distribution's weights working well near normality (p. 395, read). Neither $N(0, 1)$
  weights nor a fixed grid was among their conditions.
- Error in the item estimates biases Stocking-Lord's slope upward, and more common items reduce the
  error (Kaskowitz & de Ayala, 2001, p. 45); its criterion's final value grows with the number of
  common items, so it does not compare across designs (p. 50).

### Standard errors of the coefficients

Ogasawara (2000, pp. 6-10, Equations 9-29) gives the delta-method covariance of the moment methods'
$A$ and $B$ from the covariance of every item estimate of both calibrations, covariances across
items included, and the standard error of an equated ability $A\theta + B$ (p. 10, Equation 28).
Ogasawara (2001a) does the same for Haebara's and Stocking and Lord's methods (p. 59, Equation 31):
the derivatives of $(A, B)$ come from the implicit function theorem on the criterion's gradient
(pp. 59-60, Equations 32-36), with the exact second derivatives (pp. 65-66, Appendix 2), and the
common items' covariance is cut from the covariance of every item of each calibration,
block-diagonal only across the two independent groups (p. 60, read). Measured on irtlib's behalf,
the per-item blocks alone understate the standard errors by up to 43% ([design.md](design.md),
decision 8).

## Calibration-based linking

- **Fixed parameter calibration.** Kim (2006) compared five variants by how often the ability
  weights are updated (never, once, every cycle) and how many EM cycles run (pp. 360-362,
  Equations 6-15), and judged updating them every cycle over many cycles, the variant called
  MWU-MEM, the best (p. 377); without the update, a group drawn from $N(1, 1.4^2)$ came out with a
  mean of 0.60-0.80 and a standard deviation of 1.08-1.18 (p. 369, Table 2). Every update in Kim's
  study is an empirical histogram on 40 fixed nodes, never rescaled (p. 359, Equation 5; p. 363); a
  normal with estimated mean and standard deviation is not among the variants. Kang and Petersen's
  two essentials are no rescaling of the posterior and an update of the prior after every M-step
  (2009, p. 7, Table 1). Kim and Kolen (2016, pp. 6-8, Equations 10 and 20) extend the update to
  several groups; Robitzsch (2024) writes the likelihood with a normal's mean and standard deviation
  on a fixed standard normal grid (p. 1182, Equation 4) and their scores (p. 1184, Equations
  15-20), and shows the bias and linking error that drifting anchors cause
  (pp. 1183-1184).
- **Concurrent calibration.** Hanson and Béguin (2002) found concurrent calibration with BILOG-MG
  more accurate than separate calibration (p. 13), a larger gain on the common items (p. 14), but
  not by enough to recommend against separate calibration (pp. 19-20); with MULTILOG and a shifted
  group, separate Stocking-Lord did better on true scores (p. 13), and most of those concurrent runs
  did not converge (p. 10). Kim and Cohen (1998, pp. 141-142) found separate calibration generally
  better with few common items and the two similar with many, and MULTILOG's estimated group mean
  biased (p. 140, Table 6).

## Equating

- **True-score equating**: the base form's true score at the ability whose new-form true score is
  the score, by Newton-Raphson (Brennan et al., 2009, pp. 261-262, Equations 16.8-16.11, read
  rendered). True scores exist only above the sum of the $c$'s; Kolen's (1981) rule maps the scores
  below it linearly (p. 262, Equation 16.12, read rendered).
- **Observed-score equating**: the forms' number-correct distributions, from the Lord-Wingersky
  recursion, averaged over each population's abilities and over a synthetic population of the two,
  then equated equipercentile (Brennan et al., 2009, pp. 262-263, Equations 16.13-16.15, read;
  Lord & Wingersky, 1984, pp. 454-455, read). The percentile ranks continuize each score uniformly
  over $[x - \tfrac12, x + \tfrac12]$ (Holland & Thayer, 1989, pp. 3-5).
- **Comparisons**: the two agree except at low scores (Lord & Wingersky, 1984, pp. 459-461; Zeng &
  Kolen, 1995, p. 235), and are equally stable on a form equated to itself, but differ by up to 4.87
  score points (weighted root mean square) between forms of very different difficulty (Han, Kolen &
  Pohlmann, 1997, p. 115, read, and p. 118, Table 3, read rendered). Averaging the number-correct
  distributions over examinees' estimated abilities, as Han et al. did (p. 109), spreads the
  generated distributions too much (p. 119); a fitted ability distribution avoids it.
- **Placing the new group**: its abilities $N(B, A^2)$ on the base scale, or the quadrature points
  mapped by $A t + B$ (Ogasawara, 2003, p. 199, read, Equations 25a-25d; Andersson & Wiberg, 2017,
  PDF p. 5, Equations 13-14). Ogasawara uses, in each population, the common items as that
  population's calibration estimated them (2003, p. 200, read); equateIRT uses each form's own.
- **Continuization**: a Gaussian kernel in place of the uniform one gives an equating within half a
  score point of linear interpolation's at every score, with smoother standard errors (Andersson &
  Wiberg, 2017, PDF p. 15); kernel equating is parked
  ([kernel-equating](../scope/kernel-equating.md)).
- **Standard errors**: Lord (1982, pp. 464-467) for true-score equating through an anchor, which the
  paper calls an underestimate; Ogasawara for both methods with the estimates' full error, as
  equateIRT computes them: true-score equating (2001c, pp. 37-38, Equations 13-22), for the scores
  above the sum of the $c$'s only (p. 42, read), and observed-score equating (2003, p. 197,
  Equation 11; pp. 199-200, Equations 23-29; pp. 208-211, Appendices A and B), with uniform
  continuization (p. 196, read) and a synthetic weight of 0.5 in its examples (p. 205, read). Both
  carry the covariance between the linking coefficients and every item estimate (2001c, p. 37,
  Equation 15a; 2003, Equation 28), so they need each calibration's full covariance, unique items
  included.

## Many forms, robustness and linking error

- **Chains and averages**: Battauz (2013) composes links along chains (p. 466) and averages the
  chains between two forms by the bisector, weighted to minimize the average variance (pp. 467-468,
  Equations 6-8), with delta-method standard errors that count each form's items once
  (p. 478, Appendix A.1); equateIRT implements it (Battauz, 2015, pp. 5-7). Standard errors grow
  with a chain's length, and only the weighted bisector was never worse than the best single chain
  (2013, p. 470).
- **Simultaneous linking**: Haberman (2009, pp. 2-5) links many administrations at once by least
  squares on the log slopes and the difficulties, which for two forms is mean/geometric mean (p. 5);
  Battauz (2017), described by Battauz (2025, pp. 5-7), generalizes mean-mean, Haebara and
  Stocking-Lord.
- **Robust linking**: weights (Linn et al., 1981, p. 162; Stocking & Lord, 1983, pp. 208-209), a
  screen by the robust z (Huynh & Meyer, 2010, p. 2), and robust losses in the characteristic-curve
  and Haberman methods (Robitzsch, 2020, pp. 250-252). He, Cui and Osterlind (2015) put Huber
  weights on each item's area between its curves and least absolute values (LAV) into Haebara's
  criterion (pp. 616-617); with one or three drifting items LAV had the least error of the
  coefficients (He & Cui, 2020, p. 8), and its authors find no screen needed and recommend it "for
  an operational trial" (p. 12, read). irtlib takes the robust z screen and then LAV
  ([design.md](design.md), decision 12).
- **Linking error**: the error that the choice of common items adds, by their shifts' spread or a
  jackknife over items (Monseur & Berezner, 2007, pp. 326-330; Robitzsch, 2021b, pp. 17-18).
  Dorans and Holland's (2000, p. 288, Equations 2-3) root mean squared differences measure instead
  how a linking changes across subpopulations, for observed-score linking with no item response
  model (p. 298). irtlib takes the jackknife over items ([design.md](design.md), decision 13).

## The 4PL

No source on the shelf links or equates under the 4PL, and no package does; nor does any of the 18
sources the maintainer fetched on 2026-12-10. The sources leave $c$ unchanged because it is a
probability: "in a probability metric, it does not need to be transformed" (Baker & Al-Karni, 1991,
p. 151, read), "not affected by the rescaling" (Marco, 1977, p. 141, read), the response probability
unchanged (Kim & Lee, 2004, p. 8, read; Ogasawara, 2001b, p. 374), or by assumption (Kim & Kolen,
2007, p. 375, read). The upper asymptote $d$ is a probability too, so the same argument leaves it
unchanged: irtlib's inference, which the method pages state as such ([design.md](design.md),
decision 3). Kaskowitz and de Ayala (2001, pp. 50-51) note that the test characteristic curve's
lower asymptote is $\sum c$, which the Stocking-Lord criterion has to match; under the 4PL its upper
asymptote is $\sum d$ in the same way, which is why true-score equating needs a rule above $\sum d$
([linking 4.1](4-score-equating/4.1-true-score-equating.md)). The cards extend every method to the
4PL, tested by closed forms and recovery: the characteristic-curve criteria, the true-score function
and the number-correct distributions take $d$ through `irt.icc` as they take $c$.

## Software

Each row from the package's notes on the shelf (`papers/software/<package>/NOTES.md`, or
`NOTES-linking.md`), read in its source at the version listed, downloaded from CRAN on 2026-12-10;
equateMultiple's from its paper (Battauz, 2025, pp. 9-13).

| Package | Linking | Equating | Defaults that matter for parity | Standard errors |
|---|---|---|---|---|
| mirt 1.48 | No separate-calibration method; fixed parameter calibration by fixing anchors (`pars`, `est = FALSE`) and freeing the group's mean and variance; Kim's variants in `fixedCalib`; concurrent calibration in `multipleGroup` with `invariance` | none | `fixedCalib` uses an empirical histogram and reports mean 0, variance 1 | of the free parameters; FPC's treat the anchors as known |
| equateIRT 2.5.2 | mean/mean, mean/sigma, mean/geometric mean, Haebara, Stocking-Lord; chains and bisector | true-score and observed-score | 30 Gauss-Hermite points, $N(0, 1)$, on the base scale; non-symmetric; a $\tfrac12$ factor; `nlminb` from $(1, 0)$; Rasch and 1PL take $A = 1$; `score()` maps base-form scores to the new form; $w = 0.5$; drops true scores below $\sum c$ | delta method throughout, from the full covariance of each form's items |
| plink 1.5-1 | mean/mean, mean/sigma, Haebara, Stocking-Lord; symmetric option | true-score and observed-score | 40 equal points on $[-4, 4]$, equal weights (the code; its Rd says 161); starts at mean/mean; $D = 1$; Kolen's rule below $\sum c$ | none |
| SNSequate 1.3-5 | the same four | true-score and observed-score, kernel | 161 equal points on $[-4, 4]$, fixed; BFGS from mean/mean; non-symmetric | none for linking |
| irtoys 0.2.2 | the same four (`sca`, mean/sigma by default) | none | no default grid for Haebara or Stocking-Lord | none |
| sirt 4.2-133 | Haberman (`linking.haberman`, $L_q$ losses), robust and $L_p$ Haebara, trimmed mean, jackknife linking error | none | | delta method and linking errors for Haberman |
| TAM 4.3-25 | Haebara (default), Stocking-Lord, robust Haebara, joint for many studies | none | 101 points on $[-6, 6]$ with $N(0, 2^2)$ weights; non-symmetric | none |
| equateMultiple | multiple mean-mean (default), mean-geometric mean, Haebara, Stocking-Lord, likelihood | true-score and observed-score | 30 Gauss-Hermite points for observed-score equating; $w = 0.5$ | of the coefficients and the equated scores, from their derivatives (formulas in Battauz, 2017) |
| irtQ 1.4.0 | fixed item parameter calibration; multiple-group calibration | none | 49 points on $[-6, 6]$ | FIPC's treat the ability distribution as known |
| kequate 1.6.4 | equateIRT's `direc`, for its post-stratification design only | IRT observed-score kernel equating (`irtose`) | 121 points on $[-6, 6]$ | analytical (delta method) or bootstrap |

The packages agree with each other and with the published values once points, weights and $D$ match:
on Kolen and Brennan's forms, Haebara and Stocking-Lord agreed across equateIRT, plink and irtoys to
$10^{-6}$ (runs on 2026-12-10, to be recorded by [linking
1.4](1-scope-and-contracts/1.4-linking-parity-harness.md)). Baker's EQUATE program, which Kaskowitz
and de Ayala (2001, p. 42) ran for Stocking-Lord, uses 99 equally spaced points on $[-4, 4]$. No
package handles the 4PL. PROsetta (graded and partial-credit models only) and equate (observed
scores only, no IRT) are out of the project's reach.

**Python.** A survey of PyPI and GitHub on 2026-12-10 found three packages with linking and equating
in substance (`mirt` on PyPI, a Rust-backed package unrelated to the R one; `flexpyirt`; `EqUMP`)
and two with basic versions (`pyequate`, `morie`), all from 2025-2026, none published in a journal;
the general IRT packages girth, py-irt, catsim, pyirt and deepirtools have none. None is a parity
reference: the R packages are older, published and cited.

## Published values to test against

| Case | Values | Source |
|---|---|---|
| Three common items, mean/sigma (and mean/mean) | $A = 1.50$, $B = -0.60$ | Cook & Eignor (1991, p. 43); mean/mean recomputed by hand |
| Kolen and Brennan's forms (`KB04`, 12 common items), $D = 1$, plink's 40 points | mean/mean $1.217266$, $-0.557155$; mean/sigma $1.168892$, $-0.515543$; Haebara $1.112133$, $-0.465667$; Stocking-Lord $1.119231$, $-0.485545$ | Weeks (2010, p. 17, read) |
| The same, $D = 1.7$, 161 points | Haebara $1.093600$, $-0.4582959$; Stocking-Lord $1.101954$, $-0.4770156$ | González (2014, p. 22, read) |
| Kolen and Brennan's true-score and observed-score equating, $w_1 = 1$ | every score 0-36, e.g. true score 7 → 6.13415, observed 1 → 0.61797 | Brennan et al. (2009, p. 283, Table 16.9, read); Weeks (2010, p. 28) |
| The same, 3PL, $D = 1.7$, normal weights (number of points not given), both directions | X to Y: mean/sigma $1.169$, $-0.516$; mean/mean $1.217$, $-0.557$; Haebara $1.070$, $-0.476$; Stocking-Lord $1.091$, $-0.496$; Y to X: Haebara $0.949$, $0.443$; Stocking-Lord $0.935$, $0.449$; each with its standard error | Ogasawara (2001a, p. 63, Table 3, read); Ogasawara (2001b, p. 382, Table 4) prints the same mean/mean and Stocking-Lord values (one standard error differs in the third digit), and the paper's least-squares variants |
| equateIRT's `est2pl`, five forms | direct, chain and bisector coefficients with standard errors | Battauz (2015, pp. 11-16) |
| Bisectors of 21 and 10 printed paths | from form 12 to 3: $0.576$, $0.434$, weighted $0.426$, $0.169$; from 22 to 3: $0.437$, $0.092$ and $0.323$, $-0.041$ | Battauz (2013, p. 477, Table 2), recomputed from its paths by the shelf's location map |
| Robust z on Huynh and Meyer's 46 rows | $A = 0.822$, $B = 1.072$ | Huynh & Meyer (2010, p. 4, Table 2; data p. 6) |
| Linking error of 28 shifts | $0.041$ | Monseur & Berezner (2007, pp. 326-327) |

Ogasawara's (2000, p. 18, Table 8; 2001a, p. 63, Table 3) standard errors on Kolen and Brennan's
data cannot be reproduced: the papers print neither the covariances nor the responses. The point
estimates of 2001a's Table 3 can: the exact normal-weighted criterion gives Haebara $1.0693$,
$-0.4755$ and Stocking-Lord $1.0908$, $-0.4963$, within the table's rounding but for Haebara's $A$,
0.0007 below it (scratch run of 2026-12-10).

## References

Every source above is on the shelf with its full citation in `papers/README.md`, except those
listed in [linking 1.5](1-scope-and-contracts/1.5-fetch-paywalled-sources.md); each card's
References section gives the ones it cites.
