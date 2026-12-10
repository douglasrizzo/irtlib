---
title: Let joint maximum likelihood calibrate responses with missing entries
kind: feature
status: needs-research
priority: 4
effort: S
blocked_by: []
raised_by: [joint maximum likelihood PR on 2026-11-27, maintainer on 2026-12-07]
---

# Let joint maximum likelihood calibrate responses with missing entries

## Why this card exists

The joint maximum likelihood PR (#33) refused missing responses, because its sources write JML for
complete ones. Both of its steps already handle missing responses. On 2026-12-07 the maintainer
chose how the Rasch correction counts items when responses are missing (Proposal). What is still
missing is research: which examinees and items to leave out (Open Questions).

## Problem

`irtlib.jml.JMLCalibrator` refuses a response matrix with a missing response and names
`irtlib.mml.MMLCalibrator` instead (ADR-0006), because its sources write joint maximum likelihood
for complete responses: an examinee's number correct out of every item (Wright & Douglas, 1977,
p. 282). Yet with responses missing at random, ordinary conditional maximum likelihood "will likely
fail" and marginal or joint maximum likelihood "will usually be preferred" (Robitzsch, 2021, p. 827),
and responses missing by design "can be ignored for the purpose of maximum likelihood and Bayesian
estimation of item and examinee parameters" (Mislevy & Stocking, 1989, p. 66). A comparison study on
incomplete designs cannot include joint maximum likelihood.

## Evidence

**The R packages.** Three R packages run JML on responses with missing entries. Each weights its
sums by a response indicator, and each counts the correction's items, $M$, its own way. None says
why, and none cites a source for the correction with missing responses. One author maintains all
three. Sources read on 2026-11-28, manuals on 2026-12-07:

- **TAM 4.3-25**, `tam.jml`. The indicator is `resp.ind` (source
  `R/tam_jml_version2.R:85-88`). The factor is $(M - 1)/M$, with $M$ the test's number of items
  (`R/tam_jml_version2.R:30, 276-278`), applied by default (`bias = TRUE`). The line that applies it
  carries the comment "Check this for more complex models" (line 278). The manual cites Linacre
  (1994) for JML in general, and says nothing of the correction with missing responses
  (`man/tam.jml.Rd:14-17, 52-56, 179-182`).
- **sirt 4.2-133**, `rasch.jml`. The indicator is `dat.resp`, in the gradient and the standard
  errors (source `R/rasch.jml.R:280, 296, 308-309`). The factor is $(M - 1)/M$, with $M$ the test's
  number of items, reported as `itemdiff.correction` beside the uncorrected difficulties
  (`R/rasch.jml.R:241, 247`). The manual says "In literature (Lincare, 1994), a simple bias
  correction formula is proposed", and suggests a jackknife correction, `rasch.jml.jackknife1`, too
  (`man/rasch.jml.Rd:114-118, 163`).
- **immer 1.5-13**, `immer_jml`. The indicator is `dat_resp` (source `R/immer_jml.R:40-41`). With
  `est_method = "jml_bc"`, the factor is $(\bar M - 1)/\bar M$, with $\bar M$ the mean number of
  items the examinees answered (`R/immer_jml.R:43-44, 272-276`). The default, `"eps_adj"`, does not
  apply it. The manual describes `"jml_bc"` only as "JML with bias correction", its one reference
  is for the ε-adjustment (`man/immer_jml.Rd:62-66, 136-142`), and its NEWS has no entry on the
  factor.

**The shelf.** Its sources give the factor for complete responses only:

- Wright and Douglas (1977, p. 285): simulations of UCON in 1966 "indicated that the factor (L-1)/L
  would compensate for the bias", and "no documentation was published". They write each examinee's
  score out of every item (p. 282), and the factor "is based on averaging the relative bias $c_{ri}$
  over scores and items", which "assumes that the distribution of item difficulties and of persons
  over scores is more or less uniform" (p. 288).
- Wright and Masters (1982, p. 61) trace the bias to "the presence of person estimates based on
  responses to L items in the calibration procedure", which leaves "a bias of order L/(L-1)".
- A search of the shelf's text for "missing", "incomplete" and "bias correction" (2026-12-07) found
  no passage that applies the correction to missing responses, in Wright and Douglas (1977), Wright
  and Stone (1979), Wright and Masters (1982), Haberman (2004) or Robitzsch (2021).

**The Winsteps manual.** Linacre's manual for Winsteps, read on 2026-12-07 and on the shelf since
2026-12-10, is the only document found that discusses the factor with missing responses:

- with large samples, it takes L as "the smaller of the average person or item response count", and,
  on short dichotomous tests, as "the number of non-extreme items" ("Estimation bias correction -
  warnings");
- it warns that "Correcting for bias may be misleading, or may be suppressed by Winsteps, in the
  presence of missing data", and that the correction "will not correct for bias accurately with
  missing data" and "may over- or under- correct for estimation bias" (same page);
- work on refining the correction "ceased when we realized that bias correction rarely made any
  practical difference" ("STBIAS= correct for estimation bias").

TAM and sirt cite Linacre (1994), which is not on the shelf.

## What irtlib and catsim have now

- `src/irtlib/jml.py`: `JMLCalibrator.calibrate` refuses NaN; `_Groups.of` groups the examinees by
  number correct for the Rasch model and by response pattern for the 2PL. The `correct` setting
  multiplies the Rasch difficulties by $(M - 1)/M$, for $M$ the items kept after editing (line 254),
  and `correct_errors` the difficulty's row and column of each item's covariances (lines 256-258),
  so the difficulties' standard errors, by the same factor.
- The steps it alternates already take missing responses: `irtlib.ability.maximum_likelihood` sums
  the log-likelihood over the items an examinee answered, and the item step of `irtlib._m_step`
  takes a count of responses per item and ability.
- `irtlib.calibration._edited` leaves out examinees and items of complete responses only.
- ADR-0006 lists joint maximum likelihood among the methods that refuse missing responses, and the
  method page, `sphinx/methods/calibration/jml.md`, says that JML needs complete responses
  ("Complete responses").

## Proposal

Sum the joint likelihood over the answered responses, as the steps already do.

### The Rasch model's groups

Examinees with the same number correct out of different items do not share an ability, so the
groups become the response patterns, as for the 2PL.

### The correction's number of items (decided)

On 2026-12-07 the maintainer chose to keep the correction with missing responses, and to take the
mean number of items answered as its number of items:

$$
\bar M = \frac{1}{N} \sum_{j=1}^{N} M_j,
$$

with $N$ the number of examinees kept and $M_j$ the number of items kept that examinee $j$ answered.
The Rasch difficulties are multiplied by $(\bar M - 1)/\bar M$, and with `correct_errors` their
covariances too. The rule follows immer 1.5-13's behaviour (`R/immer_jml.R:43-44`; ADR-0013), a
reference implementation the maintainer accepted, pending a published source, which
`discovery/sources-wanted.md` asks for (`backlog/README.md`, "Citation convention"). immer averages
over every examinee; irtlib averages over the examinees kept, as its $M$ counts the items kept.

The rationale:

1. With complete responses, $M_j = M$ for every examinee, so $\bar M = M$: the factor, and every
   calibration of complete responses, stay as they are.
2. The bias comes from "person estimates based on responses to L items" (Wright & Masters, 1982,
   p. 61). With missing responses, examinee $j$'s estimate rests on $M_j$ responses, and the test's
   number of items no longer bounds any examinee's estimate. The shelf does not say what takes its
   place, and $\bar M$ is a choice, not a result. Wright and Douglas correct by $1/(1 + c)$, for $c$
   the relative bias (1977, p. 286, Equation 27), whose mean over scores and items is close to
   $1/(L - 1)$ (p. 287), which gives the factor $(L - 1)/L$ (p. 288). Carried over to examinees who
   answer $M_j$ items, averaging the relative bias gives the mean of $1/(M_j - 1)$, which exceeds
   $1/(\bar M - 1)$ whenever the $M_j$ differ, since $1/(x - 1)$ is convex: with half the examinees
   answering 4 items and half 6, a factor of 0.789 against $\bar M$'s 0.8.
3. The test's number of items, as TAM and sirt take it, gives a factor closer to 1 than $\bar M$
   does, the weaker correction, though each examinee's estimate rests on fewer responses. Whether
   that under-corrects is for the measurement (Tests).
4. Winsteps takes L as "the smaller of the average person or item response count". That is
   $\bar M$ whenever the items are answered, on average, by more examinees than each examinee
   answers items. Winsteps also counts "the number of non-extreme items", as irtlib counts the items
   kept.

Winsteps warns that the correction may over- or under-correct with missing data (Evidence), so the
implementing PR measures it (Tests) and records the measurement with the rule.

### Where the rationale goes

The implementing PR moves the decision out of this card:

- **The method page,** `sphinx/methods/calibration/jml.md`. "The Rasch model's bias and its
  correction" gives the rule, rationale points 1 and 2 cited to the shelf, and the measurement with
  its date. "Complete responses" becomes a paragraph on missing responses. The Parameters row of
  `correct` gives the rule, and its "Default from" column links the row of
  `discovery/sources-wanted.md`. The page names no other package (`sphinx/AGENTS.md`, "mirt and
  other packages").
- **`discovery/sources-wanted.md`,** whose row for the correction with missing responses, added with
  this card, then names `irtlib.jml.JMLCalibrator` where irtlib uses it.
- **The docstrings** of `correct` and `correct_errors`: the factor $(\bar M - 1)/\bar M$ and what
  $\bar M$ counts, as the call contract, without the rationale.
- **ADR-0006,** whose list of methods that refuse missing responses loses joint maximum likelihood.

## Tests

- With responses missing, the estimates and the log-likelihood are the maximum of the joint
  likelihood written out over the answered responses and maximized by SciPy, as
  `tests/test_jml.py` checks for complete ones.
- A matrix with an item missing for half the examinees recovers its generating parameters.
- The factor, hand-worked: when half the examinees kept answer 4 of the items kept and half answer
  6, $\bar M = 5$, so the corrected difficulties are 0.8 times the uncorrected ones of the SciPy
  maximum, and with `correct_errors` so are their standard errors.
- With complete responses the factor is $(M - 1)/M$ for the items kept: the tests of complete
  responses in `tests/test_jml.py` pass unchanged.
- **A measurement,** recorded on the method page with its date: Rasch data with responses missing
  completely at random at several rates, such as 0%, 30% and 60%, and several test lengths,
  calibrated with no correction, with the test's number of items kept, with $\bar M$, and with
  $1/(1 + \bar c)$ for $\bar c$ the mean of $1/(M_j - 1)$ (rationale point 2). For each, the bias
  and root mean squared error of the difficulties against the generating ones. If $\bar M$ does
  worse than another option, the PR reports it to the maintainer before it merges.

## Open Questions

1. Which examinees and items have no finite estimate when responses are missing: an examinee with
   every answered item right or wrong, an item answered correctly by every examinee who answered it
   or by none, and whether a split like Haberman's (2004, p. 11, Theorem 1) has a counterpart. Until
   the research answers it, the card assumes the editing of complete responses applied to the
   answered ones: such examinees and items are left out, repeatedly, as `irtlib.calibration._edited`
   does now.
2. Does Linacre (1994), which TAM and sirt cite, give the correction with missing responses? The
   author's site offers it free: put it on the shelf and read its passage on JML's bias. The card
   assumes $\bar M$, the maintainer's choice, until a source says otherwise.

## References

- Haberman, S. J. (2004). *Joint and conditional maximum likelihood estimation for the Rasch model
  for binary responses* (Research Report RR-04-20). Educational Testing Service.
  doi:10.1002/j.2333-8504.2004.tb01947.x. Open access.
- Linacre, J. M. (1994). *Many-facet Rasch measurement*. MESA Press, as TAM and sirt cite it. Not on
  the shelf; the author's site offers a free PDF: https://winsteps.com/manuals.htm
- Linacre, J. M. *Winsteps help*: "Estimation bias correction - warnings",
  https://www.winsteps.com/winman/ebiascorrection.htm, and "STBIAS= correct for estimation bias",
  https://www.winsteps.com/winman/stbias.htm. Read on 2026-12-07; on the shelf since 2026-12-10.
- Mislevy, R. J., & Stocking, M. L. (1989). A consumer's guide to LOGIST and BILOG. *Applied
  Psychological Measurement, 13*(1), 57-75. doi:10.1177/014662168901300106. Open copy:
  https://hdl.handle.net/11299/107035
- Robitzsch, A. (2021). A comprehensive simulation study of estimation methods for the Rasch model.
  *Stats, 4*(4), 814-836. doi:10.3390/stats4040048. Open access.
- Wright, B. D., & Douglas, G. A. (1977). Best procedures for sample-free item analysis. *Applied
  Psychological Measurement, 1*(2), 281-295. doi:10.1177/014662167700100216. Open copy:
  https://hdl.handle.net/11299/98553
- Wright, B. D., & Masters, G. N. (1982). *Rating scale analysis*. MESA Press. No DOI (ISBN
  0-941938-01-8). Open copy: https://www.rasch.org/BTD_RSA/pdf/Rating%20Scale%20Analysis.pdf
- Wright, B. D., & Stone, M. H. (1979). *Best test design*. MESA Press. No DOI (ISBN
  0-941938-00-X). Open copy: https://www.rasch.org/BTD_RSA/pdf/Best%20Test%20Design.pdf
- immer 1.5-13, sirt 4.2-133 and TAM 4.3-25, CRAN source packages.
  <https://cran.r-project.org/package=immer>, <https://cran.r-project.org/package=sirt>,
  <https://cran.r-project.org/package=TAM>
