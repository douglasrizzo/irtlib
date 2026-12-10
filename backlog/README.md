# Backlog

Every piece of planned work on irtlib is a card in this folder:

- estimation methods, each with its full design;
- features, fixes and maintenance;
- decisions waiting for the maintainer;
- research.

Pick a card and do its work in a PR, which deletes the card. To add work, copy
[`_template.md`](_template.md) into the folder of its area. The index below is generated from the
cards' frontmatter by [`_index.py`](_index.py), which a pre-commit hook runs, so commit the
regenerated README with the card.

The folders:

- `discovery/`: the literature review and the parity harness, which come before any method, and
  open decisions;
- `irt/`: item response functions and their derivatives;
- `estimation/`: calibration methods;
- `fit/`: item fit;
- `linking/`: the linking and equating project, a tree of cards (below);
- `maintenance/`: releases, documentation and tooling;
- `scope/`: work outside the scope ADR-0001 sets.

## Projects: cards as a tree

A body of work too large for one card is a project: a folder of milestone folders,
`<project>/<n>-<slug>/`, done in their order, each holding the cards of one step. A card's `id` is
its place in that order, `<n>.<position>`, and its file name starts with it:
`linking/2-separate-calibration-linking/2.3-characteristic-curve-methods.md` is card 2.3. In prose,
a card of a project is written with its project, "linking 2.3". `blocked_by` gives the hard
prerequisites; cards with no path between them in the tree can be worked in parallel. The project's
`README.md` gives its overview, and its title heads the project's section of the index, which draws
the tree as a Mermaid graph of milestones and `blocked_by` edges, then lists the cards in order. A
new card takes the next free position of its milestone; renumbering a milestone updates every
`blocked_by` that names its cards.

## The frontmatter

| Field | Values |
|---|---|
| `title` | What the card does, as a short imperative, or the question a decision card asks |
| `kind` | `technique` (a method, with its design), `feature`, `fix` (wrong behaviour or wrong docs), `docs`, `decision` (the maintainer chooses), `research` (a survey, a walkthrough or an audit), `maintenance` |
| `status` | `ready` (enough to start), `needs-research` (claims to verify, or a design to write, before work), `needs-decision` (the maintainer chooses first), `blocked` (by the cards in `blocked_by`, or by what the card says), `parked` (outside the scope an ADR sets; moving it into scope needs that ADR changed) |
| `priority` | `1` blocks the first calibration method · `2` needed before a release · `3` useful, though nothing is blocked · `4` a later phase or a scope change |
| `effort` | `XS`, `S`, `M`, `L`, `XL` |
| `blocked_by` | Paths of other cards, relative to this folder and without `.md`, such as `[estimation/cml-rasch]` |
| `id` | A project card's place in its project, `<milestone>.<position>`, such as `2.3`; only for cards in a project's milestone folder, which need it |
| `raised_by` | What surfaced the card: a review, a measurement or a PR, as short text without commas |

Breaking an interface is fine when it gives the better design (`AGENTS.md`).

<!-- backlog-index:start -->

40 cards: 12 ready, 3 needs-research, 3 needs-decision, 18 blocked, 4 parked.

## Waiting for the maintainer

| Card | Area | Priority |
|---|---|---|
| [Fetch the linking sources that are not openly available, and revalidate the cards that cite their describers](linking/1-scope-and-contracts/1.5-fetch-paywalled-sources.md) | linking/1-scope-and-contracts | 3 |
| [Should Markov chain Monte Carlo tune its proposals during the burn-in?](estimation/mcmc-proposal-tuning.md) | estimation | 4 |
| [Draw the documentation's figures](maintenance/docs-figures.md) | maintenance | 4 |

## Linking and Equating

22 cards in [`linking/`](linking): 7 ready, 1 needs-decision, 14 blocked. Open now: [1.3](linking/1-scope-and-contracts/1.3-name-calibration-items.md), [1.4](linking/1-scope-and-contracts/1.4-linking-parity-harness.md), [1.5](linking/1-scope-and-contracts/1.5-fetch-paywalled-sources.md), [1.6](linking/1-scope-and-contracts/1.6-full-item-covariance.md), [2.1](linking/2-separate-calibration-linking/2.1-scale-transformation.md), [3.1](linking/3-calibration-based-linking/3.1-fixed-item-parameters.md), [4.1](linking/4-score-equating/4.1-true-score-equating.md), [4.2](linking/4-score-equating/4.2-observed-score-equating.md).

```mermaid
flowchart TB
  subgraph m1["1 · Scope and contracts"]
    n1_3["1.3 Name a calibration's items after the columns of its responses"]
    n1_4["1.4 Record parity fixtures for linking and equating, one reference package per method"]
    n1_5["1.5 Fetch the linking sources that are not openly available, and revalidate the cards that cite their describers"]
    n1_6["1.6 Keep the full covariance of a calibration's item estimates"]
  end
  subgraph m2["2 · Separate calibration linking"]
    n2_1["2.1 Map items and abilities through a linear change of ability scale"]
    n2_2["2.2 Link two calibrations by the moment methods, mean/mean, mean/sigma and mean/geometric mean"]
    n2_3["2.3 Link two calibrations by the characteristic-curve methods of Haebara and of Stocking and Lord"]
    n2_4["2.4 Give the linking coefficients standard errors by the delta method"]
  end
  subgraph m3["3 · Calibration based linking"]
    n3_1["3.1 Fix chosen items at given parameters in marginal maximum likelihood"]
    n3_2["3.2 Calibrate a new form on the base scale by fixed parameter calibration, with its group's ability distribution estimated"]
    n3_3["3.3 Calibrate several groups' forms concurrently, the common items shared and each group's ability distribution estimated"]
    n3_4["3.4 Estimate the new group's ability distribution as an empirical histogram in fixed parameter calibration"]
  end
  subgraph m4["4 · Score equating"]
    n4_1["4.1 Equate number-correct scores by IRT true-score equating"]
    n4_2["4.2 Equate number-correct scores by IRT observed-score equating"]
    n4_3["4.3 Give equated scores standard errors by the delta method"]
  end
  subgraph m5["5 · Many forms and robustness"]
    n5_1["5.1 Link forms through chains of links, and average the chains by the bisector"]
    n5_2["5.2 Link many forms at once, by Haberman's linking and the multiple characteristic-curve methods"]
    n5_3["5.3 Screen the common items for drift by Huynh and Meyer's robust z"]
    n5_4["5.4 Report the linking error that the choice of common items causes, by the jackknife over them"]
    n5_5["5.5 Give Haebara's criterion the least-absolute-values loss, which discounts drifting items"]
  end
  subgraph m6["6 · Interfaces"]
    n6_1["6.1 Link and equate from the command line, with linking and equating files"]
    n6_2["6.2 Write the guide to linking two forms and equating their scores"]
  end
  n2_1 --> n2_2
  n2_1 --> n2_3
  n1_3 --> n2_4
  n1_6 --> n2_4
  n2_2 --> n2_4
  n2_3 --> n2_4
  n3_1 --> n3_2
  n3_2 --> n3_3
  n3_2 --> n3_4
  n2_4 --> n4_3
  n4_1 --> n4_3
  n4_2 --> n4_3
  n2_4 --> n5_1
  n2_3 --> n5_2
  n2_2 --> n5_3
  n2_4 --> n5_4
  n2_3 --> n5_5
  n5_3 --> n5_5
  n2_2 --> n6_1
  n2_3 --> n6_1
  n4_1 --> n6_1
  n4_2 --> n6_1
  n2_3 --> n6_2
  n3_3 --> n6_2
  n4_1 --> n6_2
  n4_2 --> n6_2
  classDef ready fill:#d7f5d7,stroke:#3c8c3c,color:#1f2328
  class n1_3,n1_4,n1_6,n2_1,n3_1,n4_1,n4_2 ready
  classDef needs_decision fill:#ffe9a8,stroke:#b08800,color:#1f2328
  class n1_5 needs_decision
  classDef blocked fill:#eeeeee,stroke:#888888,stroke-dasharray:4 3,color:#1f2328
  class n2_2,n2_3,n2_4,n3_2,n3_3,n3_4,n4_3,n5_1,n5_2,n5_3,n5_4,n5_5,n6_1,n6_2 blocked
```

Green: ready. Yellow: waiting for the maintainer. Blue: needs research. Grey, dashed: blocked. Grey: parked.

| Card | Kind | Status | Priority | Effort | Blocked by |
|---|---|---|---|---|---|
| **1 · Scope and contracts** |  |  |  |  |  |
| [1.3](linking/1-scope-and-contracts/1.3-name-calibration-items.md) Name a calibration's items after the columns of its responses | feature | ready | 3 | S |  |
| [1.4](linking/1-scope-and-contracts/1.4-linking-parity-harness.md) Record parity fixtures for linking and equating, one reference package per method | maintenance | ready | 3 | M |  |
| [1.5](linking/1-scope-and-contracts/1.5-fetch-paywalled-sources.md) Fetch the linking sources that are not openly available, and revalidate the cards that cite their describers | research | needs-decision | 3 | S |  |
| [1.6](linking/1-scope-and-contracts/1.6-full-item-covariance.md) Keep the full covariance of a calibration's item estimates | feature | ready | 4 | M |  |
| **2 · Separate calibration linking** |  |  |  |  |  |
| [2.1](linking/2-separate-calibration-linking/2.1-scale-transformation.md) Map items and abilities through a linear change of ability scale | feature | ready | 3 | S |  |
| [2.2](linking/2-separate-calibration-linking/2.2-moment-methods.md) Link two calibrations by the moment methods, mean/mean, mean/sigma and mean/geometric mean | technique | blocked | 3 | S | [2.1](linking/2-separate-calibration-linking/2.1-scale-transformation.md) |
| [2.3](linking/2-separate-calibration-linking/2.3-characteristic-curve-methods.md) Link two calibrations by the characteristic-curve methods of Haebara and of Stocking and Lord | technique | blocked | 3 | M | [2.1](linking/2-separate-calibration-linking/2.1-scale-transformation.md) |
| [2.4](linking/2-separate-calibration-linking/2.4-linking-standard-errors.md) Give the linking coefficients standard errors by the delta method | technique | blocked | 4 | M | [1.3](linking/1-scope-and-contracts/1.3-name-calibration-items.md), [1.6](linking/1-scope-and-contracts/1.6-full-item-covariance.md), [2.2](linking/2-separate-calibration-linking/2.2-moment-methods.md), [2.3](linking/2-separate-calibration-linking/2.3-characteristic-curve-methods.md) |
| **3 · Calibration based linking** |  |  |  |  |  |
| [3.1](linking/3-calibration-based-linking/3.1-fixed-item-parameters.md) Fix chosen items at given parameters in marginal maximum likelihood | feature | ready | 3 | M |  |
| [3.2](linking/3-calibration-based-linking/3.2-fixed-parameter-calibration.md) Calibrate a new form on the base scale by fixed parameter calibration, with its group's ability distribution estimated | technique | blocked | 3 | M | [3.1](linking/3-calibration-based-linking/3.1-fixed-item-parameters.md) |
| [3.3](linking/3-calibration-based-linking/3.3-concurrent-calibration.md) Calibrate several groups' forms concurrently, the common items shared and each group's ability distribution estimated | technique | blocked | 3 | L | [3.2](linking/3-calibration-based-linking/3.2-fixed-parameter-calibration.md) |
| [3.4](linking/3-calibration-based-linking/3.4-empirical-histogram.md) Estimate the new group's ability distribution as an empirical histogram in fixed parameter calibration | technique | blocked | 4 | M | [3.2](linking/3-calibration-based-linking/3.2-fixed-parameter-calibration.md) |
| **4 · Score equating** |  |  |  |  |  |
| [4.1](linking/4-score-equating/4.1-true-score-equating.md) Equate number-correct scores by IRT true-score equating | technique | ready | 3 | M |  |
| [4.2](linking/4-score-equating/4.2-observed-score-equating.md) Equate number-correct scores by IRT observed-score equating | technique | ready | 3 | M |  |
| [4.3](linking/4-score-equating/4.3-equating-standard-errors.md) Give equated scores standard errors by the delta method | technique | blocked | 4 | L | [2.4](linking/2-separate-calibration-linking/2.4-linking-standard-errors.md), [4.1](linking/4-score-equating/4.1-true-score-equating.md), [4.2](linking/4-score-equating/4.2-observed-score-equating.md) |
| **5 · Many forms and robustness** |  |  |  |  |  |
| [5.1](linking/5-many-forms-and-robustness/5.1-chains-and-bisector.md) Link forms through chains of links, and average the chains by the bisector | technique | blocked | 4 | M | [2.4](linking/2-separate-calibration-linking/2.4-linking-standard-errors.md) |
| [5.2](linking/5-many-forms-and-robustness/5.2-simultaneous-linking.md) Link many forms at once, by Haberman's linking and the multiple characteristic-curve methods | technique | blocked | 4 | L | [2.3](linking/2-separate-calibration-linking/2.3-characteristic-curve-methods.md) |
| [5.3](linking/5-many-forms-and-robustness/5.3-robust-z-screen.md) Screen the common items for drift by Huynh and Meyer's robust z | technique | blocked | 4 | S | [2.2](linking/2-separate-calibration-linking/2.2-moment-methods.md) |
| [5.4](linking/5-many-forms-and-robustness/5.4-jackknife-linking-error.md) Report the linking error that the choice of common items causes, by the jackknife over them | technique | blocked | 4 | S | [2.4](linking/2-separate-calibration-linking/2.4-linking-standard-errors.md) |
| [5.5](linking/5-many-forms-and-robustness/5.5-least-absolute-values.md) Give Haebara's criterion the least-absolute-values loss, which discounts drifting items | technique | blocked | 4 | S | [2.3](linking/2-separate-calibration-linking/2.3-characteristic-curve-methods.md), [5.3](linking/5-many-forms-and-robustness/5.3-robust-z-screen.md) |
| **6 · Interfaces** |  |  |  |  |  |
| [6.1](linking/6-interfaces/6.1-command-line-and-files.md) Link and equate from the command line, with linking and equating files | feature | blocked | 4 | M | [2.2](linking/2-separate-calibration-linking/2.2-moment-methods.md), [2.3](linking/2-separate-calibration-linking/2.3-characteristic-curve-methods.md), [4.1](linking/4-score-equating/4.1-true-score-equating.md), [4.2](linking/4-score-equating/4.2-observed-score-equating.md) |
| [6.2](linking/6-interfaces/6.2-linking-guide.md) Write the guide to linking two forms and equating their scores | docs | blocked | 4 | M | [2.3](linking/2-separate-calibration-linking/2.3-characteristic-curve-methods.md), [3.3](linking/3-calibration-based-linking/3.3-concurrent-calibration.md), [4.1](linking/4-score-equating/4.1-true-score-equating.md), [4.2](linking/4-score-equating/4.2-observed-score-equating.md) |

## Priority 3

| Card | Area | Kind | Status | Effort | Blocked by | Raised by |
|---|---|---|---|---|---|---|
| [Find sources for the claims and defaults that have none on the shelf](discovery/sources-wanted.md) | discovery | research | needs-research | S |  | maintainer on 2026-11-27 |
| [Publish releases to PyPI with trusted publishing](maintenance/pypi-publishing.md) | maintenance | maintenance | ready | M |  | setup of irtlib |
| [Write the command line's guide](maintenance/docs-command-line.md) | maintenance | docs | blocked | M | [docs-guides](maintenance/docs-guides.md) | maintainer on 2026-12-02 |
| [Write the guides](maintenance/docs-guides.md) | maintenance | docs | ready | L |  | maintainer on 2026-11-28; maintainer on 2026-12-02 |
| [Write the tutorial notebooks](maintenance/notebooks.md) | maintenance | docs | ready | M |  | setup of irtlib |

## Priority 4

| Card | Area | Kind | Status | Effort | Blocked by | Raised by |
|---|---|---|---|---|---|---|
| [Keep the 2PL's joint maximum likelihood slopes finite on short tests](estimation/jml-slope-limits.md) | estimation | feature | blocked | S |  | maintainer on 2026-11-28 after the joint maximum likelihood PR |
| [Let joint maximum likelihood calibrate responses with missing entries](estimation/jml-missing-responses.md) | estimation | feature | needs-research | S |  | joint maximum likelihood PR on 2026-11-27; maintainer on 2026-12-07 |
| [Run the M-step's item updates in threads on free-threaded Python](estimation/free-threaded-m-step.md) | estimation | feature | ready | S |  | Python-floor measurement of 2026-11-26 |
| [Should Markov chain Monte Carlo tune its proposals during the burn-in?](estimation/mcmc-proposal-tuning.md) | estimation | decision | needs-decision | S |  | Markov chain Monte Carlo PR on 2026-11-28; maintainer on 2026-12-02 |
| [Should irtlib.jml offer penalized JML, JML with Warm abilities and JMLε?](estimation/jml-variants.md) | estimation | decision | blocked | S |  | joint maximum likelihood PR on 2026-11-27 |
| [Should weighted_likelihood offer a standard error from the observed information?](estimation/wle-observed-standard-error.md) | estimation | decision | needs-research | S |  | observed information investigation on 2026-12-10 |
| [Draw the documentation's figures](maintenance/docs-figures.md) | maintenance | docs | needs-decision | M |  | maintainer on 2026-11-28 |
| [Make irtlib citable with CITATION.cff and Zenodo](maintenance/citation-zenodo.md) | maintenance | maintenance | blocked | XS | [pypi-publishing](maintenance/pypi-publishing.md) | setup of irtlib |
| [Report coverage to Codecov](maintenance/codecov.md) | maintenance | maintenance | ready | XS |  | setup of irtlib |

## Parked: outside the scope an ADR sets

| Card | Area | Effort |
|---|---|---|
| [Calibrate multidimensional item response models](scope/multidimensional-models.md) | scope | XL |
| [Calibrate new items seeded into adaptive tests](scope/online-calibration.md) | scope | L |
| [Calibrate polytomous item response models](scope/polytomous-models.md) | scope | XL |
| [Equate IRT observed scores by kernel equating](scope/kernel-equating.md) | scope | L |

## Background

- [Literature Review: Item Calibration](discovery/literature-review.md)
- [Linking and Equating](linking/README.md)
- [Linking and Equating: Design](linking/design.md)
- [Linking and Equating: Literature Review](linking/literature-review.md)

<!-- backlog-index:end -->

## Technique cards

A technique card carries the full design of a method irtlib does not implement yet, in the
sections of [`_template.md`](_template.md). The cards are MyST Markdown, ready for the documentation
site; GitHub does not render MyST roles and directives. mdformat is kept off this folder
(`.pre-commit-config.yaml`), because it rewrites that syntax and breaks the `$$` math.

Every technique card keeps only what its sources verify, and its "Last validated" line says against
which sources and when it was last checked.

### Workflow

1. **Research** (`needs-research`): verify the card's claims against the primary sources (and mirt's
   documentation or source, when the card cites mirt), check what irtlib and catsim already have,
   and write the technique sections from the template, following the citation convention below.
2. **Revalidate** the card with the checklist below before it is implemented.
3. **Implement** the method once its open questions are answered, with tests for its guarantees and
   for its "Tests" section, parity cases against mirt where mirt implements the method, and
   parameter-recovery tests (ADR-0003).
4. **Promote** the card into the documentation in the same PR: its sections from Motivation to
   References become the method's page in `sphinx/methods/<family>/`, from the method page template
   (`sphinx/methods/_template.md`), its sources move into `sphinx/references.bib`, the lasting
   rationale goes into the ADRs it needs, and the card is deleted.

### Citation convention

- Cite each formula and design choice where it appears, with its location in the source (page,
  equation, table or figure).
- **Cite only locations you have read in the source.** A source is cited once it is on the paper
  shelf (below) and has been read there; never from memory, a summary, or another card.
- Cite printed page numbers, which can differ from the PDF's; the shelf's index records each PDF's
  offset.
- When the source itself cannot be obtained, the claim waits, or it says whose description it relies
  on: "as described by X (Year, p. N)".
- A claim, formula or default with no source on the shelf goes into
  `discovery/sources-wanted.md`, with where it is used and what was searched, and the maintainer is
  asked for the source. When none can be found, the code may follow a reference implementation,
  cited at its version and its file and line, and the row stays until a published source is read.
- A claim about mirt cites the mirt version, and the page of its manual or the function in its
  source.
- Say where the card departs from its sources.
- Give each source its DOI. When the published version is not open, give an open copy ("Open
  copy: ...") or, if there is none, say so and name an open source that describes the method ("Not
  openly available; X (Year) describes the method.").

Cards write their citations by hand, e.g. "(Bock & Aitkin, 1981, p. 445, Equation 6)", and give each
source in full in "References", because GitHub does not render citation roles.

### The paper shelf

`papers/` at the repository root holds the PDFs of the sources. It is local and never committed
(`.gitignore`, and a pre-commit hook rejects it even with `git add -f`), because most sources may not
be redistributed. Its `papers/README.md` lists each file with its full citation and its page offset
(printed page = PDF page + offset). A source behind a paywall is listed for the maintainer to
fetch.

### Revalidation checklist

1. **Citations.** Authors, year, title, venue and DOI match the source. Every DOI resolves at
   doi.org: a publisher that refuses automated requests is fine, a 404 is not. Every entry has an
   open copy or the "Not openly available" note.
2. **Cited locations.** Every cited page, equation and table has been read in the source on the
   shelf; a location not read is not cited. Pages are the printed ones.
3. **Definitions and formulas** match the cited equations. Every departure from the source, or from
   mirt, is stated explicitly.
4. **mirt** is the reference implementation where it implements the method (ADR-0003). The card
   says where it agrees and where it departs, with the mirt version, and its tests name the parity
   cases the implementation adds. A card never says what mirt lacks.
5. **Implementation guidance** follows the calibrator contract and settings of ADR-0006 to
   ADR-0008, and imports nothing from catsim (ADR-0004).
6. **Status.** The top of the card says when it was last validated and against which sources.
