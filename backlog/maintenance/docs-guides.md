---
title: Write the guides
kind: docs
status: ready
priority: 3
effort: L
blocked_by: []
raised_by: [maintainer on 2026-11-28, maintainer on 2026-12-02]
---

# Write the guides

## Problem

The site has an introduction, the terms and the API reference, but no page that walks a researcher
through a task end to end with code to copy. No page shows code or output at all: the examples are
the docstrings' alone. The landing page's entry paths link the API reference in the meantime.

## Evidence

On 2026-12-02, a MyST page held a `pycon` block that calibrated five items and printed the
calibration. `pytest --doctest-glob="*.md" -o doctest_optionflags=ELLIPSIS` ran it.

- **It passed as written.** It failed when the printed output differed from the page.
- **The closing fence needs a blank line before it.** Without one, doctest reads the fence as
  expected output.
- **A blank line inside the output is written `<BLANKLINE>`.** Sphinx's `trim_doctest_flags`, on by
  default, removes these markers from a rendered `pycon` block. A text build of the page showed none.

## What irtlib and catsim have now

- **irtlib's examples.** They are the docstrings' 54 doctests, which pytest runs
  (`--doctest-modules`, `pyproject.toml`). The landing page's sections, "Calibrate an item bank",
  "Score examinees" and "Build on irtlib", link modules.
- **Printed forms.** Every result with a value per item or per examinee prints as a summary, and
  the others print their one-line repr (ADR-0017). A summary holds:
  - its attributes by name, such as `converged` and `n_parameters`;
  - a table of each item's or examinee's values by row and name;
  - the arrays not shown, with their shapes.

  That is what a guide shows to say what the output means. irtlib formats the numbers itself, so
  the text is the same on every NumPy version CI tests.
- **Files.** `irtlib.files` reads response files and saves calibrations and ability estimates
  (ADR-0018). The guides' steps go from a file to a file, as a study does.
- **catsim's guides.** These are "Running simulations", "Reproducibility", "Extending catsim" and
  "Embedding catsim", with the rules for them in catsim's `sphinx/AGENTS.md`, "Guides". A guide
  covers:
  - one task end to end, with runnable code;
  - what the output means;
  - the choices the reader makes, each linked to the page that explains it;
  - the pitfalls.

  Each runs 800-1,500 words.
- **catsim's examples are not checked.** Its guides paste code in a `python` block and its output
  in a `text` block, and nothing checks that the output still matches ("Running simulations",
  "Read the Result").

## Proposal

Four guides in `sphinx/guides/`, under Getting started, each in its own pull request and each linked
from its landing-page section:

1. **Calibrate an item bank.** From a response file (`irtlib.files.read_responses`) to a saved
   calibration (`write_calibration`) and a saved bank, with standard errors. It covers:
   - choosing MML, CML or JML;
   - reading a `Calibration` from its printed form: `converged`, the items its bank leaves out and
     why, the standard errors;
   - saving the bank under the file's item names (`ItemBank.to_csv`). The calibration's bank names
     each item it keeps `item_` and its column (ADR-0018), so the guide shows the line that maps
     each kept item to its column's header and builds `ItemBank(calibration.items.items,
     names=...)`.
2. **Score examinees.** It covers:
   - the four estimators on calibrated items, and their standard errors;
   - responses all correct or all incorrect;
   - `from_fallback` and the warnings, as the printed form names them;
   - saving the estimates under the examinees' names (`write_abilities`).
3. **Check fit and compare models.** It covers:
   - loading a saved calibration (`read_calibration`);
   - S-X² and the mean squares item by item, from their printed tables;
   - the likelihood-ratio test, AIC, BIC and G² between models.
4. **Reproducibility.** It covers:
   - the `rng` argument (ADR-0005) and seeds;
   - drawing responses for a parameter-recovery study.

A later item, deferred by the maintainer on 2026-11-28 since extending irtlib matters less than
extending catsim: a guide for method authors on adding a calibration method (ADR-0006), the
counterpart of catsim's "Extending catsim". The command line's guide is a card of its own,
`maintenance/docs-command-line.md`, which waits for this one.

**Every example runs in the test suite**, so a page cannot drift from the code:

- A guide's code is a `pycon` block with `>>>` prompts, its printed output under each call.
- `pyproject.toml` adds the guides to pytest's test paths, with `--doctest-glob` for their `.md`
  files and `ELLIPSIS` among the doctest flags. A value elided as `...` then matches anything.
- **Layout:** a blank line comes before each closing fence. A blank line of output is written
  `<BLANKLINE>`, which the rendered page hides.
- **Determinism:** every draw takes a seed, so the output is the same on every operating system
  CI's test matrix runs. A value that may differ in its last digits, such as a calibration's
  `change`, is elided.
- A change to a printed form's layout, which ADR-0017 leaves out of the call contract, updates the
  guides that show it. Their failing examples point to them.

The first guide adds the guides' rules to `sphinx/AGENTS.md`, adapted from catsim's charter, with
one rule of irtlib's own: every example runs in the test suite. The guides may use the figures of
`maintenance/docs-figures.md` once it is done.

## Tests

- Every example runs as written, in order, against the current API. The suite runs the guides'
  examples, and CI's test job runs them on every operating system it tests.
- Each guide's reader can finish its task from the page alone.

## Open Questions

1. **A public way to name a calibration's bank after the file's items.** The command line does it
   with a private helper, and a Python user does it with the line the first guide shows. If that
   line reads poorly on the page, a card for a public helper follows. The card assumes the line is
   enough.
