---
title: Write the command line's guide
kind: docs
status: blocked
priority: 3
effort: M
blocked_by: [maintenance/docs-guides]
raised_by: [maintainer on 2026-12-02]
---

# Write the command line's guide

## Problem

The `irtlib` command (ADR-0019) has only its API page. A shell user's questions are not an API
reference's job, and no page answers them with an example:

- which command does which step;
- which files each command reads and writes;
- what a session looks like;
- what the output, the warnings and the exit statuses mean.

The card waits for `maintenance/docs-guides.md`, whose first guide is to set the guides' rules and
the machinery that tests their examples; this page follows both.

## What irtlib and catsim have now

- **The API page.** `sphinx/api/cli.md` renders `irtlib.cli`'s module docstring, which is the
  command's contract, and `main()`. The docstring holds:
  - the rule that options mirror the API's keyword arguments;
  - the files, the output and the exit statuses;
  - what the command line leaves out;
  - a synopsis of every command.
- **Help.** `irtlib <command> --help` lists a command's options, one line each, and names the API call
  the command mirrors.
- **Links.** The landing page's "Find your way", the API index and the introduction's map of irtlib's
  parts link `sphinx/api/cli.md`.
- **A recorded session.** The description of pull request #74 holds a whole session in a shell:
  - a 12-item 2PL bank generated at seed 1, and 3,000 examinees drawn from it at seed 2;
  - calibrations by MML of the 2PL and the 1PL, and their comparison;
  - EAP scores, S-X², person fit and the classical statistics;
  - a miskeyed item's warning, and its bank written under the file's item names;
  - two errors.

  It is the starting point for the page's examples.
- **catsim** has no command line.

## Proposal

A guide, "Run irtlib from a shell", in `sphinx/guides/` beside those of
`maintenance/docs-guides.md` and under their rules. It covers:

- **Running it:** as `irtlib` once installed, and as `python -m irtlib`.
- **A worked session:** generate, draw, calibrate, compare, score and fit, each command with its
  output and with files passed between them.
- **The files:** those each command reads and writes, linking `irtlib.files` and ADR-0018, and where
  the item and examinee names go.
- **What a pipeline can rely on:** the output, the warnings on standard error, and the exit
  statuses.
- **What is left out**, and that Python remains for it.
- **A table** of each command and the API call it mirrors, linking the API reference for the options.

The page becomes the home of the command line's usage. `irtlib.cli`'s module docstring keeps its
call contract and links the page, and the synopsis moves to the page.

**Every example runs in the test suite**, as the guides' do. A test reads the page's `console`
blocks and runs each `$ irtlib …` line with `irtlib.cli.main`, in order, in a temporary folder:

- It captures standard output and standard error together, in the order a terminal shows them,
  since warnings and errors go to standard error.
- It catches the `SystemExit` that `--help` and a mistake in the command line raise, and checks
  each command's exit status against the one the page states.
- It sets `COLUMNS` to a fixed width, since `argparse` wraps help text to the terminal's width.
- It compares what each command prints with the lines that follow it, using doctest's output
  checker with `ELLIPSIS` for elided lines.

This needs no new dependency.

**Option reference:** `--help` and the API reference cover every option. `sphinx-argparse` could
render a page of every command's options from the parser, but it would add a docs dependency to
repeat what `--help` prints. The card assumes no generated reference.

## Tests

- **The commands run as shown.** The page's commands run in order, as written, and print what the
  page shows.
- **No command is missing.** Each command the parser has appears in the page's table, so a command
  added to `irtlib.cli` without its row fails.

## Open Questions

1. **A generated option reference** (`sphinx-argparse`) or none. The card assumes none: `--help`
   and the API reference cover every option.
2. **Where the page sits:** under Getting started with the guides, or as its own entry in the site's
   navigation bar. The card assumes Getting started.
