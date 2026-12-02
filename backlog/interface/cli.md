---
title: Add a command line that calibrates, scores and checks fit from files
kind: feature
status: blocked
priority: 3
effort: L
blocked_by: [interface/files]
raised_by: [maintainer on 2026-12-02]
---

# Add a command line that calibrates, scores and checks fit from files

## Problem

Using irtlib means writing Python. Many of its tasks take files and give files: calibrate a bank
from a response file, score examinees on a bank, check the fit of a calibration. The users who
need a command for them, and not a script for each step, are:

- a researcher who works in R or in a shell;
- a step in a pipeline;
- an agent acting for a user.

## What irtlib and catsim have now

- No entry point: `pyproject.toml` has no `[project.scripts]`, and `src/irtlib` has no
  `__main__.py`. catsim has none either.
- `argparse` is in the standard library, so a command line needs no new dependency (ADR-0002).
- Every result prints as a summary (ADR-0017). The files are the card this one is blocked by.

## Proposal

### Rules

1. **Commands mirror the API one to one.** There is a subcommand for each calibrator class and each
   estimator function, and an option for each keyword argument. Underscores become hyphens
   (`max_cycles` becomes `--max-cycles`), and every default stays the API's. A settings object gets
   one option per field: `Priors.slope` becomes `--slope-prior`, and `Proposals.ability` becomes
   `--ability-proposal`. `--help` and the API reference then say the same things.
2. **A thin entry point.** `src/irtlib/cli.py` parses the arguments, reads the files, calls the API
   and writes the results, and computes nothing itself, with one exception: `draw --examinees N`
   draws the abilities from the standard normal, since `draw_responses` takes them. It is the top layer of the import-linter
   contract. It runs as `irtlib`, through `[project.scripts]`, and as `python -m irtlib`.
3. **Output.**
   - Standard output shows the result's printed form (ADR-0017).
   - A result that has a file (`interface/files.md`) is written by the option that names the file.
   - The others are printed only, like the files card's results that are not saved: item fit, model
     comparison and the classical statistics.
   - Warnings go to standard error.
4. **Names.**
   - The response file's item names go into the bank that `--bank-out` writes.
   - Its examinee names go into the abilities file that `--out` writes.
   - When a command reads a response file and an abilities file that both have examinee names, the
     names must match row by row.
5. **Exit status.**
   - 0 when the command ran, including a calibration that did not converge. That is a result, and
     its printed form says so first.
   - 1 for an error irtlib raises, with its message and no traceback.
   - 2 for a usage error, as `argparse` gives.
6. **Random draws come from `--seed`** (ADR-0005). Without it, every draw uses fresh entropy, as
   the API does.
7. **`-D`**, on every command that reads or writes a bank, converts the discriminations as
   `ItemBank.from_csv` and `to_csv` do (ADR-0015).

### Commands

The files are those of `interface/files.md`: `RESPONSES.csv`, `BANK.csv` (ADR-0009),
`CALIBRATION.npz` and `ABILITIES.csv`. Each CSV may also be gzipped (`.csv.gz`).

```text
irtlib calibrate mml RESPONSES   [--model] [--fixed-slope] [--slope-prior MEAN SD] [--intercept-prior MEAN SD]
                                 [--guessing-prior MEAN SD] [--upper-prior MEAN SD] [--tolerance] [--max-cycles]
                                 [--acceleration {squarem,none}] [--start BANK]
irtlib calibrate cml RESPONSES   [--tolerance] [--max-cycles]
irtlib calibrate jml RESPONSES   [--model] [--correct | --no-correct] [--correct-errors] [--tolerance] [--max-cycles]
                                 [--abilities-out ABILITIES]
irtlib calibrate mcmc RESPONSES  [--model] the prior options, required [--fixed-slope] [--chains] [--iterations] [--burn-in]
                                 [--ability-proposal] [--slope-proposal] [--intercept-proposal]
                                 [--guessing-proposal] [--max-scale-reduction] [--seed]
  every calibrate command:       [--out CALIBRATION] [--bank-out BANK] [-D]

irtlib score eap RESPONSES --bank BANK  [--prior normal MEAN SD | --prior uniform LOW HIGH]
irtlib score map RESPONSES --bank BANK  [--prior ...] [--bounds LOW HIGH] [--tol]
irtlib score ml  RESPONSES --bank BANK  [--bounds LOW HIGH] [--tol]
irtlib score wle RESPONSES --bank BANK  [--bounds LOW HIGH] [--tol] [--se {fisher,corrected,sandwich}]
  every score command:           [--out ABILITIES] [-D]
irtlib score number-correct --bank BANK [--prior ...] [-D]

irtlib fit items RESPONSES --calibration CALIBRATION [--statistic {s-x2,mean-squares}] [--min-expected]
                                                     [--abilities ABILITIES]
irtlib fit persons RESPONSES --bank BANK --abilities ABILITIES [-D]

irtlib compare CALIBRATION CALIBRATION... --responses RESPONSES [--g2]
irtlib classical RESPONSES
irtlib generate N_ITEMS [--model] [--corr] [--seed] --out BANK [-D]
irtlib draw --bank BANK (--examinees N | --abilities ABILITIES) [--seed] --out RESPONSES [--abilities-out ABILITIES] [-D]
```

What each command calls:

| Command | Calls |
|---|---|
| `calibrate mml`, `cml`, `jml`, `mcmc` | `MMLCalibrator`, `CMLCalibrator`, `JMLCalibrator`, `MCMCCalibrator`, and their `calibrate` |
| `score eap`, `map`, `ml`, `wle` | `expected_a_posteriori`, `maximum_a_posteriori`, `maximum_likelihood`, `weighted_likelihood` |
| `score number-correct` | `number_correct_eap` |
| `fit items` | `irtlib.fit.s_x2` or `irtlib.fit.mean_squares` |
| `fit persons` | `irtlib.fit.person_mean_squares` |
| `compare` | `aic` and `bic` of each calibration; `likelihood_ratio` of each pair in the order given, the restricted model first; `g2` with `--g2` |
| `classical` | `proportion_correct` and `item_rest_correlation` |
| `generate` | `ItemBank.generate` |
| `draw` | `draw_responses`, with abilities read from a file or drawn from the standard normal |

Some arguments take Python objects that a command line cannot express, and they are left out:
`maximum_likelihood`'s `fallback`, and the grids and `GridPrior` arguments. The Python API stays the
whole interface. The command line's documentation page lists what it leaves out, and an ADR records
the rules above when the card lands.

## Tests

- **Each command against the call it mirrors.** Each command, run on a small hand-made file, gives
  the result of the API call it mirrors with the same arguments. The API's own tests check that
  call against mirt, so it is the reference.
- **No option forgotten.** Every keyword parameter of each mirrored class or function has an option,
  apart from the ones listed as left out. This is checked against the signature, and catches an
  option forgotten when the API grows.
- **Exit status.**
  - A calibration stopped by `--max-cycles 1` exits 0, and prints `converged False` before its table.
  - A response file with a `2` exits 1 with irtlib's message and no traceback.
  - An unknown option exits 2.
- **Item names reach the bank.** A response file headed `Q1` to `Q4`, one of whose items is left out
  of the calibration's bank, gives a `--bank-out` file with the other three names, each on its own
  item's row.
- **Examinee names are checked.** `fit persons` with a response file and an abilities file whose
  examinee names are in different orders exits 1, naming the first row that differs.
- **Recovery through the commands.** `generate`, then `draw` for 2,000 examinees, then
  `calibrate mml` and `score eap`, all with seeds. The calibrated difficulties are checked against
  the generating ones, within the tolerance of the existing MML recovery tests (ADR-0003).

## Open Questions

1. **A subcommand per method or a `--method` option.** With a subcommand per method, as above, each
   method's `--help` lists only its own options, and `argparse` rejects another method's option.
   With `--method`, there is one command with options that apply to some methods only. The card
   assumes subcommands.
2. **Help text.**
   - Option A: one line per option, and a link to the API reference.
   - Option B: the parameter descriptions taken from the docstrings, which keeps one home for the
     text but parses the docstrings at run time.

   The card assumes one line and the link.
3. **The seed of a run without `--seed`.** The command could print the seed it drew, so the run can
   be repeated. ADR-0005 draws fresh entropy and reports nothing, and the card assumes the same.
4. **Machine-readable output for the results that have no file.** Item fit, model comparison and the
   classical statistics have no file, so a program reads their printed tables. A `--json` option
   would add a JSON export of every one of them, a format of its own to keep. The card assumes none.
5. **Plots.** A `plot` command that writes figures with the `plot` extra is left out until someone
   asks for it.
