---
title: Save and load response matrices, calibrations and abilities
kind: feature
status: ready
priority: 3
effort: L
blocked_by: []
raised_by: [maintainer on 2026-12-02]
---

# Save and load response matrices, calibrations and abilities

## Problem

A calibration runs once and is analysed many times: item fit, model comparison, plots, scoring and
a report, often in different sessions or scripts. irtlib writes and reads only item banks
(ADR-0009). Everything else lives only in the Python session that computed it, so each new script
loads the responses again and recomputes. That costs little for marginal maximum likelihood but
much for Markov chain Monte Carlo. The command line (`interface/cli.md`) passes results from one
command to the next as files, so it cannot be built until they have formats.

## Evidence

- Every result type pickles today. They are frozen dataclasses, and `ItemBank` and `GridPrior` make
  their arrays read-only again when unpickled (`__setstate__`). Pickle is not a file format for
  users, for three reasons:
  - It is unsafe on files from others: "Only unpickle data you trust"
    ([pickle](https://docs.python.org/3/library/pickle.html)).
  - It stores the class's layout, so renaming a field breaks every file saved before. `AGENTS.md`
    allows breaking renames with no compatibility shim.
  - Only Python reads it.
- File sizes, measured on 2026-12-02. The responses were drawn from 2PL banks, with 20% of them
  removed at random:

  | Contents | CSV | CSV, gzipped | `.npz`, floats | `.npz`, int8 |
  |---|---|---|---|---|
  | Responses, 2,000 × 40 | 144 kB | 21 kB | 32 kB | 19 kB |
  | Responses, 10,000 × 100 | 1,801 kB | 251 kB | 397 kB | 232 kB |
  | Bank, 500 items, 4PL | 43 kB | 20 kB | 17 kB | |

  A gzipped CSV is as small as `.npz`, so storage size alone does not call for a second format for
  tables.
- **Size of Markov chain Monte Carlo draws.** With the calibrator's defaults (5 chains, 10,000
  iterations, half of them burn-in), a 40-item calibration keeps `draws` of shape
  `(5, 5000, 40, 4)`, 4 million numbers. An array of that shape takes 32 MB with `numpy.savez`
  and 85 MB as JSON text. This was measured with standard normal values; real draws compress
  better, since a parameter not estimated keeps one value.
- JSON has no NaN. Python's `json` writes `NaN`, which "is not JSON specification compliant"
  ([json](https://docs.python.org/3/library/json.html)), and a calibration has NaN wherever a
  parameter is not estimated.
- **Recomputing the fit statistics is cheap.** S-X² of a 2PL calibration of 2,000 examinees and 40
  items took 23 ms on 2026-12-02. AIC and BIC are arithmetic on a calibration's attributes.
- ADR-0002, Consequences: "Data-frame libraries and file formats other than the bank's CSV stay out
  of irtlib; its results are NumPy arrays that those libraries read." This card changes that line.
- catsim's card `backlog/analysis/saving-results.md`, a decision about saving simulation results,
  weighs the same choices for catsim: tables written with `numpy.savez`, save and load methods in a
  NumPy format, and cheaper unpickling.

## What irtlib and catsim have now

| Object | Read again by | Has a file |
|---|---|---|
| `irtlib.ItemBank` | scoring, catsim, R | yes: `ItemBank.to_csv`, `ItemBank.from_csv` (ADR-0009) |
| A response matrix | every calibration, fit statistic and estimator | no |
| `irtlib.calibration.Calibration`, `irtlib.mcmc.MCMCCalibration` | `irtlib.fit.s_x2` and `mean_squares` (`grid`, `estimates`, `item_parameters`), `irtlib.comparison` (`n_parameters`, `log_likelihood`), the calibration plots of `irtlib.plot` | no |
| `irtlib.ability.AbilityEstimates` | `irtlib.fit.person_mean_squares`, `irtlib.fit.mean_squares` (`theta`), the examinee plots; it is also the score report | no |
| `ItemFit`, `MeanSquares`, `NumberCorrectEstimates`, `ChiSquareTest` | nothing in irtlib; reports | no |
| `Priors`, `Proposals`, `QuadratureGrid`, the log priors | settings | no |

catsim has no save or load either.

## Proposal

### The rule

irtlib saves what a later step reads again, and saves each object in exactly one format:

- the tables that other tools read and write go to CSV;
- a calibration, the one result that is not a table, goes to `.npz`.

R users know this split from `write.csv` for tables and `saveRDS` for fitted models. A new ADR,
"Files", records the rule and lists every file irtlib reads and writes. ADR-0002's line then links
to it.

| Object | Format | Interface |
|---|---|---|
| Response matrix | CSV | a reader and a writer, beside `irtlib.calibration.validate_responses` |
| `ItemBank` | CSV (ADR-0009) | `to_csv`, `from_csv`, which exist |
| `AbilityEstimates` | CSV | `to_csv`, `from_csv` |
| `Calibration`, `MCMCCalibration` | `.npz` | `to_npz`, `from_npz` |
| `ItemFit`, `MeanSquares`, `NumberCorrectEstimates`, `ChiSquareTest`, the settings | none | not saved or loaded |

### The files

1. **Response matrices.** The CSV follows the bank's conventions (ADR-0009): comma-separated, a dot
   as the decimal mark, and a required header.
   - One column per item, headed by the item's name.
   - An optional first column of examinee names, headed `name` or left empty, as R's `write.csv`
     heads row names.
   - A response is `0` or `1`. A missing response is an empty field or `NA`, which R's `write.csv`
     writes.

   The reader returns the float matrix, with NaN for a missing response, the item names, and the
   examinee names (None without a name column). The writer takes the same three, which also covers
   `irtlib.drawing.draw_responses`' output.
2. **Abilities.** A CSV with one row per examinee and the columns `name` (when names are given),
   `theta`, `standard_errors`, `evaluations`, `from_fallback` and `warnings`, named as the attributes
   are (ADR-0017). The `warnings` column
   holds each warning as its category and message.
   - `to_csv(path, names=None)` writes the file.
   - `from_csv` returns the estimates, each warning restored to its category, and the names, None
     when the file has none.
3. **Compression.** A CSV path ending in `.gz` is written and read gzip-compressed. This applies to
   the bank's file too. It is the same format, about seven times smaller for responses (Evidence),
   and R's `read.csv` and pandas' `read_csv` open such files directly.
4. **Calibrations.** Write with `numpy.savez_compressed` and read with `allow_pickle=False`:
   - Each attribute is stored as an array under its own name.
   - The bank is stored as its matrix and names, the grid as its nodes and weights, and a joint
     calibration's abilities as their arrays.
   - Three more entries record the class (`Calibration` or `MCMCCalibration`), irtlib's version and
     a format number, which goes up with every incompatible change.
   - Reading builds the objects through their constructors, so every check they make runs again.
     It returns an object of the stored class, and refuses a format number it does not know, naming
     both numbers.

   The maintainer chose `.npz` over JSON on 2026-12-02. JSON can be read as text, and R reads it
   with jsonlite, but it needs NaN written as null, and Markov chain Monte Carlo's draws take 85 MB in
   it, against 32 MB as `.npz`. The reasons: floats round-trip exactly with NaN intact; Markov chain
   Monte Carlo's draws fit;
   the format needs nothing beyond NumPy; and reading never runs code from the file. People read a
   saved calibration by printing it once it is loaded (ADR-0017).

### Names

Decided by the maintainer on 2026-12-02: results hold no names beyond the generated ones, and names
live in the files.

- The response reader returns the item and examinee names, and the abilities writer takes the
  examinee names.
- A calibration's bank names each item it keeps `item_` and its column. A bank saved with the
  response file's names takes each kept item's name from the header, finding the column through the
  generated name. In Python that is one line, which the calibration guide
  (`maintenance/docs-guides.md`) shows. The command line does it for its users.

### What is not saved

`ItemFit`, `MeanSquares`, `NumberCorrectEstimates` and `ChiSquareTest` are neither saved nor
loaded, and neither are the settings:

- nothing in irtlib reads them again;
- they recompute in milliseconds from a saved calibration and the responses (Evidence);
- a calibration file already holds its grid.

A report takes their arrays as they are, to `numpy.savetxt` or a data frame (ADR-0002).

## Tests

- A calibration from each calibrator round-trips: MML, CML, JML with its abilities, and MCMC with
  its draws. The loaded object equals the saved one attribute by attribute, NaN in the same places,
  and has the same class. This catches a dropped attribute, a NaN turned into a number, and an
  `MCMCCalibration` loaded as a plain `Calibration`.
- A hand-written response file reads into a hand-written matrix and names. The file mixes empty
  fields and `NA`, and has an empty-headed name column as R's `write.csv` writes. This catches a
  missing response read as 0, and names shifted by a column.
- A response file written by R's `write.csv`, with missing responses, is recorded beside the mirt
  fixtures by `tests/parity/mirt/generate.R`. It reads into the matrix R wrote.
- Abilities round-trip with their warnings, each of its original category, and with examinee names.
- A bank, a response matrix and abilities written to a `.csv.gz` path read back equal, and the file
  starts with gzip's magic bytes. This catches a `.gz` file written uncompressed.
- A response of `2`, or a cell that is not a number, raises an error naming its row and column. A
  calibration file with a newer format number is refused, and the error names both numbers.
- A `.npz` file that holds an object array is refused rather than unpickled.
