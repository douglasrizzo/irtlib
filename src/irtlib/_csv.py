"""The CSV files irtlib reads and writes (ADR-0009, ADR-0018).

A file is UTF-8 text, comma-separated, with a header row and a dot as the decimal mark, and gzip-compressed when its
path ends in ``.gz``. A number is written with the fewest digits that read back as the same float, and a value that
is not finite as R writes it: ``Inf``, ``-Inf`` and ``NaN``.
"""

import csv
import gzip
import math
import re
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Literal, TextIO

NUMBER = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?")
"""A finite number in a CSV file: ASCII digits, a dot as the decimal mark and an optional exponent."""

NAME_HEADERS = ("name", "")
"""The headers of a name column; R's write.csv heads its row names with ""."""

MISSING = ("", "NA")
"""The values of a missing number: an empty field, or R's NA."""

_NOT_FINITE = {"inf": math.inf, "+inf": math.inf, "-inf": -math.inf, "nan": math.nan}
"""The values that are not finite, in lower case: R's Inf, -Inf and NaN, and Python's spellings."""


def open_text(path: Path, mode: Literal["r", "w"]) -> TextIO:
  """Open a CSV file as text, through gzip when its path ends in ``.gz``.

  Returns
  -------
  TextIO
      The open file.
  """
  compressed = path.suffix.lower() == ".gz"
  if mode == "w":
    if compressed:
      return gzip.open(path, "wt", encoding="utf-8", newline="")
    return path.open("w", encoding="utf-8", newline="")
  # utf-8-sig drops the byte order mark that Excel writes at the start of a UTF-8 CSV file
  if compressed:
    return gzip.open(path, "rt", encoding="utf-8-sig", newline="")
  return path.open(encoding="utf-8-sig", newline="")


def read(path: Path, kind: str) -> tuple[list[str], list[tuple[int, list[str]]]]:
  """Return a CSV file's header and its rows with their line numbers, blank lines at its end left out.

  Its reader checks the header, then each row with :py:func:`check_length` before reading its values.

  Returns
  -------
  tuple[list[str], list[tuple[int, list[str]]]]
      The header, and each row with the line it ends on.

  Raises
  ------
  ValueError
      If the file is empty.
  """
  with open_text(path, "r") as file:
    reader = csv.reader(file)
    header = next(reader, None)
    if header is None:
      msg = f"{path} is empty; {kind} starts with a header row naming its columns"
      raise ValueError(msg)
    rows = [(reader.line_num, row) for row in reader]
  while rows and not rows[-1][1]:  # blank lines at the end of the file, as editors leave
    rows.pop()
  return header, rows


def check_length(path: Path, line: int, row: list[str], header: list[str]) -> None:
  """Check that a row holds one value per column of the header.

  Raises
  ------
  ValueError
      If it does not; a blank line before the last row has no values, and fails here rather than drop a row.
  """
  if len(row) != len(header):
    msg = (
      f"{path}, line {line}: {len(row)} values for {len(header)} columns; "
      "each row holds one value per column of the header"
    )
    raise ValueError(msg)


def write(path: Path, header: Sequence[str], rows: Iterable[Sequence[str]]) -> None:
  """Write a header and rows to a CSV file, quoting a value where it holds a comma, a quote or a line break."""
  with open_text(path, "w") as file:
    writer = csv.writer(file, lineterminator="\n")
    writer.writerow(header)
    writer.writerows(rows)


def number(value: float) -> str:
  """Return a number as a CSV file holds it: the fewest digits that read back as the same float, or Inf, -Inf or NaN.

  Returns
  -------
  str
      The text.
  """
  value = float(value)
  if math.isnan(value):
    return "NaN"
  if math.isinf(value):
    return "Inf" if value > 0 else "-Inf"
  # repr of a float is the shortest text that reads back as that float
  return repr(value)


def parse(text: str) -> float | None:
  """Return the number a CSV field holds, NaN for a missing one, or None when it holds no number.

  Returns
  -------
  float or None
      The number.
  """
  if text in MISSING:
    return math.nan
  # float() also takes " 1.5", "1_000" and digits of other scripts, which the pattern does not
  if NUMBER.fullmatch(text):
    return float(text)
  return _NOT_FINITE.get(text.lower())
