"""The printed forms of irtlib's objects (ADR-0017), and the lists of items and examinees that messages name.

An object's repr is one line. Its printed form is a summary: a title, a block of its attributes that fit on a line,
a table of its per-item or per-examinee arrays, and a last line naming the attributes left out, with their shapes.
The attributes and captions are named as the code names them. Numbers are formatted here rather than by NumPy, so the
text is the same on every NumPy version.
"""

from collections.abc import Collection, Iterable, Sequence
from dataclasses import dataclass, fields
from typing import TYPE_CHECKING

import numpy

from .typing import BoolArray, FloatArray, IntArray

if TYPE_CHECKING:
  from _typeshed import DataclassInstance

FULL_ROWS = 30
"""The most rows a table prints in full."""

EDGE_ROWS = 5
"""The rows a longer table prints at each end."""

NAMED = 5
"""The most items or examinees a list names; it counts the others."""

_SEPARATOR = "  "


@dataclass(frozen=True, slots=True)
class Column:
  """A column of a table: its label, one value per row, and the format of a float value."""

  label: str
  values: FloatArray | IntArray | BoolArray | Sequence[str]
  spec: str = ".3f"


def scalar(value: object, spec: str = ".3f") -> str:
  """Return a value as a table or a summary prints it: a float in ``spec``, negative zero without its sign.

  Returns
  -------
  str
      The text.
  """
  if isinstance(value, bool | numpy.bool_):
    return str(bool(value))
  if isinstance(value, int | numpy.integer):
    return str(int(value))
  if isinstance(value, float | numpy.floating):
    text = format(float(value), spec)
    # -0.0001 in ".3f" is "-0.000", a sign that digits all zero do not carry
    return text.removeprefix("-") if not text.partition("e")[0].strip("-0.") else text
  return str(value)


def counted(number: int, noun: str, plural: str = "") -> str:
  """Return a number with its noun, singular for 1, such as ``1 item`` or ``40 items``.

  Returns
  -------
  str
      The number and the noun; the plural is ``plural``, or the noun and an s.
  """
  return f"{number} {noun if number == 1 else plural or f'{noun}s'}"


def listed(rows: IntArray, names: Sequence[str] | None = None) -> str:
  """Return the first rows of a list, with their names when given, such as ``3 ('q7'), 8 ('q2') and 4 more``.

  Returns
  -------
  str
      The rows, joined by commas.
  """
  shown = ", ".join(str(int(row)) if names is None else f"{int(row)} ({names[int(row)]!r})" for row in rows[:NAMED])
  return shown if rows.size <= NAMED else f"{shown} and {rows.size - NAMED} more"


def left_out(result: "DataclassInstance", shown: Collection[str]) -> list[str]:
  """Return each field of a dataclass that ``shown`` does not name, an array, with its shape.

  Returns
  -------
  list of str
      Such as ``["covariances (40, 4, 4)", "log_likelihoods (29,)"]``.
  """
  return [f"{field.name} {getattr(result, field.name).shape}" for field in fields(result) if field.name not in shown]


def table(columns: Sequence[Column], n_rows: int) -> list[str]:
  """Return the lines of a table: a header, then each row by its index, the middle rows cut from a long table.

  Returns
  -------
  list of str
      The lines, each indented by two spaces.
  """
  if n_rows <= FULL_ROWS:
    kept: list[int | None] = list(range(n_rows))
  else:
    kept = [*range(EDGE_ROWS), None, *range(n_rows - EDGE_ROWS, n_rows)]
  header = ["", *(column.label for column in columns)]
  cells = [
    None if row is None else [str(row), *(scalar(column.values[row], column.spec) for column in columns)]
    for row in kept
  ]
  widths = [max(len(line[position]) for line in [header, *filter(None, cells)]) for position in range(len(header))]
  lines = [_row(header, widths)]
  for line in cells:
    if line is None:
      lines.append(f"  {'':>{widths[0]}}{_SEPARATOR}... {n_rows - 2 * EDGE_ROWS} more rows")
    else:
      lines.append(_row(line, widths))
  return lines


def _row(cells: Sequence[str], widths: Sequence[int]) -> str:
  """Return a table's row, each cell right-aligned to its column's width."""
  return "  " + _SEPARATOR.join(f"{cell:>{width}}" for cell, width in zip(cells, widths, strict=True))


def summary(
  title: str,
  attributes: Sequence[tuple[str, str]] = (),
  *,
  caption: str = "",
  rows: Sequence[str],
  not_shown: Iterable[str] = (),
) -> str:
  """Return a printed form: the title, the attributes, the captioned table and the attributes not shown.

  Returns
  -------
  str
      The lines, joined.
  """
  lines = [title]
  if attributes:
    width = max(len(label) for label, _ in attributes)
    lines += [f"  {label:<{width}}{_SEPARATOR}{value}" for label, value in attributes]
    lines.append("")
  if caption:
    lines.append(f"  {caption}")
  lines += rows
  left = ", ".join(not_shown)
  if left:
    lines += ["", f"  not shown: {left}"]
  return "\n".join(lines)
