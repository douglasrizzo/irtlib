"""What the plot modules share: the axes to draw on, the checks of their arguments, and the marks they draw alike."""

import operator
from collections.abc import Sequence
from enum import StrEnum
from typing import assert_never

import matplotlib.pyplot as plt
import numpy
import numpy.typing as npt
from matplotlib.axes import Axes
from matplotlib.axis import Axis
from matplotlib.ticker import MaxNLocator
from matplotlib.typing import ColorType

from ..bank import ItemBank
from ..typing import FloatArray, IntArray

HALF_WIDTH = 4.0
"""How far an item's curves span on each side of its difficulty, in units of ability."""
POINTS = 161
"""The abilities each curve is evaluated at."""
_MAX_NAMED_TICKS = 30
"""The most items whose names :py:func:`label_items` writes on the ticks."""

_MIN_ABILITIES = 2
"""The fewest abilities a curve is drawn at: a line needs two points."""
_NUMBER_CORRECT_MARGIN = 0.5
"""How far an axis of numbers correct reaches past 0 and past the number of items."""


def prepare_axes(ax: Axes | None, title: str | None) -> Axes:
  """Return ``ax``, or the axes of a new figure, with ``title`` set when one is given.

  Parameters
  ----------
  ax : matplotlib.axes.Axes or None
      The axes the caller passed, or None for the axes of a new figure.
  title : str or None
      The title to set, or None to set none.

  Returns
  -------
  matplotlib.axes.Axes
      The axes to draw on.
  """
  if ax is None:
    _, ax = plt.subplots()
  if title is not None:
    ax.set_title(title)
  return ax


def as_bank(items: ItemBank | FloatArray) -> ItemBank:
  """Return the items as an item bank: ``items`` itself, or a bank of the matrix with generated names.

  Parameters
  ----------
  items : irtlib.ItemBank or numpy.ndarray
      An item bank, or an item matrix as :py:class:`irtlib.ItemBank` reads one.

  Returns
  -------
  irtlib.ItemBank
      The items, with their names.
  """
  return items if isinstance(items, ItemBank) else ItemBank(numpy.asarray(items, dtype=float))


def abilities(
  theta: npt.ArrayLike, n_examinees: int | None = None, *, label: str = "theta", finite: bool = True
) -> FloatArray:
  """Return examinees' abilities as a new float array, after checking that they are real numbers, one per examinee.

  Parameters
  ----------
  theta : array_like
      The abilities the caller passed, one per examinee.
  n_examinees : int or None, optional
      The number of examinees ``theta`` must hold. Default is None, which accepts any number from one.
  label : str, optional
      The argument's name, for the messages. Default is ``"theta"``.
  finite : bool, optional
      Whether every ability must be finite. Default is True; False leaves infinities and NaN for the caller to check
      where it needs them.

  Returns
  -------
  numpy.ndarray
      The abilities.

  Raises
  ------
  TypeError
      If ``theta`` holds values that are not real numbers, bools included.
  ValueError
      If ``theta`` is ragged, not one-dimensional or empty, does not hold ``n_examinees`` abilities, or holds a value
      that is not finite while ``finite`` is True.
  """
  try:
    values = numpy.asarray(theta)
  except ValueError:
    # NumPy builds no array from sequences of different lengths, and its own message names no argument.
    msg = f"{label} has a ragged shape; it must be a one-dimensional array of abilities"
    raise ValueError(msg) from None
  # Booleans would be read as abilities 0 and 1, and None as NaN.
  if values.dtype.kind not in "iuf":
    msg = f"{label} holds {values.dtype} values; abilities must be real numbers"
    raise TypeError(msg)
  if values.ndim != 1:
    msg = f"{label} must hold one ability per examinee, a one-dimensional array, got shape {values.shape}"
    raise ValueError(msg)
  # A list that mixes bools with numbers becomes an array of numbers, so its entries are checked as given.
  for position, entry in enumerate(numpy.asarray(theta, dtype=object)):
    if isinstance(entry, (bool, numpy.bool_)):
      msg = f"{label}[{position}] is {entry!r}; abilities must be real numbers, not bools"
      raise TypeError(msg)
  # An empty array has no histogram, and its shares divide by zero.
  if values.size == 0:
    msg = f"{label} is empty; it must hold one ability per examinee, at least one"
    raise ValueError(msg)
  if n_examinees is not None and values.size != n_examinees:
    msg = f"{label} must hold one ability per examinee, {n_examinees}, got {values.size}"
    raise ValueError(msg)
  values = values.astype(float)
  if finite and not numpy.isfinite(values).all():
    position = int(numpy.flatnonzero(~numpy.isfinite(values))[0])
    msg = f"{label}[{position}] is {values[position].item()!r}; abilities must be finite numbers"
    raise ValueError(msg)
  return values


def ability_grid(theta: npt.ArrayLike) -> FloatArray:
  """Return the abilities a curve is drawn at as a float array, after checking that they can be drawn as one.

  Parameters
  ----------
  theta : array-like
      The abilities the caller passed.

  Returns
  -------
  numpy.ndarray
      The abilities, a new one-dimensional float array.

  Raises
  ------
  TypeError
      If ``theta`` holds values that are not real numbers, bools included.
  ValueError
      If ``theta`` is not one of :py:func:`abilities`' arrays, holds fewer than two abilities, or holds one that is not
      above the one before it.
  """
  values = abilities(theta)
  # A line needs two points.
  if values.size < _MIN_ABILITIES:
    msg = "theta holds one ability; a curve is drawn at two or more"
    raise ValueError(msg)
  # A line through abilities out of order doubles back on itself.
  steps = numpy.diff(values)
  if (steps <= 0).any():
    position = int(numpy.flatnonzero(steps <= 0)[0]) + 1
    msg = (
      f"theta[{position}] is {values[position].item()!r}, not above theta[{position - 1}] = "
      f"{values[position - 1].item()!r}; abilities must increase"
    )
    raise ValueError(msg)
  return values


def item_position(label: str, value: object, n_items: int) -> int:
  """Return an item's position in a bank as an int, after checking that it is an integer in the bank's range.

  Parameters
  ----------
  label : str
      The argument's name, for the message.
  value : object
      The position the caller passed.
  n_items : int
      The number of items in the bank.

  Returns
  -------
  int
      The position.

  Raises
  ------
  TypeError
      If ``value`` is not an integer, a bool included.
  ValueError
      If ``value`` is negative, or not below ``n_items``.
  """
  return _position(label, value, n_items, "item")


def examinee_position(label: str, value: object, n_examinees: int) -> int:
  """Return an examinee's row in a response matrix as an int, after checking that it is an integer in its range.

  Parameters
  ----------
  label : str
      The argument's name, for the message.
  value : object
      The row the caller passed.
  n_examinees : int
      The number of rows of the response matrix.

  Returns
  -------
  int
      The row.

  Raises
  ------
  TypeError
      If ``value`` is not an integer, a bool included.
  ValueError
      If ``value`` is negative, or not below ``n_examinees``.
  """
  return _position(label, value, n_examinees, "examinee")


def integer(label: str, value: object, what: str) -> int:
  """Return a number the caller passed as an int, after checking that it is an integer and not a bool.

  Parameters
  ----------
  label : str
      The argument's name, for the message.
  value : object
      The number the caller passed.
  what : str
      What the number counts or indexes, in the plural, for the message, such as ``"item positions"``.

  Returns
  -------
  int
      The number.

  Raises
  ------
  TypeError
      If ``value`` is not an integer, a bool included.
  """
  # bool is an int to operator.index, but a flag passed by mistake is not a number.
  if isinstance(value, (bool, numpy.bool_)):
    msg = f"{label} is {value!r}; {what} must be integers, not bools"
    raise TypeError(msg)
  try:
    return operator.index(value)  # ty: ignore[invalid-argument-type]
  except TypeError:
    # NumPy would index with a float such as 3.7 as position 3.
    msg = f"{label} is {value!r}; {what} must be integers"
    raise TypeError(msg) from None


def _position(label: str, value: object, size: int, kind: str) -> int:
  """Return a position among ``size`` items or examinees as an int, after checking that it is an integer in range."""
  position = integer(label, value, f"{kind} positions")
  # NumPy would read a negative position as one counted from the end.
  if not 0 <= position < size:
    msg = f"{label} is {position}; {kind} positions must be between 0 and {size - 1}"
    raise ValueError(msg)
  return position


def check_level(level: float) -> float:
  """Return the confidence level of an interval, after checking that it lies strictly between 0 and 1.

  Parameters
  ----------
  level : float
      The level the caller passed, such as 0.95 for 95% intervals.

  Returns
  -------
  float
      The level.

  Raises
  ------
  ValueError
      If ``level`` is not strictly between 0 and 1, or is NaN.
  """
  if not 0 < level < 1:
    msg = f"level is {level}; a confidence level must lie strictly between 0 and 1"
    raise ValueError(msg)
  return level


def reference_style(ax: Axes) -> tuple[ColorType, float]:
  """Return the colour and width of the axes' spines, for the reference lines a plot draws behind its data.

  Parameters
  ----------
  ax : matplotlib.axes.Axes
      The axes the lines go on, whose style they follow.

  Returns
  -------
  tuple[matplotlib.typing.ColorType, float]
      The colour and the width of a line.
  """
  spine = ax.spines["left"]
  return spine.get_edgecolor(), spine.get_linewidth()


class Corner(StrEnum):
  """The corner of the axes :py:func:`text_box` writes in.

  Attributes
  ----------
  UPPER_LEFT
      The upper left corner.
  UPPER_RIGHT
      The upper right corner.
  LOWER_RIGHT
      The lower right corner.
  """

  UPPER_LEFT = "upper left"
  UPPER_RIGHT = "upper right"
  LOWER_RIGHT = "lower right"


def text_box(ax: Axes, text: str, corner: Corner = Corner.UPPER_LEFT) -> None:
  """Write ``text`` in a box in a corner of the axes, in the axes' face colour and the reference lines' colour.

  The box takes its colours from the axes, so it follows the caller's style.

  Parameters
  ----------
  ax : matplotlib.axes.Axes
      The axes to write on.
  text : str
      The text, which may hold mathtext between dollar signs.
  corner : Corner, optional
      The corner. Default is the upper left one.
  """
  match corner:
    case Corner.UPPER_LEFT:
      xy, horizontal, vertical = (0.02, 0.97), "left", "top"
    case Corner.UPPER_RIGHT:
      xy, horizontal, vertical = (0.98, 0.97), "right", "top"
    case Corner.LOWER_RIGHT:
      xy, horizontal, vertical = (0.98, 0.03), "right", "bottom"
    case _:
      assert_never(corner)
  ax.annotate(
    text,
    bbox={"facecolor": ax.get_facecolor(), "edgecolor": reference_style(ax)[0]},
    xy=xy,
    xycoords="axes fraction",
    ha=horizontal,
    va=vertical,
    multialignment="left",
  )


def equal_scales(ax: Axes) -> None:
  """Give the axes' x and y equal scales: by their limits, or by the box's shape when they share both with other axes.

  matplotlib equalizes the scales by the limits only on axes that share at most one of x and y, and raises when it
  draws axes that share both.

  Parameters
  ----------
  ax : matplotlib.axes.Axes
      The axes whose scales are made equal.
  """
  shared = all(len(group.get_siblings(ax)) > 1 for group in (ax.get_shared_x_axes(), ax.get_shared_y_axes()))
  ax.set_aspect("equal", adjustable="box" if shared else "datalim")


def name_points(ax: Axes, x: FloatArray, y: FloatArray, names: Sequence[str]) -> None:
  """Write each name to the right of its point, as plain text, so that a dollar sign in a name prints as itself.

  Parameters
  ----------
  ax : matplotlib.axes.Axes
      The axes the points are on.
  x, y : numpy.ndarray
      The points' coordinates.
  names : Sequence[str]
      The name of each point.
  """
  for x_value, y_value, name in zip(x, y, names, strict=True):
    ax.annotate(name, (x_value, y_value), xytext=(4, 0), textcoords="offset points", va="center", parse_math=False)


def label_items(ax: Axes, positions: IntArray, names: Sequence[str], *, on_y: bool = False) -> None:
  """Tick an axis at ``positions`` with the ``names`` of the items there, or at whole numbers if there are many.

  Names are written as given: on the x axis vertically, so that long ones fit, and on the y axis across. With more
  than 30 names, matplotlib picks the ticks among the whole numbers, which also holds in a view zoomed in to a few
  positions.

  Parameters
  ----------
  ax : matplotlib.axes.Axes
      The axes whose axis is ticked.
  positions : numpy.ndarray
      The position of each item along the axis.
  names : Sequence[str]
      The name of each item.
  on_y : bool, optional
      Whether to tick the y axis. Default is False, which ticks the x axis.
  """
  axis = ax.yaxis if on_y else ax.xaxis
  if len(names) <= _MAX_NAMED_TICKS:
    axis.set_ticks(positions, names, rotation=0 if on_y else 90, parse_math=False)
  else:
    integer_ticks(axis)


def number_correct_axis(ax: Axes, n_items: int) -> None:
  """Label the x axis as the number correct, ticked at whole numbers from 0 to ``n_items`` and at none beyond.

  The axis reaches half a unit past each end, so that a bar or a dot at 0 or at ``n_items`` fits and no whole number
  past them gets a tick.

  Parameters
  ----------
  ax : matplotlib.axes.Axes
      The axes whose x axis counts numbers correct.
  n_items : int
      The number of items, the highest number correct.
  """
  integer_ticks(ax.xaxis)
  ax.set_xlim(-_NUMBER_CORRECT_MARGIN, n_items + _NUMBER_CORRECT_MARGIN)
  ax.set_xlabel("Number correct")


def integer_ticks(axis: Axis) -> None:
  """Have matplotlib pick an axis's ticks among the whole numbers, as for numbers correct or item positions.

  Parameters
  ----------
  axis : matplotlib.axis.Axis
      The axis to tick.
  """
  axis.set_major_locator(MaxNLocator(integer=True))
