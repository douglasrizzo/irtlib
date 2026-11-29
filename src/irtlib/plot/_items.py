"""Plots of items: their characteristic and information curves, and a calibrated item's confidence envelope."""

from enum import StrEnum
from typing import assert_never

import numpy
import numpy.typing as npt
from matplotlib.axes import Axes
from scipy.special import expit, logit

from .. import irt
from ..bank import ItemBank, _generated_names
from ..calibration import Calibration
from ..typing import BoolArray, FloatArray
from ._common import (
  HALF_WIDTH,
  POINTS,
  Corner,
  ability_grid,
  as_bank,
  check_level,
  integer,
  item_position,
  prepare_axes,
  text_box,
)


class Curve(StrEnum):
  """The curves :py:func:`item_curve` draws.

  Attributes
  ----------
  ICC
      The item characteristic curve, the probability of a correct response against ability.
  IIC
      The item information curve, the item's information against ability.
  """

  ICC = "icc"
  IIC = "iic"


def item_curve(  # noqa: PLR0913 - items and item, the curve, its abilities and two marks, every plot's ax, title, label
  items: ItemBank | FloatArray,
  item: int,
  *,
  kind: Curve | str = Curve.ICC,
  theta: npt.ArrayLike | None = None,
  max_info: bool = True,
  parameters: bool = True,
  ax: Axes | None = None,
  title: str | None = None,
  label: str | None = None,
) -> Axes:
  r"""Plot one item's characteristic curve or its information curve.

  The curve spans four units of ability on each side of the item's difficulty, and the information curve also four on
  each side of its peak, unless ``theta`` gives the abilities. It is labelled with the item's name for a legend. A box
  in the upper corner over the curve's lower end gives the item's name and parameters, to three significant digits.
  Both curves of an item go on two axes that share the ability axis, one call each, as the first example shows.

  .. plot::
      :filename-prefix: item_curve-both
      :caption: One item's characteristic curve above and its information curve below. The dot marks the peak.

      import matplotlib.pyplot as plt
      from irtlib import ItemBank
      from irtlib.plot import item_curve

      items = ItemBank.generate(1, "3PL", rng=7)
      fig, (top, bottom) = plt.subplots(2, 1, sharex=True)
      item_curve(items, 0, ax=top)
      item_curve(items, 0, kind="iic", parameters=False, ax=bottom)
      plt.show()

  .. plot::
      :filename-prefix: item_curve-items
      :caption: The characteristic curves of four items above and their information curves below, on one range.

      import matplotlib.pyplot as plt
      import numpy
      from irtlib import ItemBank
      from irtlib.plot import item_curve

      items = ItemBank.generate(4, "3PL", rng=2)
      theta = numpy.linspace(-4, 4, 161)
      fig, (top, bottom) = plt.subplots(2, 1, sharex=True)
      for item in range(items.n_items):
          item_curve(items, item, theta=theta, parameters=False, ax=top)
          item_curve(items, item, kind="iic", theta=theta, max_info=False, parameters=False, ax=bottom)
      top.legend()
      plt.show()

  .. plot::
      :filename-prefix: item_curve-recovered
      :caption: The characteristic curve of a three-parameter item, and the curve of the two-parameter model calibrated
          from 1,000 examinees' responses to it and nine other items.

      import matplotlib.pyplot as plt
      import numpy
      from irtlib import ItemBank
      from irtlib.drawing import draw_responses
      from irtlib.mml import MMLCalibrator
      from irtlib.plot import item_curve

      generating = ItemBank.generate(10, "3PL", rng=3)
      abilities = numpy.random.default_rng(4).normal(size=1000)
      calibration = MMLCalibrator("2PL").calibrate(draw_responses(abilities, generating.items, rng=5))
      theta = numpy.linspace(-4, 4, 161)
      ax = item_curve(generating, 9, theta=theta, parameters=False, label="Generating, 3PL")
      item_curve(calibration.items, 9, theta=theta, parameters=False, ax=ax, label="Calibrated, 2PL")
      ax.legend()
      plt.show()

  Parameters
  ----------
  items : irtlib.ItemBank or numpy.ndarray
      The items, as a bank, whose names label them, or as an item matrix, whose items are named by position.
  item : int
      The item's position in ``items``; ``ItemBank.index(name)`` gives the position of a named item.
  kind : Curve or str, optional
      The curve: ``Curve.ICC`` or ``"icc"`` for the characteristic curve, the default, ``Curve.IIC`` or ``"iic"`` for
      the information curve.
  theta : array-like or None, optional
      The abilities to draw the curve at, at least two, finite and increasing. Default is None, which spans the item as
      described above.
  max_info : bool, optional
      Whether to mark the ability at which the item gives the most information with a dot, on the information curve
      only, and when ``theta`` is given only if that ability lies within it, its ends included. Default is True.
  parameters : bool, optional
      Whether to write the item's name and parameters in a box. Default is True.
  ax : matplotlib.axes.Axes or None, optional
      The axes to draw on. Default is None, which draws on the axes of a new figure.
  title : str or None, optional
      The plot title. Default is None, which sets none.
  label : str or None, optional
      The curve's label, for a legend. Default is None, which labels it with the item's name.

  Returns
  -------
  matplotlib.axes.Axes
      The axes the curve is on.

  Raises
  ------
  TypeError
      If ``item`` is not an integer, or ``theta`` holds values that are not real numbers, bools included, before any
      figure is created.
  ValueError
      If ``items`` is not a valid item matrix, ``item`` is not a position in it, ``kind`` is not a :py:class:`Curve`
      or one of its values, or ``theta`` is not a one-dimensional array of at least two finite and increasing
      abilities, before any figure is created.
  """
  items = as_bank(items)
  item = item_position("item", item, items.n_items)
  kind = Curve(kind)
  row = items.items[[item]]
  peak = float(irt.max_info_theta(row)[0])
  if theta is None:
    # The information of a flat item with a guessing parameter peaks far from its difficulty, so its curve spans both.
    centres = (items.difficulty[item],) if kind is Curve.ICC else (items.difficulty[item], peak)
    grid = numpy.linspace(min(centres) - HALF_WIDTH, max(centres) + HALF_WIDTH, POINTS)
  else:
    grid = ability_grid(theta)
  label = items.names[item] if label is None else label
  ax = prepare_axes(ax, title)

  match kind:
    case Curve.ICC:
      values = irt.icc(grid, row)[:, 0]
      ax.plot(grid, values, label=label)
      ax.set_ylabel(r"$P(\theta)$")
    case Curve.IIC:
      values = irt.information(grid, row)[:, 0]
      (line,) = ax.plot(grid, values, label=label)
      ax.set_ylabel(r"$I(\theta)$")
      # A dot beyond the end of the curve would mark a peak the curve does not show.
      if max_info and grid[0] <= peak <= grid[-1]:
        ax.plot(peak, irt.information(peak, row)[0], "o", color=line.get_color(), label="Maximum information")
    case _:
      assert_never(kind)

  ax.set_xlabel(r"$\theta$")
  if parameters:
    _annotate(ax, items.names[item], row[0], left=values[0] <= values[-1])
  return ax


def _annotate(ax: Axes, name: str, parameters: FloatArray, *, left: bool) -> None:
  """Write the item's name and parameters, to three significant digits, in a box in an upper corner of the axes.

  The corner is the left one with ``left`` and the right one otherwise, the one over the curve's lower end: a curve
  keeps clear of it while it falls toward that end, as a characteristic curve does toward the left and an information
  curve toward the side away from its peak.
  """
  a, b, c, d = parameters
  # The parameters are mathtext, so a dollar sign in the name would pair up with theirs.
  shown = name.replace("$", r"\$")
  text_box(
    ax,
    f"{shown}\n$a = {a:.3g}$\n$b = {b:.3g}$\n$c = {c:.3g}$\n$d = {d:.3g}$",
    Corner.UPPER_LEFT if left else Corner.UPPER_RIGHT,
  )


def item_envelope(  # noqa: PLR0913 - the calibration and the item, the abilities and the envelope's three settings, and every plot's ax, title, label
  calibration: Calibration,
  item: int,
  *,
  theta: npt.ArrayLike | None = None,
  level: float = 0.95,
  draws: int = 1000,
  rng: int | numpy.random.Generator | None = None,
  ax: Axes | None = None,
  title: str | None = None,
  label: str | None = None,
) -> Axes:
  r"""Plot an item's characteristic curve from a calibration, with a pointwise confidence envelope around it.

  The envelope at each ability spans the middle ``level`` of the curves of ``draws`` parameter sets drawn from the
  normal distribution of the item's estimates, between their percentiles there (:cite:t:`Patz1999a{p. 165}`). The sets
  are drawn on the slope, the intercept and the logits of the asymptotes, so that every drawn asymptote lies between 0
  and 1. The curve, labelled with the item's name, spans four units of ability on each side of its difficulty, unless
  ``theta`` gives the abilities; the envelope takes its colour and is labelled with ``level``.

  .. plot::
      :filename-prefix: item_envelope
      :caption: A three-parameter item calibrated from 2,000 examinees' responses to 20 items, with its 95% envelope.

      import matplotlib.pyplot as plt
      import numpy
      from irtlib import ItemBank
      from irtlib.drawing import draw_responses
      from irtlib.mml import MMLCalibrator, Priors
      from irtlib.plot import item_envelope

      items = ItemBank.generate(20, "3PL", rng=3)
      abilities = numpy.random.default_rng(4).normal(size=2000)
      calibrator = MMLCalibrator("3PL", priors=Priors(guessing=(-1.4, 0.5)))
      calibration = calibrator.calibrate(draw_responses(abilities, items.items, rng=5))
      ax = item_envelope(calibration, 1, rng=6)
      ax.legend(loc="upper left")
      plt.show()

  Parameters
  ----------
  calibration : irtlib.calibration.Calibration
      The calibration, with the covariance of each item's estimates.
  item : int
      The item's row in ``calibration.estimates``, its column in the response matrix.
  theta : array-like or None, optional
      The abilities to draw at, at least two, finite and increasing. Default is None, which spans the item as described
      above.
  level : float, optional
      The share of the drawn curves the envelope spans at each ability, strictly between 0 and 1. Default is 0.95.
  draws : int, optional
      The number of parameter sets drawn, at least one. Default is 1000.
  rng : int, numpy.random.Generator or None, optional
      Where the parameter sets are drawn from. None, the default, draws fresh randomness, so every call draws another
      envelope. An int seeds a new generator, so the same seed draws the same envelope. A generator is drawn from as
      is, and the call advances it.
  ax : matplotlib.axes.Axes or None, optional
      The axes to draw on. Default is None, which draws on the axes of a new figure.
  title : str or None, optional
      The plot title. Default is None, which sets none.
  label : str or None, optional
      The curve's label, for a legend. Default is None, which labels it with the item's name.

  Returns
  -------
  matplotlib.axes.Axes
      The axes the curve and its envelope are on.

  Raises
  ------
  TypeError
      If ``item`` or ``draws`` is not an integer, or ``theta`` holds values that are not real numbers, bools included,
      before any figure is created.
  ValueError
      If ``item`` is not a row of the calibration, the calibration has no covariances, the item's estimates are not an
      item's parameters, an estimated asymptote is 0 or 1, the covariance of its estimates is not positive definite,
      ``theta`` is not a one-dimensional array of at least two finite and increasing abilities, ``level`` is not
      strictly between 0 and 1, or ``draws`` is below one, before any figure is created.
  """
  row, covariance, position, name = _calibrated_item(calibration, item)
  grid = numpy.linspace(row[1] - HALF_WIDTH, row[1] + HALF_WIDTH, POINTS) if theta is None else ability_grid(theta)
  level = check_level(level)
  count = integer("draws", draws, "numbers of draws")
  if count < 1:
    msg = f"draws is {count}; the envelope is drawn from at least one parameter set"
    raise ValueError(msg)
  low, high = _envelope(
    row, covariance, grid, level, count, rng=numpy.random.default_rng(rng), shown=f"{position} ({name})"
  )

  ax = item_curve(
    row[numpy.newaxis], 0, theta=grid, parameters=False, ax=ax, title=title, label=name if label is None else label
  )
  ax.fill_between(
    grid, low, high, color=ax.get_lines()[-1].get_color(), alpha=0.2, linewidth=0, label=f"{100 * level:g}% envelope"
  )
  return ax


def _calibrated_item(calibration: Calibration, item: object) -> tuple[FloatArray, FloatArray, int, str]:
  """Return a calibrated item's estimates, their covariance, its row and its name, after checking that it has both."""
  n_items = calibration.estimates.shape[0]
  position = item_position("item", item, n_items)
  # the name the item has in calibration.items, a bank of the items with valid estimates
  name = _generated_names(n_items)[position]
  if calibration.covariances is None:
    msg = "the calibration has no covariances, which the envelope is drawn from"
    raise ValueError(msg)
  row = calibration.estimates[position]
  try:
    # the checks of a bank: finite parameters, with a > 0 and 0 <= c < d <= 1
    ItemBank(row[numpy.newaxis], names=[name])
  except ValueError as error:
    msg = f"item is {position} ({name}), whose estimates {row.tolist()} are not an item's parameters"
    raise ValueError(msg) from error
  covariance = calibration.covariances[position]
  # An asymptote is drawn on its logit, which is infinite at 0 and 1.
  for column, symbol in ((2, "c"), (3, "d")):
    if numpy.isfinite(covariance[column, column]) and not 0 < row[column] < 1:
      msg = f"item is {position} ({name}), whose estimated {symbol} is {row[column]}; an estimated asymptote's envelope"
      msg += " is drawn on its logit, which needs it strictly between 0 and 1"
      raise ValueError(msg)
  return row, covariance, position, name


def _envelope(  # noqa: PLR0913 - the item, its covariance, the abilities, the level, the draws and their source, and its name
  row: FloatArray,
  covariance: FloatArray,
  grid: FloatArray,
  level: float,
  count: int,
  *,
  rng: numpy.random.Generator,
  shown: str,
) -> tuple[FloatArray, FloatArray]:
  """Return the lower and upper ends of the envelope at each ability of ``grid``, from ``count`` parameter sets."""
  centre, block, estimated = _logit_scale(row, covariance)
  try:
    factor = numpy.linalg.cholesky(block)
  except numpy.linalg.LinAlgError:
    factor = None
  if factor is None or not numpy.isfinite(factor).all():
    msg = f"item is {shown}; the covariance of its estimates is not positive definite, so no envelope can be drawn"
    raise ValueError(msg)
  drawn = numpy.tile(centre, (count, 1))
  drawn[:, estimated] += rng.standard_normal((count, factor.shape[0])) @ factor.T
  # Back from the slope, the intercept and the logits to a, b, c and d; a parameter not estimated keeps its value. A
  # slope with a large standard error is drawn below 0 at times, as its normal distribution has it: a falling curve.
  slope = drawn[:, 0]
  difficulty = -drawn[:, 1] / slope if estimated[1] else numpy.full(count, row[1])
  guessing = expit(drawn[:, 2]) if estimated[2] else numpy.full(count, row[2])
  upper = expit(drawn[:, 3]) if estimated[3] else numpy.full(count, row[3])
  curves = irt.icc(grid, numpy.column_stack([slope, difficulty, guessing, upper]))
  # The percentiles of the curves at each ability (Patz & Junker, 1999a, p. 165). mirt's itemplot(CE = TRUE) draws a
  # wider band: the extremes of the draws whose normal density lies between its alpha/2 and 1 - alpha/2 quantiles
  # (R/itemplot.internal.R:218-240).
  low, high = numpy.quantile(curves, [(1 - level) / 2, (1 + level) / 2], axis=1)
  return low, high


def _logit_scale(row: FloatArray, covariance: FloatArray) -> tuple[FloatArray, FloatArray, BoolArray]:
  """Return an item's estimates on the slope, intercept and logits of c and d, their covariance, and which are free."""
  a, b, c, d = row
  estimated = numpy.isfinite(numpy.diagonal(covariance))
  # The inverse of the delta method that gives the covariance of a, b, c and d: the derivatives of the slope a, the
  # intercept -a b and the logits of c and d with respect to a, b, c and d, on the estimated parameters only, since a
  # fixed c of 0 has no logit.
  jacobian = numpy.zeros((4, 4))
  jacobian[0, 0] = 1.0
  jacobian[1, :2] = -b, -a
  with numpy.errstate(divide="ignore"):
    jacobian[[2, 3], [2, 3]] = numpy.where(estimated[2:], 1 / (row[2:] * (1 - row[2:])), 0.0)
  jacobian[~estimated] = 0.0
  with numpy.errstate(divide="ignore"):
    centre = numpy.array([a, -a * b, *numpy.where(estimated[2:], logit(numpy.array([c, d])), 0.0)])
  scaled = jacobian @ numpy.where(numpy.outer(estimated, estimated), covariance, 0.0) @ jacobian.T
  return centre, scaled[numpy.ix_(estimated, estimated)], estimated
