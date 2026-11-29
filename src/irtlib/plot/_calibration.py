"""Plots of calibration diagnostics: how close the estimates are to the truth, how precise, and how they converged."""

from enum import StrEnum
from typing import assert_never

import numpy
import numpy.typing as npt
from matplotlib.axes import Axes
from scipy.special import ndtri

from ..bank import ItemBank, _generated_names
from ..calibration import Calibration
from ..mcmc import MCMCCalibration
from ..typing import FloatArray, IntArray
from ._common import (
  abilities,
  as_bank,
  check_level,
  equal_scales,
  integer_ticks,
  item_position,
  label_items,
  name_points,
  prepare_axes,
  reference_style,
)


class Parameter(StrEnum):
  """The item parameter a plot of a calibration draws.

  Attributes
  ----------
  A
      The discrimination :math:`a`.
  B
      The difficulty :math:`b`.
  C
      The guessing parameter :math:`c`.
  D
      The upper asymptote :math:`d`.
  """

  A = "a"
  B = "b"
  C = "c"
  D = "d"


def parameter_recovery(  # noqa: PLR0913 - the calibration and the true items, the parameter and the level, and every plot's ax, title, label
  calibration: Calibration,
  true_items: ItemBank | FloatArray,
  *,
  parameter: Parameter | str = Parameter.B,
  level: float = 0.95,
  ax: Axes | None = None,
  title: str | None = None,
  label: str | None = None,
) -> Axes:
  """Plot each item's estimate of one parameter against its true value, with a confidence interval, as in a simulation.

  Each item is a dot at its true and estimated values, with a bar of k standard errors each side, k the standard normal
  quantile of (1 + ``level``) / 2, against the identity line on equal scales, as in Figure 4.3b of
  :cite:t:`Wright1982` (p. 74). Items whose interval misses the truth are named; those without a finite estimate and
  standard error are left out.

  .. plot::
      :filename-prefix: parameter_recovery
      :caption: The difficulties of a 2PL calibration of 1,000 simulated examinees against those they were drawn from.

      import matplotlib.pyplot as plt
      import numpy
      from irtlib import ItemBank
      from irtlib.drawing import draw_responses
      from irtlib.mml import MMLCalibrator
      from irtlib.plot import parameter_recovery

      bank = ItemBank.generate(20, "2PL", rng=2)
      responses = draw_responses(numpy.random.default_rng(1).normal(size=1000), bank.items, rng=3)
      parameter_recovery(MMLCalibrator("2PL").calibrate(responses), bank)
      plt.show()

  Parameters
  ----------
  calibration : irtlib.calibration.Calibration
      The calibration, with standard errors.
  true_items : irtlib.ItemBank or numpy.ndarray
      The items the responses were drawn from, one per item of the calibration, in the same order, as a bank, whose
      names label them, or as an item matrix, whose items are named by position.
  parameter : Parameter or str, optional
      The parameter: ``"a"``, ``"b"``, the default, ``"c"`` or ``"d"``, or a :py:class:`Parameter`.
  level : float, optional
      The confidence level of each interval, strictly between 0 and 1. Default is 0.95.
  ax : matplotlib.axes.Axes or None, optional
      The axes to draw on. Default is None, which draws on the axes of a new figure.
  title : str or None, optional
      The plot title. Default is None, which sets none.
  label : str or None, optional
      The items' label, for a legend. Default is None, which sets none.

  Returns
  -------
  matplotlib.axes.Axes
      The axes the items are on.

  Raises
  ------
  ValueError
      If ``true_items`` is not a valid item matrix or holds another number of items than the calibration,
      ``parameter`` is not a :py:class:`Parameter` or one of its values, the calibration has no standard errors, no
      item with a finite estimate and standard error of the parameter, or one estimate shared by every item, as the
      1PL's slope, or ``level`` is not strictly between 0 and 1, before any figure is created.
  """
  bank = as_bank(true_items)
  if bank.n_items != calibration.estimates.shape[0]:
    msg = f"true_items holds {bank.n_items} items and the calibration {calibration.estimates.shape[0]}"
    raise ValueError(msg)
  parameter = Parameter(parameter)
  level = check_level(level)
  shown, estimates, reach = _estimates(calibration, parameter, level)
  truth = bank.items[shown, _column(parameter)]
  ax = prepare_axes(ax, title)

  edge, width = reference_style(ax)
  ax.axline((0, 0), slope=1, color=edge, linewidth=width)
  ax.errorbar(truth, estimates, yerr=reach, fmt="o", label=label)
  missed = numpy.abs(estimates - truth) > reach
  name_points(ax, truth[missed], estimates[missed], [bank.names[item] for item in shown[missed]])
  equal_scales(ax)
  ax.set_xlabel(f"True {_name(parameter)}")
  ax.set_ylabel(f"Estimated {_name(parameter)}")
  return ax


def item_estimates_ci(
  calibration: Calibration,
  *,
  parameter: Parameter | str = Parameter.B,
  level: float = 0.95,
  ax: Axes | None = None,
  title: str | None = None,
) -> Axes:
  """Plot each item's estimate of one parameter with its confidence interval, the items sorted by their estimates.

  Each item is a dot on its own row, the lowest estimate at the bottom, with a bar of k standard errors each side, k the
  standard normal quantile of (1 + ``level``) / 2. The ticks name the items by position, or past 30 number the rows,
  so each call needs axes of its own. Items without a finite estimate and standard error are left out.

  .. plot::
      :filename-prefix: item_estimates_ci
      :caption: The difficulties of a 2PL calibration of 20 items from 500 simulated examinees.

      import matplotlib.pyplot as plt
      import numpy
      from irtlib import ItemBank
      from irtlib.drawing import draw_responses
      from irtlib.mml import MMLCalibrator
      from irtlib.plot import item_estimates_ci

      bank = ItemBank.generate(20, "2PL", rng=2)
      responses = draw_responses(numpy.random.default_rng(1).normal(size=500), bank.items, rng=3)
      item_estimates_ci(MMLCalibrator("2PL").calibrate(responses))
      plt.show()

  Parameters
  ----------
  calibration : irtlib.calibration.Calibration
      The calibration, with standard errors.
  parameter : Parameter or str, optional
      The parameter: ``"a"``, ``"b"``, the default, ``"c"`` or ``"d"``, or a :py:class:`Parameter`.
  level : float, optional
      The confidence level of each interval, strictly between 0 and 1. Default is 0.95.
  ax : matplotlib.axes.Axes or None, optional
      The axes to draw on. Default is None, which draws on the axes of a new figure.
  title : str or None, optional
      The plot title. Default is None, which sets none.

  Returns
  -------
  matplotlib.axes.Axes
      The axes the items are on.

  Raises
  ------
  ValueError
      If ``parameter`` is not a :py:class:`Parameter` or one of its values, the calibration has no standard errors, no
      item with a finite estimate and standard error of the parameter, or one estimate shared by every item, as the
      1PL's slope, or ``level`` is not strictly between 0 and 1, before any figure is created.
  """
  parameter = Parameter(parameter)
  level = check_level(level)
  shown, estimates, reach = _estimates(calibration, parameter, level)
  order = numpy.argsort(estimates, kind="stable")
  rows = numpy.arange(shown.size)
  names = _generated_names(calibration.estimates.shape[0])
  ax = prepare_axes(ax, title)

  ax.errorbar(estimates[order], rows, xerr=reach[order], fmt="o")
  label_items(ax, rows, [names[item] for item in shown[order]], on_y=True)
  ax.set_ylabel("Item, from the lowest estimate to the highest")
  ax.set_xlabel(f"{_name(parameter).capitalize()}, with its {100 * level:g}% confidence interval")
  return ax


def estimator_bias(
  true_theta: npt.ArrayLike,
  theta: npt.ArrayLike,
  *,
  ax: Axes | None = None,
  title: str | None = None,
  label: str | None = None,
) -> Axes:
  r"""Plot the mean error of ability estimates at each true ability of a simulation, against a line at 0.

  The examinees are grouped by their true ability, and each group is a dot at its true ability and the mean of its
  estimates less that ability, the dots joined in order, as :cite:t:`Warm1989` (pp. 431, 433, Figure 1) plot the
  error of each estimator over 1,000 examinees at each of 17 abilities. One call draws one estimator; several on one
  axes compare, each with its label.

  .. plot::
      :filename-prefix: estimator_bias
      :caption: The ML, WLE and EAP estimates of 600 examinees at each of 11 abilities on a 20-item 2PL test.

      import matplotlib.pyplot as plt
      import numpy
      from irtlib import ItemBank
      from irtlib.ability import expected_a_posteriori, maximum_likelihood, weighted_likelihood
      from irtlib.drawing import draw_responses
      from irtlib.plot import estimator_bias

      items = ItemBank.generate(20, "2PL", rng=2).items
      true_theta = numpy.repeat(numpy.linspace(-2.5, 2.5, 11), 600)
      responses = draw_responses(true_theta, items, rng=3)
      fig, ax = plt.subplots()
      estimator_bias(true_theta, maximum_likelihood(responses, items, bounds=(-6, 6)).theta, ax=ax, label="ML")
      estimator_bias(true_theta, weighted_likelihood(responses, items).theta, ax=ax, label="WLE")
      estimator_bias(true_theta, expected_a_posteriori(responses, items).theta, ax=ax, label="EAP")
      ax.legend()
      plt.show()

  Parameters
  ----------
  true_theta : array_like
      Each examinee's true ability, finite, the same for every examinee of a group, as in a simulation that draws many
      examinees at each of a few abilities.
  theta : array_like
      Each examinee's ability estimate, in the same order, finite, such as the ``theta`` of an
      :py:class:`~irtlib.ability.AbilityEstimates` from bounded maximum likelihood.
  ax : matplotlib.axes.Axes or None, optional
      The axes to draw on. Default is None, which draws on the axes of a new figure.
  title : str or None, optional
      The plot title. Default is None, which sets none.
  label : str or None, optional
      The estimator's label, for a legend. Default is None, which sets none.

  Returns
  -------
  matplotlib.axes.Axes
      The axes the mean errors are on.

  Raises
  ------
  TypeError
      If ``true_theta`` or ``theta`` holds anything but numbers, before any figure is created.
  ValueError
      If ``true_theta`` and ``theta`` are not one-dimensional arrays of the same length, at least one, of finite
      numbers, before any figure is created.
  """
  truth = abilities(true_theta, label="true_theta")
  estimates = abilities(theta, truth.size)
  levels, groups = numpy.unique(truth, return_inverse=True)
  errors = numpy.bincount(groups, weights=estimates - truth) / numpy.bincount(groups)
  ax = prepare_axes(ax, title)

  edge, width = reference_style(ax)
  ax.axhline(0, color=edge, linewidth=width)
  ax.plot(levels, errors, "o-", label=label)
  ax.set_xlabel(r"True ability $\theta$")
  ax.set_ylabel(r"Mean error $\hat\theta - \theta$")
  return ax


def convergence(
  calibration: Calibration,
  *,
  ax: Axes | None = None,
  title: str | None = None,
  label: str | None = None,
) -> Axes:
  """Plot a calibration's log-likelihood after each cycle of its algorithm, the cycles joined in order.

  Each dot is one of the calibration's ``log_likelihoods`` at its cycle, from cycle 1, as :cite:t:`Varadhan2004`
  (p. 60, Figure 5) plot the log-likelihood of EM and of its accelerations against the number of EM steps evaluated.
  One call draws one calibration; several on one axes compare, each with its label.

  .. plot::
      :filename-prefix: convergence
      :caption: The marginal log-likelihood of a 2PL calibration by plain EM and by EM accelerated with SQUAREM.

      import matplotlib.pyplot as plt
      import numpy
      from irtlib import ItemBank
      from irtlib.drawing import draw_responses
      from irtlib.mml import MMLCalibrator
      from irtlib.plot import convergence

      bank = ItemBank.generate(20, "2PL", rng=2)
      responses = draw_responses(numpy.random.default_rng(1).normal(size=1000), bank.items, rng=3)
      ax = convergence(MMLCalibrator("2PL", acceleration="none").calibrate(responses), label="EM")
      convergence(MMLCalibrator("2PL").calibrate(responses), ax=ax, label="SQUAREM")
      ax.legend()
      plt.show()

  Parameters
  ----------
  calibration : irtlib.calibration.Calibration
      The calibration, by any method.
  ax : matplotlib.axes.Axes or None, optional
      The axes to draw on. Default is None, which draws on the axes of a new figure.
  title : str or None, optional
      The plot title. Default is None, which sets none.
  label : str or None, optional
      The calibration's label, for a legend. Default is None, which sets none.

  Returns
  -------
  matplotlib.axes.Axes
      The axes the log-likelihoods are on.

  Raises
  ------
  ValueError
      If the calibration stopped before its first cycle, so that it has no log-likelihood to draw, before any figure is
      created.
  """
  values = calibration.log_likelihoods
  # joint maximum likelihood can stop before its first cycle, which leaves the history empty
  if not values.size:
    msg = "the calibration stopped before its first cycle, so it has no log-likelihood after a cycle to plot"
    raise ValueError(msg)
  ax = prepare_axes(ax, title)

  ax.plot(numpy.arange(1, values.size + 1), values, "o-", label=label)
  integer_ticks(ax.xaxis)
  ax.set_xlabel("Cycle")
  ax.set_ylabel(f"{calibration.likelihood.capitalize()} log-likelihood")
  return ax


def mcmc_trace(
  calibration: MCMCCalibration,
  item: int,
  *,
  parameter: Parameter | str = Parameter.B,
  ax: Axes | None = None,
  title: str | None = None,
  label: str | None = None,
) -> Axes:
  """Plot the draws of one item parameter from every chain of a Markov chain Monte Carlo calibration, by iteration.

  Each chain is a line of its draws kept after the burn-in, at the iterations that drew them, in the next colour of the
  style's cycle, as :cite:t:`Kim2007` plot a chain's history (p. 43, Figure 2; p. 45, Figure 3) and read convergence
  from the overlap of several chains' histories (p. 42).

  .. plot::
      :filename-prefix: mcmc_trace
      :caption: The difficulty of one item of a 2PL calibration by three chains of 2,000 iterations, the first 1,000
          the burn-in.

      import matplotlib.pyplot as plt
      import numpy
      from irtlib import ItemBank
      from irtlib.drawing import draw_responses
      from irtlib.mcmc import MCMCCalibrator
      from irtlib.mml import Priors
      from irtlib.plot import mcmc_trace

      bank = ItemBank.generate(10, "2PL", rng=2)
      responses = draw_responses(numpy.random.default_rng(1).normal(size=300), bank.items, rng=3)
      calibrator = MCMCCalibrator(priors=Priors(slope=(0.0, 0.5), intercept=(0.0, 2.0)), chains=3, iterations=2000)
      ax = mcmc_trace(calibrator.calibrate(responses, rng=4), 0)
      ax.legend()
      plt.show()

  Parameters
  ----------
  calibration : irtlib.mcmc.MCMCCalibration
      The calibration, with its chains' draws.
  item : int
      The item's position in the calibration.
  parameter : Parameter or str, optional
      The parameter: ``"a"``, ``"b"``, the default, ``"c"`` or ``"d"``, or a :py:class:`Parameter`.
  ax : matplotlib.axes.Axes or None, optional
      The axes to draw on. Default is None, which draws on the axes of a new figure.
  title : str or None, optional
      The plot title. Default is None, which sets none.
  label : str or None, optional
      The chains' label, for a legend, which each chain's number follows. Default is None, which labels the chains
      "chain 1", "chain 2" and so on.

  Returns
  -------
  matplotlib.axes.Axes
      The axes the chains are on.

  Raises
  ------
  TypeError
      If ``calibration`` is not an :py:class:`~irtlib.mcmc.MCMCCalibration`, or ``item`` is not an integer, a bool
      included, before any figure is created.
  ValueError
      If ``item`` is not a position in the calibration, or ``parameter`` is not a :py:class:`Parameter` or one of its
      values, or one the calibration does not draw, which has no standard error, before any figure is created.
  """
  if not isinstance(calibration, MCMCCalibration):
    msg = f"calibration is a {type(calibration).__name__}; a trace needs the draws of an MCMCCalibration"
    raise TypeError(msg)
  n_items = calibration.estimates.shape[0]
  item = item_position("item", item, n_items)
  parameter = Parameter(parameter)
  column = _column(parameter)
  # a parameter the model does not draw keeps its value in every draw, and has no standard error; one whose chains
  # never moved has a standard error of 0, and its trace shows them stuck
  errors = calibration.standard_errors
  if errors is not None and numpy.isnan(errors[item, column]):
    msg = f"the calibration does not draw the {_name(parameter)} of item {item}"
    raise ValueError(msg)
  draws = calibration.draws[:, :, item, column]
  iterations = calibration.burn_in + 1 + numpy.arange(draws.shape[1])
  ax = prepare_axes(ax, title)

  for chain, values in enumerate(draws, start=1):
    ax.plot(iterations, values, label=f"chain {chain}" if label is None else f"{label}, chain {chain}")
  integer_ticks(ax.xaxis)
  ax.set_xlabel("Iteration")
  ax.set_ylabel(f"{_name(parameter).capitalize()} of {_generated_names(n_items)[item]}")
  return ax


def _estimates(calibration: Calibration, parameter: Parameter, level: float) -> tuple[IntArray, FloatArray, FloatArray]:
  """Return the items with a finite estimate and standard error, their estimates, and their intervals' half-widths."""
  standard_errors = calibration.standard_errors
  if standard_errors is None:
    msg = "the calibration has no standard errors, which the confidence intervals are built from"
    raise ValueError(msg)
  column = _column(parameter)
  estimates, errors = calibration.estimates[:, column], standard_errors[:, column]
  shown = numpy.flatnonzero(numpy.isfinite(estimates) & numpy.isfinite(errors))
  if not shown.size:
    msg = f"no item has a finite estimate and standard error of {parameter}; the calibration does not estimate it"
    raise ValueError(msg)
  # a parameter shared by every item, as the 1PL's slope, repeats its one estimate and standard error in every row,
  # so items equal in both are taken for one shared parameter
  if shown.size > 1 and numpy.ptp(estimates[shown]) == 0 and numpy.ptp(errors[shown]) == 0:
    msg = (
      f"every item has the estimate {estimates[shown[0]]:.4g} of {parameter}, with standard error "
      f"{errors[shown[0]]:.4g}: the calibration shares one {parameter} among the items, and has none of each item's"
    )
    raise ValueError(msg)
  return shown, estimates[shown], ndtri((1 + level) / 2) * errors[shown]


def _column(parameter: Parameter) -> int:
  """Return the column of an item matrix that holds the parameter."""
  return list(Parameter).index(parameter)


def _name(parameter: Parameter) -> str:
  """Return the parameter's name and symbol, for an axis label."""
  match parameter:
    case Parameter.A:
      return "discrimination $a$"
    case Parameter.B:
      return "difficulty $b$"
    case Parameter.C:
      return "guessing parameter $c$"
    case Parameter.D:
      return "upper asymptote $d$"
    case _:
      assert_never(parameter)
