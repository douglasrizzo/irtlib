"""Tests for the plots of calibration diagnostics in irtlib.plot."""

import math
from collections.abc import Callable
from functools import partial

import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
import pytest
from matplotlib.axes import Axes
from matplotlib.container import ErrorbarContainer
from matplotlib.lines import AxLine, Line2D
from matplotlib.text import Annotation

from irtlib import ItemBank
from irtlib.ability import AbilityEstimates
from irtlib.calibration import Calibration, Likelihood
from irtlib.drawing import draw_responses
from irtlib.mcmc import MCMCCalibration, potential_scale_reduction
from irtlib.mml import MMLCalibrator
from irtlib.plot import Parameter, convergence, estimator_bias, item_estimates_ci, mcmc_trace, parameter_recovery
from irtlib.quadrature import QuadratureGrid
from irtlib.typing import FloatArray

# The standard normal quantile of 0.975, so 1.96 standard errors on each side of an estimate hold 95%, and the level
# whose quantile is exactly 2, Wright and Masters' k = 2.
K_95 = 1.959963984540054
LEVEL_OF_2 = math.erf(math.sqrt(2))


def _calibration(
  estimates: FloatArray,
  standard_errors: FloatArray | None,
  *,
  log_likelihoods: FloatArray | None = None,
  likelihood: Likelihood = Likelihood.CONDITIONAL,
) -> Calibration:
  """Return a calibration of the given estimates [a, b, c, d] and their standard errors, NaN where not estimated."""
  n_items = estimates.shape[0]
  covariances = None
  if standard_errors is not None:
    covariances = np.full((n_items, 4, 4), np.nan)
    covariances[:, range(4), range(4)] = np.square(standard_errors)
  history = np.zeros(1) if log_likelihoods is None else log_likelihoods
  return Calibration(
    estimates=estimates,
    items=None,
    covariances=covariances,
    log_likelihood=float(history[-1]) if history.size else 0.0,
    log_likelihoods=history,
    likelihood=likelihood,
    n_parameters=n_items,
    item_parameters=np.ones(n_items, dtype=int),
    converged=True,
    change=0.0,
    grid=QuadratureGrid.uniform(5) if likelihood is Likelihood.MARGINAL else None,
    abilities=(
      AbilityEstimates(np.zeros(1), np.ones(1), np.ones(1, dtype=int), np.zeros(1, dtype=bool), ((),))
      if likelihood is Likelihood.JOINT
      else None
    ),
  )


def _x(line: Line2D) -> FloatArray:
  """Return a line's x coordinates as a float array."""
  return np.asarray(line.get_xdata(), dtype=float)


def _y(line: Line2D) -> FloatArray:
  """Return a line's y coordinates as a float array."""
  return np.asarray(line.get_ydata(), dtype=float)


def _errorbars(ax: Axes, *, horizontal: bool = False) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
  """Return the dots' x and y and the lower and upper ends of their bars, from the axes' one errorbar container."""
  (container,) = ax.containers
  assert isinstance(container, ErrorbarContainer)
  dots, _, (bars,) = container.lines
  ends = np.array(bars.get_segments())
  # a vertical bar's ends differ in y, a horizontal one's in x
  coordinate = 0 if horizontal else 1
  return _x(dots), _y(dots), ends[:, 0, coordinate], ends[:, 1, coordinate]


def _named(ax: Axes) -> list[tuple[str, tuple[float, float]]]:
  """Return the text and the point of each annotation on the axes, after checking that every text is one."""
  annotations = [text for text in ax.texts if isinstance(text, Annotation)]
  assert len(annotations) == len(ax.texts)
  return [(annotation.get_text(), (float(annotation.xy[0]), float(annotation.xy[1]))) for annotation in annotations]


# Four items, each parameter in its own range so that a plot reading another column shows it: a near 1, b near 0, c
# near 0.2 and d near 0.9. The true items are a bank whose second name holds a dollar sign; the estimates miss them by
# 0.198, 0.5, infinity and 0.3 in every column, with standard errors 0.1, 0.1, 0.1 and 0.3: 1.98, 5 and 1 standard
# errors. The third item's estimate is not finite, so it is left out.
TRUE = np.array([
  [1.0, -1.0, 0.20, 0.90],
  [1.2, 0.0, 0.21, 0.91],
  [1.4, 0.5, 0.22, 0.92],
  [1.6, 1.0, 0.23, 0.93],
])
TRUE_ITEMS = ItemBank(TRUE, names=["first", "$2 item", "third", "fourth"])
MISS = np.array([0.198, 0.5, np.inf, 0.3])
ESTIMATED = _calibration(TRUE + MISS[:, None], np.tile([0.1, 0.1, 0.1, 0.3], (4, 1)).T)


@pytest.mark.parametrize(
  ("parameter", "column"), [(Parameter.A, 0), (Parameter.B, 1), (Parameter.C, 2), (Parameter.D, 3)]
)
def test_parameter_recovery_draws_each_estimate_against_its_true_value_with_its_interval(
  parameter: Parameter, column: int
) -> None:
  """Each item with an estimate is a dot at its true value and its estimate, its bar 1.96 standard errors each side.

  The dots sit at the true values of the parameter's column and 0.198, 0.5 and 0.3 above them, the bars 0.196, 0.196
  and 0.588 on each side. Fails if the plot reads another column of the items or the estimates, puts the estimates on
  the x axis, builds the bars from the variances or from another quantile, or draws the item whose estimate is
  infinite.
  """
  ax = parameter_recovery(ESTIMATED, TRUE_ITEMS, parameter=parameter)
  x, y, lower, upper = _errorbars(ax)
  truth = TRUE[[0, 1, 3], column]

  np.testing.assert_allclose(x, truth)
  np.testing.assert_allclose(y, truth + np.array([0.198, 0.5, 0.3]))
  np.testing.assert_allclose(y - lower, K_95 * np.array([0.1, 0.1, 0.3]))
  np.testing.assert_allclose(upper - y, K_95 * np.array([0.1, 0.1, 0.3]))


@pytest.mark.parametrize(("parameter", "name"), [("a", "discrimination $a$"), (Parameter.D, "upper asymptote $d$")])
def test_parameter_recovery_names_the_parameter_on_both_axes(parameter: Parameter | str, name: str) -> None:
  """The axes read "True" and "Estimated" and the parameter's name, given as a member or as its letter.

  Fails if the letter is not read as its parameter, or the axes are labelled the other way round.
  """
  ax = parameter_recovery(ESTIMATED, TRUE_ITEMS, parameter=parameter)

  assert (ax.get_xlabel(), ax.get_ylabel()) == (f"True {name}", f"Estimated {name}")


@pytest.mark.parametrize(
  ("level", "named"),
  [(0.95, ["first", "$2 item"]), (LEVEL_OF_2, ["$2 item"]), (0.5, ["first", "$2 item", "fourth"])],
  ids=["95%", "k-of-2", "50%"],
)
def test_parameter_recovery_names_the_items_whose_interval_misses_the_truth(level: float, named: list[str]) -> None:
  """The items whose estimate lies more than k standard errors from their true value are named, as plain text.

  The first item misses by 1.98 standard errors, the second by 5 and the fourth by 1: at 95%, where k is 1.96, the
  first two are named; at k = 2 the second only; at 50%, where k is 0.674, all three. Fails if the items inside the
  interval are named, if k does not follow the level, if the names come from the item matrix's positions rather than
  the bank, or if a name's dollar sign starts mathtext.
  """
  ax = parameter_recovery(ESTIMATED, TRUE_ITEMS, level=level)
  rows = [TRUE_ITEMS.index(name) for name in named]

  assert _named(ax) == [(name, (TRUE[row, 1], TRUE[row, 1] + MISS[row])) for name, row in zip(named, rows, strict=True)]
  assert all(text.get_parse_math() is False for text in ax.texts)


def test_parameter_recovery_names_the_items_of_a_matrix_by_position() -> None:
  """True items given as a matrix are named item_0 and so on, by their position among every item.

  The second item has no estimate and the fourth misses by 10 standard errors. Fails if the names count only the items
  drawn, which would call the fourth item item_2.
  """
  estimates = TRUE.copy()
  estimates[1] = np.nan
  estimates[3, 1] += 1.0

  ax = parameter_recovery(_calibration(estimates, np.full((4, 4), 0.1)), TRUE)

  assert [name for name, _ in _named(ax)] == ["item_3"]


def test_parameter_recovery_draws_the_identity_line_in_the_axes_colour() -> None:
  """A line through (0, 0) of slope 1 marks perfect recovery, in the axes' colour, on axes of equal scales.

  The line takes the colour and width of the axes' spines, and the scales are equalized by the axes' limits. Fails if
  the line is missing, is a regression line, takes a colour of the style's cycle, which shifts the items' colour, or
  if a unit of the true values is drawn longer than a unit of the estimates.
  """
  with plt.style.context("dark_background"):
    ax = parameter_recovery(ESTIMATED, TRUE_ITEMS)
  (line,) = [line for line in ax.get_lines() if isinstance(line, AxLine)]
  spine = ax.spines["left"]

  assert (line.get_xy1(), line.get_slope()) == ((0, 0), 1)
  assert (line.get_color(), line.get_linewidth()) == (spine.get_edgecolor(), spine.get_linewidth())
  assert (ax.get_aspect(), ax.get_adjustable()) == (1, "datalim")


def test_parameter_recovery_draws_on_axes_that_share_both_scales() -> None:
  """Two calibrations side by side on axes that share x and y are drawn with equal scales, the boxes resized.

  Fails if the plot equalizes the scales by the limits, which matplotlib refuses for axes sharing both scales with a
  RuntimeError when the figure is drawn, far from the call.
  """
  figure, (left, right) = plt.subplots(1, 2, sharex=True, sharey=True)

  parameter_recovery(ESTIMATED, TRUE_ITEMS, ax=left)
  parameter_recovery(ESTIMATED, TRUE_ITEMS, ax=right)
  figure.canvas.draw()

  assert [(ax.get_aspect(), ax.get_adjustable()) for ax in (left, right)] == [(1, "box"), (1, "box")]


@pytest.mark.parametrize(
  ("true_items", "change", "message"),
  [
    (TRUE[:3], {}, "true_items holds 3 items and the calibration 4"),
    (TRUE, {"parameter": "e"}, "'e' is not a valid Parameter"),
  ],
  ids=["other-items", "unknown-parameter"],
)
def test_parameter_recovery_rejects_bad_input_before_drawing(
  true_items: FloatArray, change: dict[str, object], message: str
) -> None:
  """True items of another number, or a parameter that is none of a, b, c and d, raise before any figure exists.

  Fails if the plot pairs the estimates with the true values of other items by position, or leaves an empty figure
  open behind the error.
  """
  with pytest.raises(ValueError, match=message):
    parameter_recovery(ESTIMATED, true_items, **change)  # ty: ignore[invalid-argument-type]
  assert plt.get_fignums() == []


# Six items; from the lowest difficulty, items 1, 4, 0 and 3. The third has no estimate, and the sixth an infinite
# standard error, so both are left out.
ESTIMATES_B = np.array([0.5, -1.0, np.nan, 2.0, 0.0, 1.0])
ERRORS_B = np.array([0.1, 0.2, 0.3, 0.4, 0.5, np.inf])
RANKED = _calibration(
  np.column_stack([np.ones(6), ESTIMATES_B, np.zeros(6), np.ones(6)]),
  np.column_stack([np.full(6, np.nan), ERRORS_B, np.full(6, np.nan), np.full(6, np.nan)]),
)


@pytest.mark.parametrize(("level", "k"), [(0.95, K_95), (LEVEL_OF_2, 2.0)])
def test_item_estimates_ci_draws_the_items_in_order_of_their_estimates(level: float, k: float) -> None:
  """Each item with an estimate is a dot on a row of its own, the lowest estimate at the bottom, with its interval.

  The rows from 0 hold items 1, 4, 0 and 3, at -1, 0, 0.5 and 2, with bars of k times 0.2, 0.5, 0.1 and 0.4 on each
  side, k 1.96 at 0.95 and 2 at 0.9545. Fails if the items keep their order in the calibration, if the bars are
  vertical, if the bars are not k standard errors wide, or if the item without an estimate or the one with an infinite
  standard error takes a row.
  """
  ax = item_estimates_ci(RANKED, level=level)
  x, y, lower, upper = _errorbars(ax, horizontal=True)

  np.testing.assert_allclose(x, [-1.0, 0.0, 0.5, 2.0])
  np.testing.assert_allclose(y, np.arange(4))
  np.testing.assert_allclose(x - lower, k * np.array([0.2, 0.5, 0.1, 0.4]))
  np.testing.assert_allclose(upper - x, k * np.array([0.2, 0.5, 0.1, 0.4]))
  assert ax.get_xlabel() == f"Difficulty $b$, with its {100 * level:g}% confidence interval"


def test_item_estimates_ci_names_each_row_by_the_items_position() -> None:
  """The rows' ticks read item_1, item_4, item_0 and item_3, across, as the calibration's items name them.

  The axis says the rows run from the lowest estimate. Fails if the names follow the rows rather than the items on
  them, count only the items drawn, or are written vertically on the y axis, where they would run into one another.
  """
  ax = item_estimates_ci(RANKED)
  ticks = ax.get_yticklabels()

  np.testing.assert_allclose(ax.get_yticks(), np.arange(4))
  assert [tick.get_text() for tick in ticks] == ["item_1", "item_4", "item_0", "item_3"]
  assert {tick.get_rotation() for tick in ticks} == {0.0}
  assert ax.get_ylabel() == "Item, from the lowest estimate to the highest"


def test_item_estimates_ci_ticks_whole_numbers_past_thirty_items() -> None:
  """With 31 items, the rows' ticks are whole numbers chosen by matplotlib, not the names, even zoomed in to a few rows.

  Fails if every name of a long test is written on the axis, where they overlap, or if a view of rows 0 to 2.5 is
  ticked at halves, between the rows.
  """
  n_items = 31
  estimates = np.column_stack([np.ones(n_items), np.linspace(-2, 2, n_items), np.zeros(n_items), np.ones(n_items)])

  ax = item_estimates_ci(_calibration(estimates, np.full((n_items, 4), 0.1)))
  ax.set_ylim(0, 2.5)

  assert "item_00" not in [tick.get_text() for tick in ax.get_yticklabels()]
  np.testing.assert_array_equal(ax.get_yticks(), [0.0, 1.0, 2.0, 3.0])


def test_interval_plots_reject_the_slope_a_1pl_calibration_shares() -> None:
  """A marginal 1PL calibration's one slope, repeated in every item's row, raises in both plots; its difficulties draw.

  Fails if a real 1PL calibration's slope is drawn as one dot or row per item, all at the same estimate, because the
  plots look for a shared parameter in another form than the calibrator writes it.
  """
  bank = ItemBank.generate(5, "1PL", rng=2)
  responses = draw_responses(np.random.default_rng(1).normal(size=300), bank.items, rng=3)
  calibration = MMLCalibrator("1PL").calibrate(responses)
  plots: list[Callable[..., Axes]] = [
    partial(parameter_recovery, calibration, bank),
    partial(item_estimates_ci, calibration),
  ]

  for plot in plots:
    with pytest.raises(ValueError, match="the calibration shares one a among the items"):
      plot(parameter="a")
    assert len(_errorbars(plot(parameter="b"))[0]) == 5
    plt.close("all")


@pytest.mark.parametrize("plot", ["parameter_recovery", "item_estimates_ci"])
def test_interval_plots_draw_a_calibration_with_one_item_estimated(plot: str) -> None:
  """A calibration in which one item alone has an estimate draws that item, as nothing is shared with one item.

  Fails if one item's estimate, equal to itself, is taken for a parameter shared by every item.
  """
  estimates = TRUE.copy()
  estimates[1:] = np.nan

  ax = _INTERVALS[plot](_calibration(estimates, np.full((4, 4), 0.1)))

  assert len(_errorbars(ax)[0]) == 1


_INTERVALS: dict[str, Callable[..., Axes]] = {
  "parameter_recovery": lambda calibration, **options: parameter_recovery(calibration, TRUE, **options),
  "item_estimates_ci": item_estimates_ci,
}


@pytest.mark.parametrize("plot", list(_INTERVALS))
@pytest.mark.parametrize(
  ("calibration", "change", "message"),
  [
    (_calibration(TRUE, None), {}, "the calibration has no standard errors"),
    (
      _calibration(TRUE, np.tile([0.1, 0.1, np.nan, np.nan], (4, 1))),
      {"parameter": "c"},
      "no item has a finite estimate and standard error of c",
    ),
    (
      _calibration(np.column_stack([np.full(4, 1.3), TRUE[:, 1:]]), np.tile([0.05, 0.1, np.nan, np.nan], (4, 1))),
      {"parameter": "a"},
      "every item has the estimate 1.3 of a, with standard error 0.05: the calibration shares one a among the items",
    ),
    (ESTIMATED, {"level": 1.0}, "level is 1.0; a confidence level must lie strictly between 0 and 1"),
    (ESTIMATED, {"level": np.nan}, "level is nan; a confidence level must lie strictly between 0 and 1"),
  ],
  ids=["no-standard-errors", "parameter-not-estimated", "shared-slope", "level-of-one", "nan-level"],
)
def test_interval_plots_reject_a_calibration_without_intervals_before_drawing(
  plot: str, calibration: Calibration, change: dict[str, object], message: str
) -> None:
  """A calibration without standard errors, a parameter it does not estimate or shares, or a bad level raise first.

  Fails if a plot draws dots without bars, draws an empty plot of a 2PL's guessing parameters, draws the 1PL's one
  slope once per item, as items that each miss the truth or as rows of one interval, draws bars of infinite width at a
  level of 1, or leaves an empty figure open behind the error.
  """
  with pytest.raises(ValueError, match=message):
    _INTERVALS[plot](calibration, **change)
  assert plt.get_fignums() == []


def test_estimator_bias_draws_the_mean_error_at_each_true_ability() -> None:
  """The examinees, in no order, are grouped by true ability, and each group's mean error is a dot, the dots joined.

  At -1 the estimates -1.2 and -0.6 err by -0.2 and 0.4, a mean of 0.1; at 0 by 0; at 1 the estimates 1.5 and 0.9 err
  by 0.5 and -0.1, a mean of 0.2. Fails if the errors are grouped by row, if the mean estimate is drawn instead of the
  mean error, or if the dots are joined in the rows' order.
  """
  true_theta = [1.0, -1.0, 0.0, 1.0, -1.0]
  theta = [1.5, -1.2, 0.0, 0.9, -0.6]

  ax = estimator_bias(true_theta, theta, label="ML")
  (line,) = [line for line in ax.get_lines() if line.get_label() == "ML"]

  np.testing.assert_allclose(_x(line), [-1.0, 0.0, 1.0])
  np.testing.assert_allclose(_y(line), [0.1, 0.0, 0.2], atol=1e-15)
  assert (line.get_marker(), line.get_linestyle()) == ("o", "-")


def test_estimator_bias_draws_the_zero_line_in_the_axes_colour() -> None:
  """A line at a mean error of 0 marks an unbiased estimator, in the colour and width of the axes' spines.

  Fails if the line is missing or drawn elsewhere, or if it takes a colour of the style's cycle, which would give the
  estimators drawn after it other colours than they get alone.
  """
  with plt.style.context("dark_background"):
    ax = estimator_bias([0.0, 1.0], [0.5, 1.0])
  zero = [line for line in ax.get_lines() if str(line.get_label()).startswith("_") and np.ptp(_y(line)) == 0]
  spine = ax.spines["left"]

  assert [float(_y(line)[0]) for line in zero] == [0.0]
  assert (zero[0].get_color(), zero[0].get_linewidth()) == (spine.get_edgecolor(), spine.get_linewidth())


@pytest.mark.parametrize(
  ("true_theta", "theta", "error", "message"),
  [
    ([0.0, 1.0], [0.0], ValueError, r"theta must hold one ability per examinee, 2, got 1"),
    ([0.0, 1.0], [0.0, np.inf], ValueError, r"theta\[1\] is inf; abilities must be finite numbers"),
    ([np.nan, 1.0], [0.0, 1.0], ValueError, r"true_theta\[0\] is nan; abilities must be finite numbers"),
    ([], [], ValueError, "true_theta is empty; it must hold one ability per examinee, at least one"),
    (["0", "1"], [0.0, 1.0], TypeError, "true_theta holds <U1 values; abilities must be real numbers"),
  ],
  ids=["other-examinees", "infinite-estimate", "nan-truth", "empty", "string-truth"],
)
def test_estimator_bias_rejects_bad_abilities_before_drawing(
  true_theta: npt.ArrayLike, theta: npt.ArrayLike, error: type[Exception], message: str
) -> None:
  """Estimates of other examinees, abilities that are not finite or none at all raise before any figure exists.

  Fails if an unbounded maximum likelihood estimate makes a mean error infinite, if the estimates are paired with the
  true abilities of other examinees, or if a bad call leaves an empty figure open behind the error.
  """
  with pytest.raises(error, match=message):
    estimator_bias(true_theta, theta)
  assert plt.get_fignums() == []


@pytest.mark.parametrize(
  ("likelihood", "ylabel"),
  [
    (Likelihood.MARGINAL, "Marginal log-likelihood"),
    (Likelihood.CONDITIONAL, "Conditional log-likelihood"),
    (Likelihood.JOINT, "Joint log-likelihood"),
  ],
)
def test_convergence_draws_the_log_likelihood_after_each_cycle(likelihood: Likelihood, ylabel: str) -> None:
  """The log-likelihoods -120, -105.5 and -104.25 are dots at cycles 1, 2 and 3, joined, named by their likelihood.

  Fails if the cycles count from 0, if the dots are not joined, if the axis names another likelihood than the
  calibration's, or if the cycles are ticked at fractions, as matplotlib ticks three of them by default.
  """
  calibration = _calibration(TRUE, None, log_likelihoods=np.array([-120.0, -105.5, -104.25]), likelihood=likelihood)

  ax = convergence(calibration, label="EM")
  (line,) = ax.get_lines()
  ticks = ax.get_xticks()

  np.testing.assert_allclose(_x(line), [1.0, 2.0, 3.0])
  np.testing.assert_allclose(_y(line), [-120.0, -105.5, -104.25])
  assert (line.get_label(), line.get_marker(), line.get_linestyle()) == ("EM", "o", "-")
  assert (ax.get_xlabel(), ax.get_ylabel()) == ("Cycle", ylabel)
  np.testing.assert_array_equal(ticks, np.round(ticks))


def test_convergence_rejects_a_calibration_that_completed_no_cycle_before_drawing() -> None:
  """A joint calibration that stopped before its first cycle has no log-likelihood after a cycle, and raises.

  Fails if the plot draws an empty axes, which looks like a plot that failed, or the starting log-likelihood as if a
  cycle had reached it, or leaves an empty figure open behind the error.
  """
  calibration = _calibration(TRUE, None, log_likelihoods=np.empty(0), likelihood=Likelihood.JOINT)

  with pytest.raises(ValueError, match="the calibration stopped before its first cycle"):
    convergence(calibration)
  assert plt.get_fignums() == []


def _mcmc(draws: FloatArray, burn_in: int, drawn: list[int], reduction: FloatArray | None = None) -> MCMCCalibration:
  """Return a Markov chain Monte Carlo calibration of draws of shape (chains, kept, n_items, 4).

  The columns ``drawn`` have the variance of their draws and, unless ``reduction`` is given, their potential scale
  reduction; the other columns have NaN.
  """
  n_items = draws.shape[2]
  covariances = np.full((n_items, 4, 4), np.nan)
  pooled = draws.reshape(-1, n_items, 4)
  covariances[:, drawn, drawn] = pooled[:, :, drawn].var(axis=0)
  if reduction is None:
    reduction = np.full((n_items, 4), np.nan)
    reduction[:, drawn] = potential_scale_reduction(draws[..., drawn])
  return MCMCCalibration(
    estimates=draws.mean(axis=(0, 1)),
    items=None,
    covariances=covariances,
    log_likelihood=0.0,
    log_likelihoods=np.zeros(burn_in + draws.shape[1]),
    likelihood=Likelihood.MARGINAL,
    n_parameters=2 * n_items,
    item_parameters=np.full(n_items, 2),
    converged=True,
    change=1.0,
    grid=QuadratureGrid.uniform(5),
    abilities=None,
    draws=draws,
    burn_in=burn_in,
    potential_scale_reduction=reduction,
    ability_acceptance=np.full(draws.shape[0], 0.5),
    item_acceptance=np.full((draws.shape[0], n_items), 0.5),
    slope_acceptance=None,
  )


# Two chains of a 2PL, three draws each kept after a burn-in of 5, of two items: draw t of chain k gives item i the
# slope 1 + 0.1 k + 0.01 t + i and the difficulty 10 k + t - i, the guessing parameter 0 and the upper asymptote 1,
# which the 2PL does not draw.
CHAINS = np.zeros((2, 3, 2, 4))
CHAINS[..., 0] = 1 + 0.1 * np.arange(2)[:, None, None] + 0.01 * np.arange(3)[None, :, None] + np.arange(2)
CHAINS[..., 1] = 10 * np.arange(2)[:, None, None] + np.arange(3)[None, :, None] - np.arange(2)
CHAINS[..., 3] = 1.0
TRACED = _mcmc(CHAINS, 5, [0, 1])


@pytest.mark.parametrize(
  ("parameter", "chains", "ylabel"),
  [
    ("b", [[-1.0, 0.0, 1.0], [9.0, 10.0, 11.0]], "Difficulty $b$ of item_1"),
    (Parameter.A, [[2.0, 2.01, 2.02], [2.1, 2.11, 2.12]], "Discrimination $a$ of item_1"),
  ],
  ids=["difficulty", "discrimination"],
)
def test_mcmc_trace_draws_each_chain_at_the_iterations_after_the_burn_in(
  parameter: Parameter | str, chains: list[list[float]], ylabel: str
) -> None:
  """Each chain is a line of the item's draws of the parameter at iterations 6, 7 and 8, after a burn-in of 5.

  The last iteration is the calibration's last cycle, 8. Fails if the iterations count from 0 or from the first draw
  kept rather than the first iteration, if a line follows another item, parameter or chain, if the chains share a
  colour, or if the axes name another item or parameter.
  """
  ax = mcmc_trace(TRACED, 1, parameter=parameter)
  lines = ax.get_lines()

  assert len(lines) == 2
  for line, values in zip(lines, chains, strict=True):
    np.testing.assert_allclose(_x(line), [6.0, 7.0, 8.0])
    np.testing.assert_allclose(_y(line), values)
    assert _x(line)[-1] == TRACED.cycles
  assert lines[0].get_color() != lines[1].get_color()
  assert (ax.get_xlabel(), ax.get_ylabel()) == ("Iteration", ylabel)


# Two chains of a 3PL item whose guessing parameter never moved from 0.25 in either chain: its potential scale
# reduction is infinite, and its standard error 0.
STUCK = np.tile([1.0, 0.0, 0.25, 1.0], (2, 3, 1, 1))
STUCK[:, :, 0, 1] = [[-0.1, 0.0, 0.1], [0.1, 0.2, 0.0]]


@pytest.mark.parametrize(
  "calibration",
  [_mcmc(STUCK, 2, [0, 1, 2]), _mcmc(STUCK, 2, [0, 1, 2], reduction=np.full((1, 4), np.nan))],
  ids=["chains-never-moved", "no-reduction"],
)
def test_mcmc_trace_draws_a_parameter_with_a_standard_error_whatever_its_scale_reduction(
  calibration: MCMCCalibration,
) -> None:
  """A drawn parameter, which has a standard error, is traced even when its chains never moved: two flat lines at 0.25.

  Fails if a parameter is taken for one the calibration does not draw by its potential scale reduction, infinite for
  chains that never moved, or by a standard error of 0, which would hide the stuck chains behind an error.
  """
  ax = mcmc_trace(calibration, 0, parameter="c")

  np.testing.assert_allclose([_y(line) for line in ax.get_lines()], np.full((2, 3), 0.25))


@pytest.mark.parametrize(
  ("label", "labels"), [(None, ["chain 1", "chain 2"]), ("b", ["b, chain 1", "b, chain 2"])], ids=["default", "given"]
)
def test_mcmc_trace_names_each_chain_for_a_legend(label: str | None, labels: list[str]) -> None:
  """The chains are numbered from 1 in a legend, after the label when one is given.

  Fails if the chains are numbered from 0, are left without names, so that a legend shows nothing, or drop the label.
  """
  ax = mcmc_trace(TRACED, 0, label=label)

  assert ax.get_legend_handles_labels()[1] == labels


def test_mcmc_trace_ticks_the_iterations_at_whole_numbers() -> None:
  """Three iterations are ticked at whole numbers, as matplotlib would not tick them by default.

  Fails if a tick falls between two iterations.
  """
  ticks = mcmc_trace(TRACED, 0).get_xticks()

  np.testing.assert_array_equal(ticks, np.round(ticks))


@pytest.mark.parametrize(
  ("calibration", "item", "parameter", "error", "message"),
  [
    (ESTIMATED, 0, "b", TypeError, "calibration is a Calibration; a trace needs the draws of an MCMCCalibration"),
    (TRACED, 2, "b", ValueError, "item is 2; item positions must be between 0 and 1"),
    (TRACED, True, "b", TypeError, "item is True; item positions must be integers, not bools"),
    (TRACED, 0, "c", ValueError, r"the calibration does not draw the guessing parameter \$c\$ of item 0"),
    (TRACED, 0, "e", ValueError, "'e' is not a valid Parameter"),
  ],
  ids=["not-mcmc", "item-past-the-calibration", "bool-item", "parameter-not-drawn", "unknown-parameter"],
)
def test_mcmc_trace_rejects_bad_input_before_drawing(
  calibration: Calibration, item: int, parameter: str, error: type[Exception], message: str
) -> None:
  """A calibration without draws, an item outside it, or a parameter it does not draw raise before any figure exists.

  Fails if the plot draws flat lines at the 2PL's guessing parameter of 0 as if the chains had sampled it, takes a
  flag for item 1, or leaves an empty figure open behind the error.
  """
  with pytest.raises(error, match=message):
    mcmc_trace(calibration, item, parameter=parameter)  # ty: ignore[invalid-argument-type]
  assert plt.get_fignums() == []


_DRAW: dict[str, Callable[..., Axes]] = {
  "parameter_recovery": lambda **options: parameter_recovery(ESTIMATED, TRUE_ITEMS, **options),
  "item_estimates_ci": lambda **options: item_estimates_ci(RANKED, **options),
  "estimator_bias": lambda **options: estimator_bias([0.0, 1.0], [0.5, 1.5], **options),
  "convergence": lambda **options: convergence(ESTIMATED, **options),
  "mcmc_trace": lambda **options: mcmc_trace(TRACED, 0, **options),
}


@pytest.mark.parametrize("plot", list(_DRAW))
def test_calibration_plots_draw_on_the_given_axes_with_the_title(plot: str) -> None:
  """With ax, the plot goes on that axes and no new figure opens; with title, the axes carry it.

  Fails if a plot opens a figure of its own when given axes, or drops the title.
  """
  figure, ax = plt.subplots()

  drawn = _DRAW[plot](ax=ax, title="Calibration")

  assert drawn is ax
  assert plt.get_fignums() == [figure.number]
  assert ax.get_title() == "Calibration"


@pytest.mark.parametrize("plot", ["parameter_recovery", "estimator_bias", "convergence"])
def test_calibration_plots_label_their_series_for_a_legend(plot: str) -> None:
  """The label names the plot's one series in a legend, so that several drawn on one axes compare.

  Fails if a plot drops the label, or gives a legend entry to a reference line.
  """
  ax = _DRAW[plot](label="series")

  assert ax.get_legend_handles_labels()[1] == ["series"]
