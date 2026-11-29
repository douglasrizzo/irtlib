"""Tests for the plots of items in irtlib.plot."""

import math
from collections.abc import Callable
from statistics import NormalDist

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.axes import Axes
from matplotlib.colors import to_rgb

from irtlib import ItemBank
from irtlib.calibration import Calibration, Likelihood
from irtlib.plot import Curve, item_curve, item_envelope
from irtlib.typing import FloatArray

# A three-parameter item whose discrimination has more digits than the parameter box should show, as item 1 of a bank
# whose item 0 differs in every parameter. Its name has a lone dollar sign, which mathtext would pair up.
ITEM = np.array([1.1669737841771746, -0.4321, 0.2, 1.0])
ITEMS = ItemBank(np.array([[2.0, 1.5, 0.0, 0.9], ITEM]), names=["other", "fee $5"])
A, B, C = ITEM[:3]
# Birnbaum's peak of a three-parameter item's information, b + log((1 + sqrt(1 + 8c)) / 2) / a, about -0.203.
PEAK = B + np.log((1 + np.sqrt(1 + 8 * C)) / 2) / A
# A two-parameter item, whose information peaks at its difficulty, 0.
TWO_PL = ItemBank(np.array([[1.0, 0.0, 0.0, 1.0]]))


def _icc(theta: FloatArray) -> FloatArray:
  """The item's characteristic curve in closed form, c + (1 - c) / (1 + exp(-a (theta - b)))."""
  return C + (1 - C) / (1 + np.exp(-A * (theta - B)))


def _information(theta: FloatArray) -> FloatArray:
  """The three-parameter item's information in closed form, a^2 (P - c)^2 (1 - P) / ((1 - c)^2 P)."""
  p = _icc(theta)
  return A**2 * (p - C) ** 2 * (1 - p) / ((1 - C) ** 2 * p)


def test_item_curve_draws_the_items_characteristic_curve() -> None:
  """The curve spans four units around the item's difficulty and passes through (c + d) / 2 = 0.6 at it.

  Fails if the parameters are read in another order than [a, b, c, d] or from another item of the bank, if the curve is
  centred elsewhere, or if the information is drawn instead.
  """
  ax = item_curve(ITEMS, 1)
  (line,) = ax.get_lines()
  x, y = np.asarray(line.get_xdata()), np.asarray(line.get_ydata())

  np.testing.assert_allclose([x[0], x[-1]], [B - 4, B + 4])
  np.testing.assert_allclose(np.interp(B, x, y), 0.6)
  np.testing.assert_allclose(y, _icc(x))
  assert ax.get_ylabel() == r"$P(\theta)$"


def test_item_curve_marks_the_peak_of_the_information_in_the_curves_colour() -> None:
  """The curve is the item's information, spanning b - 4 to its peak + 4, with a dot at Birnbaum's peak in its colour.

  For d = 1 the peak is at b + log((1 + sqrt(1 + 8c)) / 2) / a, and the information is a^2 / 6 at b when c = 0.2. Fails
  if the curve is another function or spans another range, if the dot is off the peak or off the curve, or if it takes
  the next colour of the axes' cycle instead of the curve's.
  """
  ax = item_curve(ITEMS, 1, kind=Curve.IIC)
  curve, dot = ax.get_lines()
  x, y = np.asarray(curve.get_xdata()), np.asarray(curve.get_ydata())

  np.testing.assert_allclose([x[0], x[-1]], [B - 4, PEAK + 4])
  np.testing.assert_allclose(_information(np.array(B)), A**2 / 6)
  np.testing.assert_allclose(y, _information(x))
  np.testing.assert_allclose(np.asarray(dot.get_xydata()), [[PEAK, _information(PEAK)]])
  assert dot.get_color() == curve.get_color()


def test_item_curve_spans_the_peak_of_a_flat_items_information() -> None:
  """A flat item with guessing peaks far beyond its difficulty, and its information curve still reaches the peak.

  For a = 0.05, c = 0.3 and d = 1 the peak is b + log((1 + sqrt(1 + 8c)) / 2) / a, about b + 7.0, three units past a
  span of four around b. Fails if the curve keeps to b +- 4 and leaves the dot floating beyond its end.
  """
  a, b, c = 0.05, 0.5, 0.3
  peak = b + np.log((1 + np.sqrt(1 + 8 * c)) / 2) / a

  ax = item_curve(np.array([[a, b, c, 1.0]]), 0, kind=Curve.IIC)
  curve, dot = ax.get_lines()
  x = np.asarray(curve.get_xdata())

  assert x[0] <= b - 4
  assert x[-1] >= peak + 4
  np.testing.assert_allclose(np.asarray(dot.get_xydata())[0, 0], peak)


@pytest.mark.parametrize(("kind", "curve"), [(Curve.ICC, _icc), (Curve.IIC, _information)])
def test_item_curve_draws_at_the_given_abilities(kind: Curve, curve: Callable[[FloatArray], FloatArray]) -> None:
  """With theta, the curve is drawn at those abilities and no others, through the item's value at each.

  At b the characteristic curve is (c + d) / 2 = 0.6 and the information a^2 / 6, for c = 0.2 and d = 1. Fails if theta
  is ignored for the item's own span, so that the curves of several items on one axes end at ragged abilities, or if
  the curve is evaluated elsewhere than at theta.
  """
  theta = np.array([-3.0, B, 0.5, 2.5])

  ax = item_curve(ITEMS, 1, kind=kind, theta=theta, max_info=False)
  (line,) = ax.get_lines()

  np.testing.assert_array_equal(np.asarray(line.get_xdata()), theta)
  np.testing.assert_allclose(np.asarray(line.get_ydata())[1], {Curve.ICC: 0.6, Curve.IIC: A**2 / 6}[kind])
  np.testing.assert_allclose(np.asarray(line.get_ydata()), curve(theta))


@pytest.mark.parametrize(
  ("items", "theta", "dots"),
  [
    (ITEMS, np.linspace(-1, 1, 5), [[PEAK, float(_information(np.array(PEAK)))]]),
    (ITEMS, np.linspace(-3, -1, 5), []),
    (TWO_PL, np.array([-1.0, 0.0]), [[0.0, 0.25]]),
    (TWO_PL, np.array([0.0, 1.0]), [[0.0, 0.25]]),
  ],
  ids=["peak-inside", "peak-beyond-the-end", "peak-at-the-upper-end", "peak-at-the-lower-end"],
)
def test_item_curve_marks_the_peak_only_within_the_given_abilities(
  items: ItemBank, theta: FloatArray, dots: list[list[float]]
) -> None:
  """With theta, the dot marks the peak when the abilities reach it, an end of them included, and only then.

  The three-parameter item peaks at about -0.203, the two-parameter one at b = 0, with information a^2 / 4 = 0.25 there.
  Fails if the dot is drawn beyond the end of the curve, where it marks a maximum the curve does not show and stretches
  the axes past the abilities the caller chose, or if it is left out when the peak is in range or at an end of it.
  """
  ax = item_curve(items, items.n_items - 1, kind=Curve.IIC, theta=theta)
  drawn = [np.asarray(line.get_xydata()) for line in ax.get_lines()[1:]]

  assert len(drawn) == len(dots)
  for dot, expected in zip(drawn, dots, strict=True):
    np.testing.assert_allclose(dot, [expected])


@pytest.mark.parametrize(
  ("kind", "max_info", "ylabel", "lines"),
  [
    ("icc", True, r"$P(\theta)$", ["fee $5"]),
    ("iic", True, r"$I(\theta)$", ["fee $5", "Maximum information"]),
    ("iic", False, r"$I(\theta)$", ["fee $5"]),
  ],
)
def test_item_curve_draws_the_curve_of_its_kind(kind: str, max_info: bool, ylabel: str, lines: list[str]) -> None:
  """Each kind draws its own curve on the one axes, labelled with the item's name, and the dot only with max_info.

  Fails if a kind draws another curve or names its axis after the other, if max_info=False still marks the peak, if a
  curve goes on a second axes, or if the curve is left without the item's name for a legend.
  """
  ax = item_curve(ITEMS, 1, kind=kind, max_info=max_info)

  assert ax.figure.axes == [ax]
  assert ax.get_ylabel() == ylabel
  assert [line.get_label() for line in ax.get_lines()] == lines


def test_item_curve_labels_compare_items_drawn_on_one_axes() -> None:
  """Two items on one axes get two legend entries, by name or by the label given, each curve in its own colour.

  Fails if every curve carries the same label, so that a legend of several items cannot tell them apart, if label is
  ignored, or if the second curve reuses the first one's colour.
  """
  ax = item_curve(ITEMS, 0, parameters=False)
  item_curve(ITEMS, 1, parameters=False, ax=ax, label="the second item")
  first, second = ax.get_lines()

  assert [line.get_label() for line in ax.get_legend_handles_labels()[0]] == ["other", "the second item"]
  assert first.get_color() != second.get_color()


def test_item_curve_draws_an_item_matrix_with_its_items_named_by_position() -> None:
  """An item matrix draws the same curve as a bank of it, and its box names the item as a bank built from it does.

  Fails if a matrix is read in another layout than ItemBank's, or if its item goes unnamed in the box.
  """
  ax = item_curve(ITEMS.items, 1)
  (line,) = ax.get_lines()

  np.testing.assert_allclose(np.asarray(line.get_ydata()), _icc(np.asarray(line.get_xdata())))
  assert ax.texts[0].get_text().splitlines()[0] == "item_1"


@pytest.mark.parametrize("kind", list(Curve))
def test_item_curve_box_names_the_item_and_rounds_its_parameters(kind: Curve) -> None:
  """The box gives the item's name, its dollar sign escaped, then each parameter to three significant digits.

  Fails if the box leaves the item unnamed or names another item, if a parameter is printed at full float precision
  (a = 1.1669737841771746), which makes the box wider than the axes, or if the name's lone dollar sign is left to
  mathtext, which then finds an odd number of them and prints the parameters' as literal dollar signs.
  """
  ax = item_curve(ITEMS, 1, kind=kind)

  assert [text.get_text() for text in ax.texts] == ["fee \\$5\n$a = 1.17$\n$b = -0.432$\n$c = 0.2$\n$d = 1$"]


def test_item_curve_without_parameters_writes_no_box() -> None:
  """parameters=False leaves the box out, so that a second panel of the same item does not repeat it.

  Fails if the box is drawn whatever the flag.
  """
  ax = item_curve(ITEMS, 1, kind=Curve.IIC, parameters=False)

  assert list(ax.texts) == []


@pytest.mark.parametrize(
  ("items", "kind", "theta"),
  [
    (ITEMS, Curve.ICC, None),
    (ITEMS, Curve.IIC, None),
    # An easy item's information peaks near the left end of these abilities and falls toward the right one.
    (ItemBank(np.array([[1.5, -3.5, 0.0, 1.0]])), Curve.IIC, np.linspace(-4, 4, 161)),
    # Abilities that start at the peak, from which the information falls to the right.
    (ITEMS, Curve.IIC, np.linspace(PEAK, PEAK + 8, 161)),
  ],
  ids=["icc", "iic", "iic-of-an-easy-item", "iic-from-its-peak"],
)
def test_item_curve_parameter_box_stays_inside_the_axes_and_off_the_curve(
  items: ItemBank, kind: Curve, theta: FloatArray | None
) -> None:
  """The parameter box lies within the axes and no plotted point falls under it, whichever end the curve is low at.

  Fails if the box sticks out past the edge of the axes, or sits where the curve passes: in the lower right corner,
  where the information curve's tail runs, or in the upper left one when the abilities start at or near its peak.
  """
  ax = item_curve(items, items.n_items - 1, kind=kind, theta=theta)
  ax.figure.canvas.draw()
  (annotation,) = ax.texts
  patch = annotation.get_bbox_patch()
  assert patch is not None
  box, axes_box = patch.get_window_extent(), ax.get_window_extent()

  assert axes_box.x0 <= box.x0 < box.x1 <= axes_box.x1
  assert axes_box.y0 <= box.y0 < box.y1 <= axes_box.y1
  for line in ax.get_lines():
    assert box.count_contains(line.get_transform().transform(line.get_xydata())) == 0


@pytest.mark.parametrize(
  ("item", "kind", "error", "message"),
  [
    (-1, Curve.ICC, ValueError, r"item is -1; item positions must be between 0 and 1"),
    (2, Curve.ICC, ValueError, r"item is 2; item positions must be between 0 and 1"),
    (1.0, Curve.ICC, TypeError, r"item is 1.0; item positions must be integers"),
    (True, Curve.ICC, TypeError, r"item is True; item positions must be integers, not bools"),
    (ITEM, Curve.ICC, TypeError, r"item is array\(.*\); item positions must be integers"),
    (1, "pdf", ValueError, "'pdf' is not a valid Curve"),
  ],
  ids=["negative-item", "item-past-the-bank", "float-item", "bool-item", "parameter-row", "unknown-kind"],
)
def test_item_curve_rejects_bad_input_before_drawing(
  item: object, kind: str, error: type[Exception], message: str
) -> None:
  """A position that is not an item of the bank, a non-integer, or an unknown kind raises before any figure exists.

  Fails if a negative position draws an item counted from the end of the bank, if a float such as 1.0, a bool or a row
  of parameters is read as a position, or if a bad call leaves an empty figure open behind the error.
  """
  with pytest.raises(error, match=message):
    item_curve(ITEMS, item, kind=kind)  # ty: ignore[invalid-argument-type]
  assert plt.get_fignums() == []


# The 97.5th percentile of the standard normal distribution, the half-width of a 95% interval in standard errors.
Z_975 = NormalDist().inv_cdf(0.975)


def _calibration(estimates: FloatArray, covariances: FloatArray | None) -> Calibration:
  """Return a conditional calibration with the given estimates and covariances, one 4 x 4 matrix per item."""
  n_items = estimates.shape[0]
  return Calibration(
    estimates=estimates,
    items=None,
    covariances=covariances,
    log_likelihood=0.0,
    log_likelihoods=np.zeros(1),
    likelihood=Likelihood.CONDITIONAL,
    n_parameters=n_items,
    item_parameters=np.ones(n_items, dtype=int),
    converged=True,
    change=0.0,
    grid=None,
    abilities=None,
  )


def _covariance(variances: list[float]) -> FloatArray:
  """Return one item's covariance with the given variances of a, b, c and d and no covariances, NaN for a fixed one."""
  values = np.asarray(variances)
  estimated = ~np.isnan(values)
  covariance = np.full((4, 4), np.nan)
  covariance[np.ix_(estimated, estimated)] = np.diag(values[estimated])
  return covariance


# A Rasch item at b = 0.5 whose difficulty alone is estimated, with a standard error of 0.3.
RASCH = _calibration(np.array([[1.0, 0.5, 0.0, 1.0]]), _covariance([np.nan, 0.09, np.nan, np.nan])[np.newaxis])


def _band(ax: Axes) -> tuple[FloatArray, FloatArray, FloatArray]:
  """Return the abilities and the lower and upper ends of the envelope drawn on ``ax``."""
  (area,) = ax.collections
  (path,) = area.get_paths()
  x, y = np.asarray(path.vertices).T
  n = (x.size - 3) // 2
  # fill_between traces the lower end from left to right, then the upper end back, closing at the start
  return x[1 : n + 1], y[1 : n + 1], y[n + 2 : 2 * n + 2][::-1]


@pytest.mark.parametrize(("slope", "level"), [(1.0, 0.95), (2.0, 0.8)])
def test_item_envelope_of_a_difficulty_spans_the_curves_at_its_percentiles(slope: float, level: float) -> None:
  """With b alone estimated and a fixed, each curve falls as b rises, so the band's ends are the curves at b's upper and
  lower percentiles: 1 / (1 + exp(-a (theta - b -+ z * 0.3))), z the normal quantile at (1 + level) / 2, 1.96 for 0.95.

  Fails if the band is the extremes of the drawn curves rather than their percentiles, if it spans another share of
  them than level, if the difficulties are drawn around another centre or with another spread than the estimate and
  its standard error, or if the intercept -a b is drawn with b's variance rather than a^2 times it.
  """
  theta = np.array([-1.0, 0.5, 2.0])
  z = NormalDist().inv_cdf((1 + level) / 2)
  calibration = _calibration(np.array([[slope, 0.5, 0.0, 1.0]]), RASCH.covariances)

  x, lower, upper = _band(item_envelope(calibration, 0, theta=theta, level=level, draws=200_000, rng=0))

  np.testing.assert_allclose(x, theta)
  np.testing.assert_allclose(lower, 1 / (1 + np.exp(-slope * (theta - 0.5 - z * 0.3))), atol=3e-3)
  np.testing.assert_allclose(upper, 1 / (1 + np.exp(-slope * (theta - 0.5 + z * 0.3))), atol=3e-3)


def _two_parameter_band(
  item: tuple[float, float], covariance: tuple[float, float, float], theta: FloatArray
) -> tuple[FloatArray, FloatArray]:
  """The 95% band of a two-parameter item [a, b] with var(a), var(b) and cov(a, b), in closed form: its logit
  a theta - a b is normal on the drawn discrimination s and intercept t, with variance
  theta^2 var(s) + 2 theta cov(s, t) + var(t), where var(s) = var(a), cov(s, t) = -b var(a) - a cov(a, b) and
  var(t) = b^2 var(a) + 2 a b cov(a, b) + a^2 var(b) by the delta method, and the curve rises with its logit."""
  (a, b), (var_a, var_b, cov_ab) = item, covariance
  cov_st = -b * var_a - a * cov_ab
  var_t = b**2 * var_a + 2 * a * b * cov_ab + a**2 * var_b
  spread = Z_975 * np.sqrt(theta**2 * var_a + 2 * theta * cov_st + var_t)
  return 1 / (1 + np.exp(-(a * (theta - b) - spread))), 1 / (1 + np.exp(-(a * (theta - b) + spread)))


@pytest.mark.parametrize(
  ("item", "covariance", "theta"),
  [
    ((1.5, 1.0), (0.04, 0.01, 0.0), [0.0, 1.0, 2.5]),
    ((1.2, -0.5), (0.09, 0.04, 0.03), [-2.0, -0.5, 1.5]),
    ((0.3, 0.5), (0.25, 0.04, 0.0), [-3.0, 0.0, 0.5, 3.0]),
  ],
  ids=["independent", "correlated", "discrimination-near-0"],
)
def test_item_envelope_of_a_two_parameter_item_spans_its_logits_percentiles(
  item: tuple[float, float], covariance: tuple[float, float, float], theta: list[float]
) -> None:
  """The band of a two-parameter item is the logistic of its logit's percentiles, at every ability: for a = 1.5,
  b = 1, var(a) = 0.04 and var(b) = 0.01, 0.120 to 0.267 at theta = 0, and at theta = b the logit's variance is
  a^2 var(b) alone.

  Fails if the intercept's variance leaves out b^2 var(a), which gives 0.143 to 0.230 at 0, or the factor a^2 of
  var(b), which gives 0.126 to 0.257; if the sign of the cross term -b var(a) - a cov(a, b) is flipped, which moves
  the band of the correlated item away from b; or if the discriminations drawn below 0, as 0.3 with a standard error
  of 0.5 draws them, are dropped or clipped, whose falling curves the normal logit's band includes.
  """
  var_a, var_b, cov_ab = covariance
  matrix = _covariance([var_a, var_b, np.nan, np.nan])
  matrix[0, 1] = matrix[1, 0] = cov_ab
  calibration = _calibration(np.array([[*item, 0.0, 1.0]]), matrix[np.newaxis])
  abilities = np.asarray(theta)

  _, lower, upper = _band(item_envelope(calibration, 0, theta=abilities, draws=200_000, rng=0))
  expected_lower, expected_upper = _two_parameter_band(item, covariance, abilities)

  np.testing.assert_allclose(lower, expected_lower, atol=3e-3)
  np.testing.assert_allclose(upper, expected_upper, atol=3e-3)


def test_item_envelope_keeps_a_difficulty_not_estimated_where_it_is() -> None:
  """With a alone estimated, every drawn curve passes through 1/2 at the fixed difficulty, b = 1, so the band closes
  there; one unit above it, the band is the curves at a's percentiles, 1 / (1 + exp(-(1.5 -+ 1.96 * 0.2))).

  Fails if the intercept -a b is held fixed instead of b, so that each drawn slope moves the difficulty and the band
  stays open at b.
  """
  calibration = _calibration(np.array([[1.5, 1.0, 0.0, 1.0]]), _covariance([0.04, np.nan, np.nan, np.nan])[np.newaxis])

  _, lower, upper = _band(item_envelope(calibration, 0, theta=[1.0, 2.0], draws=200_000, rng=0))

  np.testing.assert_allclose([lower[0], upper[0]], [0.5, 0.5])
  np.testing.assert_allclose(
    [lower[1], upper[1]], 1 / (1 + np.exp([-1.5 + Z_975 * 0.2, -1.5 - Z_975 * 0.2])), atol=3e-3
  )


def test_item_envelope_draws_the_guessing_parameter_on_its_logit() -> None:
  """Far below the difficulty a three-parameter curve is its guessing parameter, so the band there is the percentiles
  of c drawn on its logit: 1 / (1 + exp(-(logit(0.2) -+ 1.96 * 0.05 / (0.2 * 0.8)))), 0.119 to 0.316.

  Fails if c is drawn on its own scale, which gives 0.2 -+ 1.96 * 0.05, 0.102 to 0.298, and can draw c below 0; or if
  the logit's standard error is not c's over c (1 - c), the inverse of the delta method that gives c's.
  """
  calibration = _calibration(np.array([[1.0, 0.0, 0.2, 1.0]]), _covariance([0.01, 0.01, 0.0025, np.nan])[np.newaxis])
  logit_c = math.log(0.2 / 0.8)

  _, lower, upper = _band(item_envelope(calibration, 0, theta=[-30.0, -29.0], draws=200_000, rng=0))

  np.testing.assert_allclose(lower, 1 / (1 + math.exp(-(logit_c - Z_975 * 0.3125))), atol=3e-3)
  np.testing.assert_allclose(upper, 1 / (1 + math.exp(-(logit_c + Z_975 * 0.3125))), atol=3e-3)


def test_item_envelope_draws_the_upper_asymptote_on_its_logit() -> None:
  """Far above the difficulty a four-parameter curve is its upper asymptote, so the band there is the percentiles of d
  drawn on its logit: 1 / (1 + exp(-(logit(0.8) -+ 1.96 * 0.05 / (0.8 * 0.2)))), 0.684 to 0.881.

  Fails if d is drawn on its own scale, which gives 0.8 -+ 1.96 * 0.05, 0.702 to 0.898, and can draw d above 1; or if
  the logit's standard error is not d's over d (1 - d).
  """
  calibration = _calibration(np.array([[1.0, 0.0, 0.0, 0.8]]), _covariance([0.01, 0.01, np.nan, 0.0025])[np.newaxis])
  logit_d = math.log(0.8 / 0.2)

  _, lower, upper = _band(item_envelope(calibration, 0, theta=[29.0, 30.0], draws=200_000, rng=0))

  np.testing.assert_allclose(lower, 1 / (1 + math.exp(-(logit_d - Z_975 * 0.3125))), atol=3e-3)
  np.testing.assert_allclose(upper, 1 / (1 + math.exp(-(logit_d + Z_975 * 0.3125))), atol=3e-3)


def test_item_envelope_draws_the_estimated_curve_with_the_band_in_its_colour() -> None:
  """The curve is the estimates' characteristic curve over b -+ 4, named as the calibration names the item, and the
  band takes its colour and is labelled with the level, on axes that hold another line before them.

  Fails if the curve is drawn from other parameters or over another span, labelled with another item's name or
  position, or if the band takes the first colour of the cycle of fills, which the line drawn before shifts away from
  the curve's, or goes unlabelled.
  """
  covariances = np.tile(_covariance([np.nan, 0.09, np.nan, np.nan]), (2, 1, 1))
  calibration = _calibration(np.array([[2.0, -1.0, 0.0, 1.0], [1.0, 0.5, 0.0, 1.0]]), covariances)
  _, ax = plt.subplots()
  ax.plot([0.0, 1.0], [0.0, 1.0])

  item_envelope(calibration, 1, level=0.9, rng=0, ax=ax)
  _, curve = ax.get_lines()
  (band,) = ax.collections
  x, y = np.asarray(curve.get_xdata()), np.asarray(curve.get_ydata())

  np.testing.assert_allclose([x[0], x[-1]], [0.5 - 4, 0.5 + 4])
  np.testing.assert_allclose(y, 1 / (1 + np.exp(-(x - 0.5))))
  assert (curve.get_label(), band.get_label()) == ("item_1", "90% envelope")
  np.testing.assert_allclose(np.asarray(band.get_facecolor())[0, :3], to_rgb(curve.get_color()))


def test_item_envelope_draws_the_same_band_from_the_same_seed() -> None:
  """Two calls with one seed draw one band, and another seed another band.

  Fails if rng is ignored and every call draws fresh randomness, so that a figure cannot be reproduced, or if the seed
  is not passed on to the draws.
  """
  bands = [_band(item_envelope(RASCH, 0, rng=seed))[1] for seed in (1, 1, 2)]

  np.testing.assert_array_equal(bands[0], bands[1])
  assert not np.array_equal(bands[0], bands[2])


# A two-parameter item whose covariance of a and b has a negative eigenvalue, -1.
NOT_POSITIVE_DEFINITE = np.full((1, 4, 4), np.nan)
NOT_POSITIVE_DEFINITE[0, :2, :2] = [[1.0, 2.0], [2.0, 1.0]]


@pytest.mark.parametrize(
  ("calibration", "options", "error", "message"),
  [
    (RASCH, {"item": 1}, ValueError, r"item is 1; item positions must be between 0 and 0"),
    (_calibration(RASCH.estimates, None), {}, ValueError, "the calibration has no covariances, which the envelope"),
    (
      _calibration(np.array([[np.nan, 0.5, 0.0, 1.0]]), RASCH.covariances),
      {},
      ValueError,
      r"item is 0 \(item_0\), whose estimates \[nan, 0.5, 0.0, 1.0\] are not an item's parameters",
    ),
    (
      _calibration(np.array([[1.0, 0.5, 0.0, 1.0]]), NOT_POSITIVE_DEFINITE),
      {},
      ValueError,
      r"item is 0 \(item_0\); the covariance of its estimates is not positive definite, so no envelope can be drawn",
    ),
    (
      _calibration(np.array([[1.0, 0.5, 0.0, 1.0]]), _covariance([0.01, 0.01, 0.0025, np.nan])[np.newaxis]),
      {},
      ValueError,
      r"item is 0 \(item_0\), whose estimated c is 0.0; an estimated asymptote's envelope is drawn on its logit",
    ),
    (
      _calibration(np.array([[1.0, 0.5, 0.0, 1.0]]), _covariance([0.01, 0.01, np.nan, 0.0025])[np.newaxis]),
      {},
      ValueError,
      r"item is 0 \(item_0\), whose estimated d is 1.0; an estimated asymptote's envelope is drawn on its logit",
    ),
    (
      _calibration(RASCH.estimates, np.full((1, 4, 4), np.nan)),
      {},
      ValueError,
      r"item is 0 \(item_0\), of which the calibration estimated no parameter, so its curve has no envelope",
    ),
    (
      _calibration(RASCH.estimates, _covariance([np.nan, np.inf, np.nan, np.nan])[np.newaxis]),
      {},
      ValueError,
      r"item is 0 \(item_0\); the covariance of its estimates holds a value that is not finite",
    ),
    (RASCH, {"level": 1.0}, ValueError, "level is 1.0; a confidence level must lie strictly between 0 and 1"),
    (RASCH, {"draws": 0}, ValueError, "draws is 0; the envelope is drawn from at least one parameter set"),
    (RASCH, {"draws": 10.0}, TypeError, r"draws is 10.0; numbers of draws must be integers"),
  ],
  ids=[
    "item-past-the-end",
    "no-covariances",
    "invalid-estimates",
    "not-positive-definite",
    "guessing-at-0",
    "upper-at-1",
    "nothing-estimated",
    "infinite-variance",
    "level",
    "no-draws",
    "float-draws",
  ],
)
def test_item_envelope_rejects_what_draws_no_envelope_before_drawing(
  calibration: Calibration, options: dict[str, object], error: type[Exception], message: str
) -> None:
  """An item outside the calibration, one without covariances, valid estimates or an estimated parameter, an estimated
  asymptote at 0 or 1, a covariance that is not finite or not positive definite, a level outside (0, 1) or no draws
  raise before any figure exists.

  Fails if a covariance with a negative eigenvalue draws NaN parameter sets, an infinite variance is read as a
  parameter not estimated, an item with nothing estimated draws a band of zero width, an asymptote at its bound draws
  from an infinite logit, an item's NaN estimates draw an empty band, a float number of draws is truncated, or a
  figure is left open behind the error.
  """
  arguments = {"item": 0, **options}
  with pytest.raises(error, match=message):
    item_envelope(calibration, **arguments)  # ty: ignore[invalid-argument-type]
  assert plt.get_fignums() == []
