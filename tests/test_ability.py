"""Tests of the ability estimators of irtlib.ability.

Expected values come from hand-worked cases, closed forms and brute-force references written out here: the 4PL
likelihood and information, Warm's modified score, the posterior on a grid, dense grids searched for their maximum, the
exact bias of an estimator and the posterior of each number correct by enumerating every response pattern, and the
abilities of simulated examinees.
"""

from __future__ import annotations

import dataclasses
import functools
import math
import tracemalloc
import warnings
from itertools import product
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt
import pytest
from scipy.integrate import IntegrationWarning, quad
from scipy.optimize import brentq, minimize_scalar
from scipy.special import expit

from irtlib import _search  # noqa: PLC2701 - the searches' derivatives, score and refinement
from irtlib.ability import (
  AbilityEstimates,
  expected_a_posteriori,
  maximum_a_posteriori,
  maximum_likelihood,
  number_correct_eap,
  sequential_bayes,
  weighted_likelihood,
)
from irtlib.drawing import draw_responses
from irtlib.quadrature import GridPrior, QuadratureGrid, normal_log_prior, uniform_log_prior

if TYPE_CHECKING:
  from collections.abc import Callable

  from irtlib.quadrature import LogPrior
  from irtlib.typing import FloatArray

_NAN = np.nan
_ESTIMATORS = {
  "eap": expected_a_posteriori,
  "map": maximum_a_posteriori,
  "ml": maximum_likelihood,
  "wle": weighted_likelihood,
  "sequential_bayes": sequential_bayes,
}
_SEARCHES = {name: _ESTIMATORS[name] for name in ("map", "ml", "wle")}

# Four 4PL items, guessing and slipping, and a response matrix with missing responses, a constant pattern and an
# examinee who answered nothing.
_ITEMS = np.array([[1.2, -1.0, 0.2, 1.0], [0.8, 0.0, 0.1, 0.95], [1.6, 0.7, 0.25, 1.0], [1.0, 1.5, 0.0, 0.9]])
_RESPONSES = np.array([
  [1.0, 1.0, 0.0, 1.0],
  [1.0, _NAN, 0.0, _NAN],
  [_NAN, 0.0, 1.0, 1.0],
  [1.0, 1.0, _NAN, 1.0],
  [_NAN, _NAN, _NAN, _NAN],
])


def _probability(theta: FloatArray, items: FloatArray) -> FloatArray:
  """Return the 4PL probability, written out, every ability (rows) against every item (columns)."""
  a, b, c, d = items.T
  return c + (d - c) / (1.0 + np.exp(-a * (np.asarray(theta, dtype=float)[..., np.newaxis] - b)))


def _log_likelihood(theta: FloatArray, items: FloatArray, responses: FloatArray) -> FloatArray:
  """Return one examinee's log-likelihood at each ability, written out, over the items it answered.

  P and Q each come from the logistic of their own sign of the logit, so that neither is 1 - (a number close to 1).
  """
  answered = ~np.isnan(responses)
  a, b, c, d = items[answered].T
  logit = a * (np.asarray(theta, dtype=float)[..., np.newaxis] - b)
  p, q = c + (d - c) * expit(logit), (1 - d) + (d - c) * expit(-logit)
  return np.sum(np.where(responses[answered] == 1, np.log(p), np.log(q)), axis=-1)


def _information(theta: float, items: FloatArray) -> float:
  """Return the test information of 4PL items, the sum of P'^2 / (P Q), written out."""
  a, b, c, d = items.T
  logistic = 1.0 / (1.0 + np.exp(-a * (theta - b)))
  p = c + (d - c) * logistic
  derivative = a * (d - c) * logistic * (1.0 - logistic)
  return float(np.sum(derivative**2 / (p * (1.0 - p))))


def _observed_information(theta: float, items: FloatArray, responses: npt.ArrayLike) -> float:
  """Return the observed information of one examinee's responses, -(log L)'', written out, over the items it answered.

  Each item's term is (P'^2 - P P'') / P^2 for a correct response and (P'' Q + P'^2) / Q^2 for an incorrect one, with
  P' = a (d - c) L (1 - L), P'' = a P' (1 - 2L) and Q = 1 - P, the second derivatives of -log P and -log Q. L and
  1 - L, and P and Q, each come from the logistic of their own sign of the logit, so none is 1 - (a number close to 1).
  """
  answered = ~np.isnan(np.asarray(responses, dtype=float))
  u = np.asarray(responses, dtype=float)[answered]
  a, b, c, d = items[answered].T
  rising, falling = expit(a * (theta - b)), expit(-a * (theta - b))
  p, q = c + (d - c) * rising, (1.0 - d) + (d - c) * falling
  first = a * (d - c) * rising * falling
  second = a * first * (falling - rising)
  # each response takes one of the two terms; the other may divide 0 by an underflowed P^2 or Q^2
  with np.errstate(divide="ignore", invalid="ignore"):
    terms = np.where(u == 1, (first**2 - p * second) / p**2, (second * q + first**2) / q**2)
  return float(np.sum(terms))


def _warm_modified_score(theta: float, items: FloatArray, responses: FloatArray) -> float:
  """Return Warm's (1989, p. 431, Equation 10) modified score, written out."""
  a, b, c, d = items.T
  logistic = 1.0 / (1.0 + np.exp(-a * (theta - b)))
  p = c + (d - c) * logistic
  first = a * (d - c) * logistic * (1.0 - logistic)
  second = a * first * (1.0 - 2.0 * logistic)
  pq = p * (1.0 - p)
  information = np.sum(first**2 / pq)
  return float(np.sum((responses - p) * first / pq) + np.sum(first * second / pq) / (2.0 * information))


def _warm_term(theta: float, items: FloatArray) -> float:
  """Return Warm's (1989, p. 431, Equation 10) term J / (2I) of the modified score, written out."""
  a, b, c, d = items.T
  logistic = 1.0 / (1.0 + np.exp(-a * (theta - b)))
  p = c + (d - c) * logistic
  first = a * (d - c) * logistic * (1.0 - logistic)
  second = a * first * (1.0 - 2.0 * logistic)
  pq = p * (1.0 - p)
  return float(np.sum(first * second / pq) / (2.0 * np.sum(first**2 / pq)))


def _rows(responses: npt.ArrayLike) -> FloatArray:
  """Return a one-row response matrix."""
  return np.asarray(responses, dtype=float)[np.newaxis]


def _normal_times_response_moments(mean: float, sd: float, item: FloatArray, correct: bool) -> tuple[float, float]:
  """Return the mean and SD of the N(mean, sd^2) density times one 4PL response's likelihood, by SciPy's quad.

  The integrals run over 12 SDs either side of the mean, and a * sd^2 further on the response's side, the most the
  response can move the mean; they are split at the item's difficulty and at the mean moved that far. Their tolerance
  is relative alone: an answer against the odds on a steep, far item leaves a mass near 1e-25, which any absolute
  tolerance accepts unconverged.
  """
  a, b, c, d = item
  shift = a * sd * sd
  low = mean - 12.0 * sd - (0.0 if correct else shift)
  high = mean + 12.0 * sd + (shift if correct else 0.0)
  points = [x for x in (b, mean + shift if correct else mean - shift) if low < x < high]

  def density(theta: float) -> float:
    logit = a * (theta - b)
    likelihood = c + (d - c) * expit(logit) if correct else (1.0 - d) + (d - c) * expit(-logit)
    return math.exp(-0.5 * ((theta - mean) / sd) ** 2) * likelihood

  def integral(function: Callable[[float], float]) -> float:
    return quad(function, low, high, points=points, epsabs=0.0, epsrel=1e-10, limit=200)[0]

  mass = integral(density)
  posterior_mean = integral(lambda theta: theta * density(theta)) / mass
  variance = integral(lambda theta: (theta - posterior_mean) ** 2 * density(theta)) / mass
  return posterior_mean, math.sqrt(variance)


def _sequential_moments(mean: float, sd: float, items: FloatArray, responses: list[bool]) -> list[tuple[float, float]]:
  """Return the mean and SD of Owen's normal approximation before any response and after each, in order, by quad."""
  moments = [(mean, sd)]
  for item, correct in zip(items, responses, strict=True):
    moments.append(_normal_times_response_moments(*moments[-1], item, correct))
  return moments


class TestEveryEstimator:
  """What the estimators share: rows estimated apart, missing responses, the checks of their arguments."""

  @pytest.mark.parametrize("estimator", _ESTIMATORS.values(), ids=_ESTIMATORS.keys())
  def test_a_row_is_estimated_as_the_examinee_alone_on_the_items_it_answered(
    self, estimator: Callable[..., AbilityEstimates]
  ) -> None:
    """Each row gives the estimate of its examinee alone, its missing items left out of the call.

    An estimator that let one row's responses reach another's estimate, counted a missing response as incorrect or
    correct, or answered an unanswered row from its neighbour, fails.
    """
    together = estimator(_RESPONSES, _ITEMS)

    for row, responses in enumerate(_RESPONSES):
      answered = ~np.isnan(responses)
      alone = estimator(_rows(responses[answered]), _ITEMS[answered])

      np.testing.assert_allclose(together.theta[row], alone.theta[0], rtol=1e-12, atol=1e-14)
      np.testing.assert_allclose(together.standard_errors[row], alone.standard_errors[0], rtol=1e-12)
      assert together.evaluations[row] == alone.evaluations[0]
    assert together.theta.shape == together.standard_errors.shape == together.evaluations.shape == (len(_RESPONSES),)
    assert together.warnings == ((),) * len(_RESPONSES)

  @pytest.mark.parametrize(
    ("estimator", "options"),
    [
      pytest.param(maximum_likelihood, {"bounds": (-6.0, 6.0)}, id="ml_bounded"),
      pytest.param(maximum_likelihood, {}, id="ml_unbounded"),
      pytest.param(maximum_likelihood, {"bounds": (-6.0, 6.0), "se": "fisher"}, id="ml_bounded_fisher"),
      pytest.param(maximum_likelihood, {"se": "fisher"}, id="ml_unbounded_fisher"),
      pytest.param(maximum_a_posteriori, {}, id="map_standard_normal"),
      pytest.param(maximum_a_posteriori, {"log_prior": normal_log_prior(0.5, 3.0)}, id="map_wide_normal"),
      pytest.param(maximum_a_posteriori, {"se": "observed"}, id="map_standard_normal_observed"),
      pytest.param(weighted_likelihood, {}, id="wle"),
    ],
  )
  @pytest.mark.parametrize("model", ["2PL", "3PL_4PL", "steep"])
  def test_many_rows_are_searched_as_each_examinee_alone(
    self, estimator: Callable[..., AbilityEstimates], options: dict[str, object], model: str
  ) -> None:
    """Every row of a matrix gets its examinee's estimate, standard error and evaluation count alone.

    Many rows are searched at once with the arithmetic of one, so a row that answered every item gets exactly its
    estimate alone, and its standard error from either information, and one that left some out gets them to the
    rounding of a sum over more terms; at the default
    tolerance that rounding moves no search's last step in these rows, whose counts are equal too. MAP's standard error
    takes the prior's curvature from a central difference of step 1e-4, which turns that rounding into up to a
    relative 1e-7, for the prior's log-density near the bounds.
    The rows include responses all correct, all incorrect and unanswered, a likelihood nearly flat, maxima beyond
    [-6, 6] for the search without bounds, and, with slopes of 60, search points that split the rows into several
    chunks. A batched search that took another step, tie, bracket, end or count than one row's fails.
    """
    rng = np.random.default_rng(20261128)
    n_items, n_rows = 10, 100
    slopes = rng.uniform(0.5, 2.5, n_items)
    guessing = np.zeros(n_items) if model == "2PL" else rng.uniform(0.0, 0.3, n_items)
    upper = rng.uniform(0.85, 1.0, n_items) if model == "3PL_4PL" else np.ones(n_items)
    if model == "steep":
      slopes[:3] = 60.0
    items = np.column_stack([slopes, rng.normal(0.0, 1.2, n_items), guessing, upper])
    items[-1, 0] = 1e-9
    matrix = (rng.random((n_rows, n_items)) < 0.6).astype(float)
    matrix[0], matrix[1], matrix[2] = 1.0, 0.0, _NAN
    matrix[3] = _NAN
    matrix[3, -1] = 1.0
    matrix[50:][rng.random((n_rows - 50, n_items)) < 0.3] = _NAN

    together = estimator(matrix, items, **options)

    for row in range(n_rows):
      alone = estimator(matrix[row : row + 1], items, **options)
      if row < 50:
        np.testing.assert_array_equal(together.theta[row], alone.theta[0])
        np.testing.assert_array_equal(together.standard_errors[row], alone.standard_errors[0])
      else:
        np.testing.assert_allclose(together.theta[row], alone.theta[0], rtol=1e-12, atol=1e-14)
        se_rtol = 1e-6 if estimator is maximum_a_posteriori else 1e-12
        np.testing.assert_allclose(together.standard_errors[row], alone.standard_errors[0], rtol=se_rtol)
      assert together.evaluations[row] == alone.evaluations[0], row

  @pytest.mark.parametrize("bounds", [(-6.0, 6.0), None], ids=["bounded", "unbounded"])
  def test_edge_rows_are_searched_as_each_examinee_alone(self, bounds: tuple[float, float] | None) -> None:
    """Rows at the searches' edges get their estimates and evaluation counts alone, searched together.

    Each row answers two items of its own. In the first, the correct answer to an item of slope 100 at -6.1 and the
    incorrect one to an item at 13.5 leave a derivative exactly 0 at 6, which takes the upper bound. In the second,
    searched without bounds, a guessed correct answer and a slipped incorrect one, c = 0.5 and d = 0.5, give the
    likelihood the same limit, 0.5, at both infinities, which takes the lower. In the third, searched within bounds,
    slopes of 1e-30 make the likelihood exactly flat, which takes the middle of the tied points; without bounds it
    would move its range out until it warned. A batched search that took the first of tied points, the upper bound only
    on a strictly positive derivative, or the upper of two equal limits fails.
    """
    items = np.array([
      [100.0, -6.1, 0.0, 1.0],
      [100.0, 13.5, 0.0, 1.0],
      [10.0, 3.0, 0.5, 1.0],
      [10.0, -3.0, 0.0, 0.5],
      [1e-30, 0.0, 0.2, 1.0],
      [1e-30, 1.0, 0.2, 1.0],
    ])
    matrix = np.full((3, 6), _NAN)
    for row in range(3):
      matrix[row, 2 * row : 2 * row + 2] = [1.0, 0.0]
    matrix = matrix[[0, 1]] if bounds is None else matrix[[0, 2]]

    together = maximum_likelihood(matrix, items, bounds=bounds)

    for row in range(2):
      alone = maximum_likelihood(matrix[row : row + 1], items, bounds=bounds)
      np.testing.assert_array_equal(together.theta[row], alone.theta[0])
      assert together.evaluations[row] == alone.evaluations[0], row

  def test_examinees_with_no_items_get_the_prior_mode_together(self) -> None:
    """Several rows of a matrix with no items get the normal prior's mode and standard deviation, as one row does.

    Under N(0.3, 1) with no item the log-posterior is -(theta - 0.3)^2 / 2: the derivative points inward at both
    bounds, Newton's step from 0 lands on 0.3 and the next derivative, 0, ends it, and the posterior there is the fifth
    evaluation; the standard error is 1 / sqrt(1 / sigma^2). A batch that took the steepest slope of no items raised
    ValueError.
    """
    estimates = maximum_a_posteriori(np.zeros((2, 0)), np.zeros((0, 4)), log_prior=normal_log_prior(0.3, 1.0))

    np.testing.assert_array_equal(estimates.theta, [0.3, 0.3])
    np.testing.assert_allclose(estimates.standard_errors, [1.0, 1.0], rtol=1e-6)
    np.testing.assert_array_equal(estimates.evaluations, [5, 5])

  @pytest.mark.parametrize(
    ("estimator", "options"),
    [
      pytest.param(maximum_likelihood, {"bounds": (-6.0, 6.0)}, id="ml_bounded"),
      pytest.param(maximum_likelihood, {}, id="ml_unbounded"),
      pytest.param(weighted_likelihood, {}, id="wle"),
    ],
  )
  def test_examinees_with_no_items_have_no_estimate_together(
    self, estimator: Callable[..., AbilityEstimates], options: dict[str, object]
  ) -> None:
    """Several rows of a matrix with no items get NaN, an infinite standard error and no evaluation, as one row does.

    No response gives a constant likelihood, which every ability maximizes. A batched WLE that divided its chunk of
    2^20 floats by the points times no items raised ZeroDivisionError.
    """
    estimates = estimator(np.zeros((3, 0)), np.zeros((0, 4)), **options)

    np.testing.assert_array_equal(estimates.theta, [_NAN] * 3)
    np.testing.assert_array_equal(estimates.standard_errors, [math.inf] * 3)
    np.testing.assert_array_equal(estimates.evaluations, [0, 0, 0])

  def test_a_batch_searches_its_points_a_chunk_of_rows_at_a_time(self) -> None:
    """The memory of a batched search does not grow with its rows: 2,000 rows of steep items peak below 64 MB.

    With slopes of 60, each row has 2,401 points. A search that held every row's points at once, with their ties and
    their running count, peaked at 115 MB; a chunk of rows at a time peaks at about 34 MB.
    """
    rng = np.random.default_rng(1)
    items = np.column_stack([np.full(10, 60.0), rng.normal(0.0, 1.0, 10), np.full(10, 0.2), np.ones(10)])
    matrix = (rng.random((2000, 10)) < 0.5).astype(float)

    tracemalloc.start()
    try:
      maximum_likelihood(matrix, items, bounds=(-6.0, 6.0))
      peak = tracemalloc.get_traced_memory()[1]
    finally:
      tracemalloc.stop()

    assert peak < 64 * 2**20

  @pytest.mark.parametrize("estimator", _ESTIMATORS.values(), ids=_ESTIMATORS.keys())
  def test_no_estimate_comes_from_a_fallback(self, estimator: Callable[..., AbilityEstimates]) -> None:
    """Only a maximum likelihood fallback marks a row; a mask left uninitialized or True would mislabel estimates."""
    assert not estimator(_RESPONSES, _ITEMS).from_fallback.any()

  @pytest.mark.parametrize("estimator", _SEARCHES.values(), ids=_SEARCHES.keys())
  @pytest.mark.parametrize("tol", [0.0, -1e-6, math.nan])
  def test_a_tolerance_that_is_not_positive_is_rejected(
    self, estimator: Callable[..., AbilityEstimates], tol: float
  ) -> None:
    """A tolerance that is not positive fails before the search, not inside SciPy."""
    with pytest.raises(ValueError, match="tol must be positive"):
      estimator(_RESPONSES, _ITEMS, tol=tol)

  @pytest.mark.parametrize("estimator", _SEARCHES.values(), ids=_SEARCHES.keys())
  @pytest.mark.parametrize(
    "bounds",
    [
      pytest.param((3.0, -3.0), id="reversed"),
      pytest.param((1.0, 1.0), id="empty"),
      pytest.param((-math.inf, 6.0), id="infinite"),
      pytest.param((math.nan, 6.0), id="nan"),
    ],
  )
  def test_bounds_that_are_not_a_finite_interval_are_rejected(
    self, estimator: Callable[..., AbilityEstimates], bounds: tuple[float, float]
  ) -> None:
    """Bounds that are not a finite interval with low < high fail before the search, not inside SciPy."""
    with pytest.raises(ValueError, match="bounds must be finite with low < high"):
      estimator(_RESPONSES, _ITEMS, bounds=bounds)

  @pytest.mark.parametrize("estimator", [maximum_likelihood, maximum_a_posteriori], ids=["ml", "map"])
  def test_an_unknown_information_is_refused(self, estimator: Callable[..., AbilityEstimates]) -> None:
    """An information that is not an Information raises a ValueError naming it, before the search.

    Unchecked, a WLE formula such as "corrected" reached the standard error's match and failed there, after the search.
    """
    with pytest.raises(ValueError, match="'corrected' is not a valid Information"):
      estimator(_RESPONSES, _ITEMS, se="corrected")

  @pytest.mark.parametrize("estimator", _ESTIMATORS.values(), ids=_ESTIMATORS.keys())
  def test_items_of_the_wrong_shape_or_count_are_rejected(self, estimator: Callable[..., AbilityEstimates]) -> None:
    """Items that are not one (n, 4) row per column of the responses, or responses that are not 0, 1 or NaN, fail.

    Unchecked, a response matrix with fewer columns than items would be scored against the first items only.
    """
    with pytest.raises(ValueError, match="items must be an"):
      estimator(_RESPONSES, _ITEMS[:, :3])
    with pytest.raises(ValueError, match="one item per column"):
      estimator(_RESPONSES, _ITEMS[:3])
    with pytest.raises(ValueError, match="a response must be 0 or 1"):
      estimator(np.full((1, 4), 0.5), _ITEMS)

  @pytest.mark.parametrize("estimator", _ESTIMATORS.values(), ids=_ESTIMATORS.keys())
  @pytest.mark.parametrize(("column", "value"), [(0, _NAN), (1, _NAN), (1, math.inf)], ids=["nan_a", "nan_b", "inf_b"])
  @pytest.mark.parametrize("n_rows", [1, 3], ids=["one", "several"])
  def test_items_with_a_parameter_that_is_not_finite_are_rejected(
    self, estimator: Callable[..., AbilityEstimates], column: int, value: float, n_rows: int
  ) -> None:
    """An item with a NaN or infinite parameter fails before any search, naming the item, for one examinee or several.

    Unchecked, maximum likelihood and MAP gave -6 to every examinee for a NaN parameter, EAP raised an error that named
    the examinees and the WLE one that named nothing.
    """
    items = _ITEMS.copy()
    items[2, column] = value

    with pytest.raises(ValueError, match=r"items\[2\] is \[.*\]; item parameters must be finite numbers"):
      estimator(_RESPONSES[:n_rows], items)

  @pytest.mark.parametrize(
    "estimator",
    [
      pytest.param(functools.partial(maximum_likelihood, bounds=(0.5, 2.0)), id="ml"),
      pytest.param(functools.partial(maximum_a_posteriori, bounds=(0.5, 2.0)), id="map"),
      pytest.param(functools.partial(weighted_likelihood, bounds=(0.5, 2.0)), id="wle"),
    ],
  )
  def test_searches_stay_inside_their_bounds(self, estimator: Callable[..., AbilityEstimates]) -> None:
    """Responses whose estimate is 0 on [-6, 6] are estimated at the lower bound of [0.5, 2].

    A correct answer to a 1PL item at b = 1 and an incorrect one to an item at b = -1 make the likelihood, the test
    information and the standard normal prior symmetric about 0 and decreasing beyond it, so the likelihood, the
    posterior and the weighted likelihood all peak at 0 and fall across [0.5, 2]. A search that ignored its bounds
    returned 0.
    """
    items = np.array([[1.0, 1.0, 0.0, 1.0], [1.0, -1.0, 0.0, 1.0]])

    assert estimator(_rows([1.0, 0.0]), items).theta[0] == pytest.approx(0.5, abs=1e-5)

  @pytest.mark.parametrize(
    ("estimator", "expected"),
    [
      pytest.param(functools.partial(maximum_likelihood, bounds=(-1.0, 1.0)), 1.0, id="ml"),
      pytest.param(
        functools.partial(expected_a_posteriori, grid=QuadratureGrid.uniform(n_nodes=3, low=-1.0, high=1.0)),
        np.exp(-0.5) * np.tanh(0.5) / (np.exp(-0.5) + 0.5),
        id="eap",
      ),
      pytest.param(
        functools.partial(maximum_a_posteriori, bounds=(-1.0, 1.0)), brentq(lambda t: t - expit(-t), 0.0, 1.0), id="map"
      ),
      pytest.param(functools.partial(weighted_likelihood, bounds=(-1.0, 1.0)), 1.0, id="wle"),
    ],
  )
  @pytest.mark.parametrize("correct", [1.0, 0.0], ids=["correct", "incorrect"])
  def test_a_constant_pattern_has_a_finite_estimate_inside_the_bounds(
    self, estimator: Callable[..., AbilityEstimates], expected: float, correct: float
  ) -> None:
    """One answer to a 1PL item at b = 0 is estimated inside [-1, 1]; an incorrect one mirrors a correct one.

    With bounds the maximum likelihood estimate is the bound the answer points to. The WLE's root, b +- ln 3, is beyond
    the bounds, so its estimate is the bound. MAP with the standard normal prior solves theta = sigma(-theta). EAP
    weighs the nodes -1, 0 and 1 by e^(-1/2) sigma(-1), 1/2 and e^(-1/2) sigma(1) after a correct answer, a mean of
    e^(-1/2) tanh(1/2) / (e^(-1/2) + 1/2). An estimator that ignored its bounds returned +-1.10 (WLE) or +-inf (ML).
    """
    theta = estimator(_rows([correct]), np.array([[1.0, 0.0, 0.0, 1.0]])).theta[0]

    assert theta == pytest.approx(expected if correct else -expected, abs=1e-5)


class TestMaximumLikelihood:
  """The maximum likelihood estimate, over the extended real line or within bounds, and its fallback."""

  @pytest.mark.parametrize(
    "items",
    [
      pytest.param(
        np.array([
          [1.2, -1.5, 0.2, 1.0],
          [0.8, -0.6, 0.0, 1.0],
          [1.6, 0.0, 0.15, 1.0],
          [1.0, 0.7, 0.0, 0.92],
          [2.0, 1.3, 0.1, 1.0],
          [1.4, -0.3, 0.0, 0.95],
        ]),
        id="guessing_and_slipping",
      ),
      pytest.param(
        np.array([
          [1.2, -1.5, 0.0, 1.0],
          [0.8, -0.6, 0.0, 1.0],
          [1.6, 0.0, 0.0, 1.0],
          [1.0, 0.7, 0.0, 1.0],
          [2.0, 1.3, 0.0, 1.0],
          [1.4, -0.3, 0.0, 1.0],
        ]),
        id="2PL",
      ),
    ],
  )
  def test_estimate_is_the_maximum_of_the_likelihood(self, items: FloatArray) -> None:
    """Each examinee's estimate is the argmax of its log-likelihood, written out, on a grid 1e-4 apart.

    Some responses are missing. On items that guess and slip the search refines the best of its points; on 2PL items,
    whose log-likelihood is concave, it skips them. A search that read missing responses as incorrect, stopped at a
    local maximum, or refined toward a zero of the wrong derivative misses the grid's argmax.
    """
    responses = np.array([
      [1.0, 1.0, 0.0, 1.0, 0.0, 1.0],
      [1.0, _NAN, 1.0, 0.0, _NAN, 0.0],
      [0.0, 1.0, 1.0, _NAN, 0.0, _NAN],
    ])
    grid = np.linspace(-6.0, 6.0, 120_001)

    estimates = maximum_likelihood(responses, items)

    for row, theta in zip(responses, estimates.theta, strict=True):
      assert theta == pytest.approx(grid[np.argmax(_log_likelihood(grid, items, row))], abs=1e-4)

  @pytest.mark.parametrize(
    ("items", "responses", "infinite"),
    [
      pytest.param(
        [[1.0, 2.0, 0.25, 1.0], [1.5, -1.0, 0.0, 1.0]], [1.0, 0.0], False, id="a_maximum_above_the_limit_at_-5.6"
      ),
      pytest.param(
        [
          [1.97, -2.537, 0.0, 0.85],
          [1.613, -0.069, 0.25, 0.85],
          [2.319, -1.723, 0.25, 0.95],
          [1.817, -2.204, 0.0, 0.85],
          [1.401, 0.036, 0.25, 1.0],
        ],
        [0.0, 1.0, 0.0, 0.0, 1.0],
        False,
        id="a_maximum_beyond_-6_above_the_limit",
      ),
      pytest.param(
        [[1.17, -0.38, 0.0, 0.85], [1.78, 2.96, 0.1, 0.85]], [0.0, 1.0], False, id="a_maximum_beyond_6_above_the_limit"
      ),
      pytest.param(
        [[2.076, 2.492, 0.1, 0.85], [2.031, 1.022, 0.25, 1.0]], [1.0, 0.0], True, id="rising_to_the_limit_at_-inf"
      ),
      pytest.param(
        [
          [0.914, 0.166, 0.1, 0.95],
          [0.475, 0.084, 0.25, 0.95],
          [2.325, -2.052, 0.25, 0.85],
          [1.826, -1.874, 0.0, 0.85],
        ],
        [0.0, 0.0, 1.0, 0.0],
        True,
        id="a_local_maximum_below_the_limit_at_-inf",
      ),
      pytest.param(
        [[1.25, 1.313, 0.1, 0.85], [0.353, -1.438, 0.1, 1.0], [0.965, -1.703, 0.1, 1.0], [2.072, 2.647, 0.0, 0.95]],
        [0.0, 1.0, 1.0, 1.0],
        True,
        id="rising_to_the_limit_at_+inf",
      ),
      pytest.param(
        [[2.362, 2.953, 0.1, 0.85], [1.491, 1.296, 0.25, 0.85]], [1.0, 0.0], False, id="a_maximum_between_flat_tails"
      ),
    ],
  )
  def test_estimate_maximizes_the_likelihood_over_the_extended_real_line(
    self, items: list[list[float]], responses: list[float], infinite: bool
  ) -> None:
    """Responses that are neither all correct nor all incorrect get the maximizer over the extended real line.

    The reference compares the largest log-likelihood on a grid 1e-3 apart over [-120, 120] with the limits at -inf
    and +inf, the products of c or 1 - c, and of d or 1 - d, written out. The cases were found by a random search over
    3PL and 4PL patterns. A search that stopped at the end of [-6, 6] when the likelihood was below the limit there
    returned -inf for the second case, whose maximum at -8.39 is above the limit by 6e-6, and +inf for the third, whose
    maximum at 7.01 is above it by 3e-4; one that kept an interior maximum below a limit returned it for the fifth;
    Brent's search alone on [-6, 6] missed the maximum at 4.61 of the last. A finite estimate's standard error is the
    inverse root of the observed information there, written out; the Fisher information's differs on these items.
    """
    item_matrix, pattern = np.array(items), np.array(responses)
    grid = np.linspace(-120.0, 120.0, 240_001)
    values = _log_likelihood(grid, item_matrix, pattern)
    _, _, c, d = item_matrix.T
    with np.errstate(divide="ignore"):
      low = np.sum(np.log(np.where(pattern == 1, c, 1 - c)))
      high = np.sum(np.log(np.where(pattern == 1, d, 1 - d)))
    expected = (math.inf if high > low else -math.inf) if infinite else float(grid[np.argmax(values)])

    estimate = maximum_likelihood(_rows(pattern), item_matrix)

    assert (max(low, high) >= values.max()) == infinite
    assert estimate.theta[0] == pytest.approx(expected, abs=1e-3)
    assert estimate.standard_errors[0] == (
      math.inf
      if infinite
      else pytest.approx(_observed_information(estimate.theta[0], item_matrix, pattern) ** -0.5, rel=1e-9)
    )

  def test_a_search_that_cannot_settle_warns_from_the_callers_line(self) -> None:
    """Items of discrimination 1e-21 put the maximum near -6.9e20, beyond the reach of 64 moves; the search warns.

    The two items act as one, so the likelihood P (1 - P) peaks where P = 1/2, at a logit of -ln 2. A search that ran
    out of moves returned a point short of it, -2.2e20, as if it were the maximum.
    """
    items = np.array([[1e-21, -1.0, 0.25, 1.0], [1e-21, 1.0, 0.25, 1.0]])

    def estimate() -> AbilityEstimates:
      return maximum_likelihood(_rows([0.0, 1.0]), items)

    with pytest.warns(RuntimeWarning, match="without settling") as caught:
      estimates = estimate()

    call_line = estimate.__code__.co_firstlineno + 1
    assert {(warning.filename, warning.lineno) for warning in caught} == {(__file__, call_line)}
    assert -6.9e20 < estimates.theta[0] < -1e20
    assert [type(warning) for warning in estimates.warnings[0]] == [RuntimeWarning]
    assert [str(warning) for warning in estimates.warnings[0]] == [str(warning.message) for warning in caught]

  def test_a_search_that_cannot_settle_names_its_row_among_several(self) -> None:
    """Among several rows, the warning of a search that cannot settle names its row, which alone carries it.

    The first row is the case above; the second, all correct, has its supremum at +inf and settles at once. A warning
    without the row leaves a caller who estimated many examinees unable to tell whose estimate fell short.
    """
    items = np.array([[1e-21, -1.0, 0.25, 1.0], [1e-21, 1.0, 0.25, 1.0]])

    with pytest.warns(RuntimeWarning, match=r"^examinee in row 0: the maximum likelihood search .* without settling"):
      estimates = maximum_likelihood(np.array([[0.0, 1.0], [1.0, 1.0]]), items)

    assert [type(warning) for warning in estimates.warnings[0]] == [RuntimeWarning]
    assert str(estimates.warnings[0][0]).startswith("the maximum likelihood search")
    assert estimates.warnings[1] == ()

  @pytest.mark.parametrize(("correct", "expected"), [(1.0, math.inf), (0.0, -math.inf)], ids=["correct", "incorrect"])
  def test_a_constant_pattern_is_estimated_at_its_infinity(self, correct: float, expected: float) -> None:
    """Responses all correct get +inf and all incorrect -inf, with an infinite standard error and no evaluation.

    The likelihood of such responses rises (falls) with the ability whatever the items, so its supremum is reached
    only at the infinity. A search returned the end of its range instead, a Dodd step a finite value, and a standard
    error from an information at the estimate NaN or 0.
    """
    estimates = maximum_likelihood(np.array([[correct, _NAN, correct, correct]]), _ITEMS)

    assert (estimates.theta[0], estimates.standard_errors[0], estimates.evaluations[0]) == (expected, math.inf, 0)

  @pytest.mark.parametrize("se", ["observed", "fisher"])
  @pytest.mark.parametrize(("correct", "expected"), [(1.0, 2.5), (0.0, -1.5)], ids=["correct", "incorrect"])
  def test_bounds_give_a_constant_pattern_the_bound_it_points_to(
    self, correct: float, expected: float, se: str
  ) -> None:
    """With bounds, responses all correct get the upper bound and all incorrect the lower, with the SE at the bound.

    The standard error is the inverse root of the observed information or of the Fisher information at the bound, each
    written out; on these items, which guess and slip, the two differ. A search would return a point within its
    tolerance of the bound, an estimate without bounds the infinity, and a standard error from the other information,
    or from the information of every item rather than the answered ones, another value.
    """
    responses = np.array([correct, correct, _NAN, correct])
    information = {
      "observed": _observed_information(expected, _ITEMS, responses),
      "fisher": _information(expected, _ITEMS[[0, 1, 3]]),
    }

    estimates = maximum_likelihood(_rows(responses), _ITEMS, bounds=(-1.5, 2.5), se=se)

    assert estimates.theta[0] == expected
    assert estimates.standard_errors[0] == pytest.approx(information[se] ** -0.5, rel=1e-12)
    assert estimates.evaluations[0] == 0

  @pytest.mark.parametrize(
    ("se", "item", "bound"),
    [
      pytest.param("fisher", [38.22909834976266, 3.6434910802221747, 0.23818743069639164, 1.0], -6.0, id="fisher"),
      pytest.param("observed", [0.5, -1412.0, 0.0, 1.0], 6.0, id="observed"),
    ],
  )
  def test_a_subnormal_information_gives_an_infinite_standard_error_in_a_matrix_as_alone(
    self, se: str, item: list[float], bound: float
  ) -> None:
    """Two rows estimated at the bounds -6 and 6 get the standard errors each gets alone, one of them inf.

    For the Fisher information, the incorrect answer to a steep 3PL item puts the logit at -6 near -369; for the
    observed information, the correct answer to a 2PL item of slope 0.5 at -1412 puts it at 6 at 709, where the
    information is a^2 L (1 - L), about 3e-309. Either information there, written out, is a subnormal float whose
    reciprocal overflows, so the standard error is inf. A matrix that
    warned of the overflow, which a row alone does not, fails under the suite's warnings as errors.
    """
    items, matrix = np.array([item]), np.array([[1.0], [0.0]])
    response = matrix[0] if bound > 0 else matrix[1]
    information = _information(bound, items) if se == "fisher" else _observed_information(bound, items, response)

    together = maximum_likelihood(matrix, items, bounds=(-6.0, 6.0), se=se)

    assert 0.0 < information < 1.0 / np.finfo(float).max
    np.testing.assert_array_equal(together.theta, [6.0, -6.0])
    assert together.standard_errors[together.theta == bound][0] == math.inf
    for row in range(2):
      alone = maximum_likelihood(matrix[row : row + 1], items, bounds=(-6.0, 6.0), se=se)
      assert together.standard_errors[row] == alone.standard_errors[0], row

  @pytest.mark.parametrize("n_rows", [1, 2], ids=["alone", "in_a_matrix"])
  def test_a_curvature_that_is_not_negative_leaves_an_infinite_standard_error(self, n_rows: int) -> None:
    """A correct answer to a 3PL item far above the bound has a convex log-likelihood there: the observed SE is inf.

    The item [1, 0, 0.2, 1] answered correctly at -3, the upper bound of [-6, -3], has P = 0.237941, P' = 0.036141 and
    P'' = 0.032713, worked by hand, so its observed information (P'^2 - P P'') / P^2 is -0.114414, and its Fisher
    information 0.007204, an SE of 11.78. A standard error from the absolute value of the curvature, 2.96, from the
    square root of a negative number, NaN, or from the Fisher information fails.
    """
    items = np.array([[1.0, 0.0, 0.2, 1.0]])

    observed = maximum_likelihood(np.ones((n_rows, 1)), items, bounds=(-6.0, -3.0))
    fisher = maximum_likelihood(np.ones((n_rows, 1)), items, bounds=(-6.0, -3.0), se="fisher")

    assert _observed_information(-3.0, items, [1.0]) == pytest.approx(-0.114414, abs=1e-6)
    np.testing.assert_array_equal(observed.theta, [-3.0] * n_rows)
    np.testing.assert_array_equal(observed.standard_errors, [math.inf] * n_rows)
    np.testing.assert_allclose(fisher.standard_errors, [0.007204**-0.5] * n_rows, rtol=1e-4)

  @pytest.mark.parametrize("estimator", [maximum_likelihood, weighted_likelihood], ids=["ml", "wle"])
  def test_an_examinee_who_answered_nothing_has_no_estimate(self, estimator: Callable[..., AbilityEstimates]) -> None:
    """A row with every response missing gets NaN for the estimate and inf for its standard error, after no evaluation.

    Its likelihood is 1 everywhere, so every ability maximizes it, and it carries no information. The search returned
    a bound of its range, and a standard error of NaN or from the information of items not answered would be wrong.
    """
    estimates = estimator(np.full((1, 4), _NAN), _ITEMS)

    assert np.isnan(estimates.theta[0])
    assert estimates.standard_errors[0] == math.inf
    assert estimates.evaluations[0] == 0

  def test_standard_error_is_the_inverse_root_of_the_information_at_the_estimate(self) -> None:
    """Identical 1PL items at b = 0, half answered correctly, give theta = 0 and SE = 2 / sqrt(n).

    The likelihood P^k Q^k peaks where P = 1/2, at 0, where each item's information is 1/4: 16 answered items give 0.5
    and 4 give 1. An SE that was the variance, or from the information of every item rather than the answered ones,
    fails.
    """
    items = np.tile([1.0, 0.0, 0.0, 1.0], (16, 1))
    responses = np.array([[1.0, 0.0] * 8, [1.0, 0.0] * 2 + [_NAN] * 12])

    estimates = maximum_likelihood(responses, items)

    np.testing.assert_allclose(estimates.theta, [0.0, 0.0], atol=1e-6)
    np.testing.assert_allclose(estimates.standard_errors, [0.5, 1.0], rtol=1e-9)

  def test_tolerance_is_honoured(self) -> None:
    """A fine tolerance gives the maximum SciPy finds at 1e-12 on the written-out likelihood; a coarse one is cheaper.

    Near the maximum the log-likelihood changes by less than its rounding within about 1e-8, so the two agree to 1e-7.
    A search that ignored tol stopped at SciPy's default of 1e-5 whatever was asked, and took as many evaluations.
    """
    items = np.array([[1.2, -1.0, 0.0, 1.0], [0.8, 0.3, 0.0, 1.0], [1.6, 0.9, 0.0, 1.0], [1.1, -0.4, 0.0, 1.0]])
    pattern = np.array([1.0, 1.0, 0.0, 0.0])
    reference = minimize_scalar(
      lambda theta: -float(_log_likelihood(np.array(theta), items, pattern)),
      bounds=(-2.0, 2.0),
      method="bounded",
      options={"xatol": 1e-12},
    ).x

    coarse, fine = (maximum_likelihood(_rows(pattern), items, tol=tol) for tol in (1e-2, 1e-10))

    assert fine.theta[0] == pytest.approx(reference, abs=1e-7)
    assert coarse.theta[0] == pytest.approx(reference, abs=1e-2)
    assert coarse.evaluations[0] < fine.evaluations[0]

  @pytest.mark.parametrize("theta", [-4.0, -1.3, 0.0, 0.8, 3.5])
  def test_the_refinements_derivatives_are_the_log_likelihoods(self, theta: float) -> None:
    """The search's first and second derivatives equal central differences of the written-out log-likelihood.

    The items guess and slip. A wrong first derivative moves the estimate; a wrong second one only slows the search,
    whose bracket still converges, so only this comparison catches it.
    """
    items = np.array([[1.2, -1.5, 0.2, 1.0], [0.8, -0.6, 0.0, 0.9], [1.6, 0.0, 0.15, 0.95], [2.0, 1.3, 0.1, 1.0]])
    responses = np.array([1.0, 0.0, 1.0, 0.0])
    h = 1e-4
    below, at, above = _log_likelihood(np.array([theta - h, theta, theta + h]), items, responses)

    first, second = _search._Examinee.of(responses, items).derivatives(theta)  # noqa: SLF001

    assert first == pytest.approx((above - below) / (2 * h), rel=1e-6)
    assert second == pytest.approx((above - 2 * at + below) / h**2, rel=1e-5)

  def test_an_infinite_curvature_does_not_end_the_refinement(self) -> None:
    """A derivative of 5 with a curvature of -inf is no zero: the refinement bisects up to the bracket's upper end.

    Dividing the slope by the infinite curvature gave a step of 0, which ended the search at once where the slope was 5.
    """
    theta, evaluations = _search._newton(lambda _: (5.0, -math.inf), 0.0, -1.0, 1.0, 1e-6)  # noqa: SLF001

    assert theta == pytest.approx(1.0, abs=1e-6)
    assert evaluations > 1

  @pytest.mark.parametrize(("slope", "points"), [(1.0, 101), (10.0, 401), (1000.0, 2401)])
  def test_evaluations_count_the_search_points_and_the_refinement(self, slope: float, points: int) -> None:
    """Under the 3PL the count is the search points, each evaluation of the derivatives, and the refined point.

    The likelihood below falls across the whole range: the guessed correct answer to the far too hard item is worth c
    everywhere, and the incorrect answer to the easy one ever less. So the best point is the lower bound, its bracket
    reaches no lower, and one evaluation of the derivatives, pointing down, ends the refinement there. The points are
    101 for slopes up to 2.5, ceil(40 a) + 1 above, 401 for a slope of 10, and at most 2,401. A count of the refinement
    alone, without the search points, with points that ignore the slope, or with no cap on them, fails.
    """
    items = np.array([[slope, 10.0, 0.2, 1.0], [slope, -8.0, 0.2, 1.0]])

    estimates = maximum_likelihood(_rows([1.0, 0.0]), items, bounds=(-6.0, 6.0))

    assert estimates.theta[0] == -6.0
    assert estimates.evaluations[0] == points + 1 + 1

  @pytest.mark.parametrize("search", ["bounded", "unbounded", "map"])
  def test_steep_items_narrow_the_spacing_of_the_search_points(self, search: str) -> None:
    """A peak narrower than 0.06, between two steep items, is the estimate: the argmax of the written-out objective.

    A correct answer to the item of slope 56 at -0.62 and an incorrect one to the item of slope 36 at -0.68 meet in a
    peak above the plateau below only on [-0.651, -0.612], 0.115 higher in log-likelihood. Points 0.06 apart, as 201
    give, miss it and stop on the plateau; spaced by 0.3 / 56 they find it, with bounds, without them, and for MAP
    under a wide normal prior.
    """
    items = np.array([[56.0, -0.62, 0.05, 1.0], [36.0, -0.68, 0.16, 1.0]])
    pattern = np.array([1.0, 0.0])
    fine = np.linspace(-6.0, 6.0, 1_200_001)
    log_prior = -0.5 * (fine / 10.0) ** 2 if search == "map" else 0.0
    objective = _log_likelihood(fine, items, pattern) + log_prior
    if search == "map":
      estimates = maximum_a_posteriori(_rows(pattern), items, log_prior=normal_log_prior(0.0, 10.0))
    else:
      estimates = maximum_likelihood(_rows(pattern), items, bounds=(-6.0, 6.0) if search == "bounded" else None)

    assert estimates.theta[0] == pytest.approx(fine[np.argmax(objective)], abs=1e-4)

  def test_a_concave_likelihood_skips_the_search_points(self) -> None:
    """Without guessing or slipping the log-likelihood is concave, and a maximum beyond a bound costs two evaluations.

    The two 2PL items lie far below the range, so the derivative at the lower bound already points down: the estimate
    is that bound, after one evaluation of the derivatives and one of the log-likelihood there. A search that still
    evaluated the 101 points counts 103.
    """
    items = np.array([[1.0, -10.0, 0.0, 1.0], [1.0, -9.5, 0.0, 1.0]])

    estimates = maximum_likelihood(_rows([1.0, 0.0]), items, bounds=(-6.0, 6.0))

    assert estimates.theta[0] == -6.0
    assert estimates.evaluations[0] == 2


class TestFallback:
  """The estimator a maximum likelihood estimate falls back to where it is not finite."""

  _EAP = staticmethod(functools.partial(expected_a_posteriori, log_prior=normal_log_prior(0.0, 1.0)))

  def test_a_fallback_replaces_exactly_the_estimates_that_are_not_finite(self) -> None:
    """Rows whose estimate is infinite or NaN take the fallback's estimate, standard error and count; others are kept.

    The constant pattern and the unanswered row of the matrix are replaced by EAP on those rows alone, and the mask
    marks them. A fallback applied to every row, or to the infinite ones but not the unanswered one, or that shifted the
    other rows' values, fails.
    """
    plain = maximum_likelihood(_RESPONSES, _ITEMS)
    replaced = ~np.isfinite(plain.theta)
    substitute = self._EAP(_RESPONSES[replaced], _ITEMS)

    estimates = maximum_likelihood(_RESPONSES, _ITEMS, fallback=self._EAP)

    np.testing.assert_array_equal(estimates.from_fallback, [False, False, False, True, True])
    np.testing.assert_array_equal(estimates.from_fallback, replaced)
    for field in ("theta", "standard_errors", "evaluations"):
      np.testing.assert_array_equal(getattr(estimates, field)[~replaced], getattr(plain, field)[~replaced])
      np.testing.assert_array_equal(getattr(estimates, field)[replaced], getattr(substitute, field))

  def test_a_fallback_is_called_once_on_the_rows_it_replaces(self) -> None:
    """The fallback sees only the rows to replace, and the items, in one call, and is not called when none is needed.

    Calling it row by row, or with the whole matrix, fails; so does calling it for responses whose estimates are all
    finite.
    """
    calls: list[tuple[FloatArray, FloatArray]] = []

    def recording(responses: FloatArray, items: FloatArray) -> AbilityEstimates:
      calls.append((responses, items))
      return self._EAP(responses, items)

    maximum_likelihood(_RESPONSES, _ITEMS, fallback=recording)
    maximum_likelihood(_RESPONSES[:3], _ITEMS, fallback=recording)

    assert len(calls) == 1
    np.testing.assert_array_equal(calls[0][0], _RESPONSES[3:])
    np.testing.assert_array_equal(calls[0][1], _ITEMS)

  def test_a_fallbacks_warnings_name_the_callers_row_and_line(self) -> None:
    """A warning from the fallback names the examinee's row in the caller's matrix, from the caller's line.

    The fallback sees only the rows it replaces, here the third alone, after a wrong answer to a steep item that
    guesses, where the WLE's ranking integral does not converge. Passed through, its warning named row 0 of that
    sub-matrix and pointed at the line inside irtlib that called the fallback.
    """
    items = np.array([[1.0, 0.0, 0.0, 1.0], [200.0, 0.0, 0.2, 1.0]])
    responses = np.array([[1.0, 0.0], [1.0, 0.0], [_NAN, 0.0]])

    def estimate() -> AbilityEstimates:
      return maximum_likelihood(responses, items, fallback=weighted_likelihood)

    with pytest.warns(IntegrationWarning, match=r"^examinee in row 2: .*subdivisions") as caught:
      estimates = estimate()

    call_line = estimate.__code__.co_firstlineno + 1
    assert {(warning.filename, warning.lineno) for warning in caught} == {(__file__, call_line)}
    np.testing.assert_array_equal(estimates.from_fallback, [False, False, True])
    assert estimates.warnings[:2] == ((), ())
    assert [type(warning) for warning in estimates.warnings[2]] == [IntegrationWarning]
    assert "subdivisions" in str(estimates.warnings[2][0])

  def test_a_fallbacks_warnings_for_several_rows_are_renamed_by_the_callers_rows(self) -> None:
    """The fallback's warnings for several rows name each row as the caller's matrix numbers it.

    The fallback sees the second and fourth rows, its rows 0 and 1, and its ranking integral does not converge for its
    row 1, the caller's row 3, which alone carries the warning. A warning passed through unchanged would name row 1.
    """
    items = np.array([[1.0, 0.0, 0.0, 1.0], [200.0, 0.0, 0.2, 1.0]])
    responses = np.array([[1.0, 0.0], [1.0, _NAN], [1.0, 0.0], [_NAN, 0.0]])

    with pytest.warns(IntegrationWarning, match=r"^examinee in row 3: .*subdivisions"):
      estimates = maximum_likelihood(responses, items, fallback=weighted_likelihood)

    np.testing.assert_array_equal(estimates.from_fallback, [False, True, False, True])
    assert estimates.warnings[:3] == ((), (), ())
    assert [type(warning) for warning in estimates.warnings[3]] == [IntegrationWarning]

  def test_bounds_and_a_fallback_together_are_rejected(self) -> None:
    """With bounds every estimate is finite, so a fallback would never apply; the two together are an error."""
    with pytest.raises(ValueError, match="bounds and fallback cannot be given together"):
      maximum_likelihood(_RESPONSES, _ITEMS, bounds=(-4.0, 4.0), fallback=self._EAP)

  def test_a_fallback_that_returns_another_number_of_estimates_is_rejected(self) -> None:
    """A fallback that answers for the whole matrix instead of the rows it was given would scatter its estimates."""
    with pytest.raises(ValueError, match="estimates for 2 rows"):
      maximum_likelihood(_RESPONSES, _ITEMS, fallback=lambda _, items: self._EAP(_RESPONSES, items))

  def test_a_fallbacks_warning_from_a_line_called_again_is_shown_once(self) -> None:
    """Under the default filter, the fallback's warning from one line called three times is shown once.

    The second row falls back to the WLE, whose ranking integral does not converge. Catching the fallback's warnings to
    issue them again swaps the process's warning filters, which clears Python's record of the warnings shown, so the
    warning would be shown at every call.
    """
    items = np.array([[1.0, 0.0, 0.0, 1.0], [200.0, 0.0, 0.2, 1.0]])
    responses = np.array([[1.0, 0.0], [_NAN, 0.0]])

    with warnings.catch_warnings(record=True) as caught:
      warnings.simplefilter("default")
      for _ in range(3):
        maximum_likelihood(responses, items, fallback=weighted_likelihood)

    assert [type(warning.message) for warning in caught] == [IntegrationWarning]
    assert str(caught[0].message).startswith("examinee in row 1: ")

  @pytest.mark.parametrize("rows", [slice(None), slice(2, 4)], ids=["two_replaced", "one_replaced"])
  def test_a_fallbacks_own_warning_passes_through_unchanged(self, rows: slice) -> None:
    """A warning the fallback issues itself, outside its estimates, reaches the caller as issued, however many rows.

    Only the warnings of its estimates name the caller's rows. Renaming or prefixing the fallback's own warnings would
    put a row on a message that may not be about one.
    """

    def fallback(responses: FloatArray, items: FloatArray) -> AbilityEstimates:
      warnings.warn("the prior is improper", UserWarning, stacklevel=2)
      return self._EAP(responses, items)

    with pytest.warns(UserWarning, match="^the prior is improper$"):
      estimates = maximum_likelihood(_RESPONSES[rows], _ITEMS, fallback=fallback)

    assert all(row_warnings == () for row_warnings in estimates.warnings)

  def test_a_fallback_whose_warnings_miss_a_row_is_rejected(self) -> None:
    """A fallback whose warnings do not hold one entry per row it was given would scatter them over other rows."""

    def fallback(responses: FloatArray, items: FloatArray) -> AbilityEstimates:
      return dataclasses.replace(self._EAP(responses, items), warnings=())

    with pytest.raises(ValueError, match="the fallback returned 0 entries of warnings for 2 rows"):
      maximum_likelihood(_RESPONSES, _ITEMS, fallback=fallback)


class TestMaximumAPosteriori:
  """The posterior mode within the bounds, and its standard error."""

  @pytest.mark.parametrize(
    "items",
    [
      pytest.param(
        np.array([[1.2, -1.5, 0.2, 1.0], [0.8, -0.5, 0.0, 1.0], [1.6, 0.5, 0.25, 0.95], [1.0, 1.5, 0.1, 1.0]]),
        id="3PL_4PL",
      ),
      pytest.param(
        np.array([[1.2, -1.5, 0.0, 1.0], [0.8, -0.5, 0.0, 1.0], [1.6, 0.5, 0.0, 1.0], [1.0, 1.5, 0.0, 1.0]]), id="2PL"
      ),
    ],
  )
  def test_estimate_maximizes_the_log_posterior(self, items: FloatArray) -> None:
    """Every response pattern's estimate is the argmax of the log-likelihood plus the log-prior on a dense grid.

    The reference is written out, with the prior N(0.5, 0.8^2), for every pattern of answers to four items, all correct
    and all incorrect included, and with each item missing in turn. On 3PL and 4PL items the search refines the best of
    its points with the prior's derivatives; on 2PL items the log-posterior is concave and the search skips them. A
    prior dropped, scaled wrongly or added with the wrong sign, in the posterior or in its derivatives, fails.
    """
    mean, sd = 0.5, 0.8
    patterns = np.array(list(product([0.0, 1.0], repeat=4)))
    missing = np.where(np.eye(4, dtype=bool)[np.arange(16) % 4], _NAN, patterns)
    responses = np.vstack([patterns, missing])
    fine = np.linspace(-6.0, 6.0, 240_001)

    estimates = maximum_a_posteriori(responses, items, log_prior=normal_log_prior(mean, sd))

    for pattern, theta in zip(responses, estimates.theta, strict=True):
      log_posterior = _log_likelihood(fine, items, pattern) - 0.5 * ((fine - mean) / sd) ** 2
      assert theta == pytest.approx(fine[np.argmax(log_posterior)], abs=1e-4), pattern

  def test_evaluations_on_the_normal_priors_newton_path(self) -> None:
    """With no answered item and the prior N(0.3, 1) the log-posterior is -(theta - 0.3)^2 / 2, found in 5 evaluations.

    Its derivative points inward at both bounds, 2 evaluations; Newton's step from the middle, 0, lands on 0.3 exactly,
    and the derivative there, 0, ends the search, 2 more; the posterior at 0.3 is the fifth. Fails if the search
    evaluated its points, bisected, or counted the bounds or the posterior wrongly.
    """
    estimates = maximum_a_posteriori(
      _rows([_NAN]), np.array([[1.0, 0.0, 0.2, 1.0]]), log_prior=normal_log_prior(0.3, 1.0)
    )

    assert estimates.theta[0] == 0.3
    assert estimates.evaluations[0] == 5

  def test_a_prior_that_writes_into_the_abilities_it_is_given_raises(self) -> None:
    """A prior must not write into the abilities it is given, and one that does raises instead of moving the estimate.

    The prior below halves its argument in place. Given points it may write to, it halved the search's points too, and
    the estimate came out at half the mode, 0.39 where the written-out log-posterior peaks at 0.78.
    """

    def in_place_prior(theta: FloatArray) -> FloatArray:
      theta *= 0.5
      return -2.0 * theta**2

    with pytest.raises(ValueError, match="read-only"):
      maximum_a_posteriori(_rows([1.0, 0.0, 1.0, 1.0]), _ITEMS, log_prior=in_place_prior)

  def test_evaluations_add_the_refinement_to_the_search_points(self) -> None:
    """Each estimate counts the 201 search points plus every posterior evaluation of the refinement.

    The prior below records how many points each call evaluates it at: the search evaluates the posterior at 201
    points in one call, the refinement at one point per call, and the standard error's curvature, which is not a
    posterior evaluation, at three. A count that left out the refinement or added the curvature's points fails.
    """
    sizes: list[int] = []
    normal = normal_log_prior()

    def recording_prior(theta: FloatArray) -> FloatArray:
      sizes.append(theta.size)
      return normal(theta)

    estimates = maximum_a_posteriori(_rows([1.0, 0.0, 1.0, 1.0]), _ITEMS, log_prior=recording_prior)

    assert sizes.count(201) == 1
    assert estimates.evaluations[0] == 201 + sizes.count(1)

  _HARD_ITEMS = np.array([[1.2, 2.0, 0.0, 1.0], [1.4, 2.5, 0.0, 1.0], [1.1, 3.0, 0.0, 1.0]])

  @pytest.mark.parametrize(
    ("low", "high", "responses", "expected"),
    [
      pytest.param(-1.0, 1.0, [1.0, 0.0, 1.0], 1.0, id="mode_at_upper_edge"),
      pytest.param(-1.0, 1.0, [0.0, 0.0, 0.0], -1.0, id="mode_at_lower_edge"),
      pytest.param(-6.0, -5.0, [1.0, 0.0, 1.0], -5.0, id="support_away_from_the_data"),
    ],
  )
  def test_estimate_stays_inside_a_uniform_prior_narrower_than_the_bounds(
    self, low: float, high: float, responses: list[float], expected: float
  ) -> None:
    """The estimate lies in the prior's support, at the edge the likelihood points to.

    Outside the support the negative log-posterior is +inf, a flat region a bounded search cannot cross, so searching
    the whole bounds at once returned 6.0 in every case.
    """
    estimates = maximum_a_posteriori(_rows(responses), self._HARD_ITEMS, log_prior=uniform_log_prior(low, high))

    assert estimates.theta[0] == pytest.approx(expected, abs=1e-5)

  def test_estimate_stays_inside_a_prior_narrower_than_a_search_step(self) -> None:
    """Both neighbours of the only search point in the support lie outside it; the estimate still lies inside."""
    estimates = maximum_a_posteriori(_rows([1.0, 0.0, 1.0]), self._HARD_ITEMS, log_prior=uniform_log_prior(-0.01, 0.01))

    assert -0.01 <= estimates.theta[0] <= 0.01

  @pytest.mark.parametrize(
    ("low", "high"),
    [pytest.param(7.0, 8.0, id="beyond_the_bounds"), pytest.param(0.01, 0.05, id="between_search_points")],
  )
  def test_a_prior_without_mass_at_any_search_point_is_an_error(self, low: float, high: float) -> None:
    """A prior with no support at any search point leaves no mode to find; a search would return an arbitrary point."""
    with pytest.raises(ValueError, match="must contain at least one of them"):
      maximum_a_posteriori(_rows([1.0, _NAN, _NAN]), self._HARD_ITEMS, log_prior=uniform_log_prior(low, high))

  @pytest.mark.parametrize("mean", [0.5, 0.03], ids=["off_the_search_points", "midway_between_two_points"])
  def test_without_responses_the_estimate_is_the_prior_mode_within_tol(self, mean: float) -> None:
    """With no response the estimate is the prior's mode to within tol, not to the 0.06 between search points.

    A mode midway between two search points makes them tie, which is not a flat posterior: it must be refined too.
    """
    estimates = maximum_a_posteriori(
      np.full((1, 3), _NAN), self._HARD_ITEMS, log_prior=normal_log_prior(mean=mean, sd=1.0), tol=1e-8
    )

    assert estimates.theta[0] == pytest.approx(mean, abs=1e-6)

  def test_estimate_is_the_higher_mode_of_a_bimodal_prior(self) -> None:
    """The search takes the taller of two separated modes, wherever a local search from the middle would stop."""

    def log_prior(theta: FloatArray) -> FloatArray:
      low_mode = np.log(0.3) - 0.5 * ((theta + 2.0) / 0.3) ** 2
      high_mode = np.log(0.7) - 0.5 * ((theta - 2.0) / 0.3) ** 2
      return np.logaddexp(low_mode, high_mode)

    estimates = maximum_a_posteriori(np.full((1, 3), _NAN), self._HARD_ITEMS, log_prior=log_prior)

    assert estimates.theta[0] == pytest.approx(2.0, abs=1e-5)

  def test_estimate_is_the_middle_of_a_flat_posterior(self) -> None:
    """A uniform prior with no responses has no unique mode, so the middle of the bounds is returned.

    Neither the prior nor the data carry information, so the SE is infinite, and no refinement runs, so only the 201
    search points count. An SE of 0 or NaN, or a count that added a refinement, fails.
    """
    estimates = maximum_a_posteriori(np.full((1, 3), _NAN), self._HARD_ITEMS, log_prior=uniform_log_prior())

    assert estimates.theta[0] == pytest.approx(0.0, abs=1e-12)
    assert (estimates.standard_errors[0], estimates.evaluations[0]) == (math.inf, 201)

  @pytest.mark.parametrize("se", ["fisher", "observed"])
  @pytest.mark.parametrize("n_rows", [1, 2], ids=["alone", "in_a_matrix"])
  def test_standard_error_adds_the_normal_priors_precision_to_the_information(self, se: str, n_rows: int) -> None:
    """With an N(0, 0.8^2) prior and one 4PL item, the SE is 1 / sqrt(I + 1 / 0.8^2) at the estimate.

    I is the item's Fisher information, the default, or the observed information of the correct answer, each written
    out; on this item, which guesses and slips, they differ. An SE that left out the prior (the Fisher SE, 1.80 here),
    added its variance instead of its precision, subtracted the precision, or took the other information fails, for one
    examinee and for a matrix, which is searched apart.
    """
    items = np.array([[1.5, 0.5, 0.2, 0.95]])

    estimates = maximum_a_posteriori(np.ones((n_rows, 1)), items, log_prior=normal_log_prior(mean=0.0, sd=0.8), se=se)

    theta = estimates.theta[0]
    information = _information(theta, items) if se == "fisher" else _observed_information(theta, items, [1.0])
    np.testing.assert_allclose(estimates.standard_errors, 1.0 / math.sqrt(information + 1.0 / 0.8**2), rtol=1e-6)

  @pytest.mark.parametrize(
    ("low", "high", "responses", "edge"),
    [
      pytest.param(-6.0, 6.0, [1.0, 0.0, 0.0], None, id="inside_the_support"),
      pytest.param(-1.0, 1.0, [1.0, 1.0, 1.0], 1.0, id="at_the_edge_of_the_support"),
    ],
  )
  def test_standard_error_under_a_uniform_prior_is_the_fisher_one(
    self, low: float, high: float, responses: list[float], edge: float | None
  ) -> None:
    """A uniform prior adds nothing to the information, so the SE is 1 / sqrt(I) at the estimate, I written out.

    All correct answers to the three hard items put the mode at the upper edge of U(-1, 1), where the prior's
    curvature, a central difference, reaches outside the support and is not finite. Taking it as it is made the
    precision infinite and the SE 0; a prior term added inside the support fails too.
    """
    estimates = maximum_a_posteriori(_rows(responses), self._HARD_ITEMS, log_prior=uniform_log_prior(low, high))

    if edge is not None:
      assert estimates.theta[0] == pytest.approx(edge, abs=1e-5)
    assert estimates.standard_errors[0] == pytest.approx(
      1.0 / math.sqrt(_information(estimates.theta[0], self._HARD_ITEMS)), rel=1e-12
    )


class TestExpectedAPosteriori:
  """The posterior mean over a grid, and the posterior standard deviation."""

  @pytest.mark.parametrize(
    ("log_prior", "expected"),
    [
      pytest.param(None, 0.0, id="standard_normal"),
      pytest.param(normal_log_prior(mean=1.2, sd=0.5), 1.2, id="shifted"),
    ],
  )
  def test_without_responses_the_estimate_is_the_prior_mean(self, log_prior: LogPrior | None, expected: float) -> None:
    """With no response the estimate is the prior's mean; an estimator that ignored a given prior returns 0."""
    estimates = expected_a_posteriori(np.full((1, 4), _NAN), _ITEMS, log_prior=log_prior)

    assert estimates.theta[0] == pytest.approx(expected, abs=1e-12)

  @pytest.mark.parametrize("precomputed", [False, True], ids=["grid_and_log_prior", "grid_prior"])
  def test_estimate_is_the_posterior_mean_over_the_given_grid_prior_and_items(self, precomputed: bool) -> None:
    """The estimate weighs the given grid's nodes by the given prior and the answered items only.

    On the 3-node grid {-1, 0, 1} with a flat prior, a correct answer to item 1 (a = 1, b = 0) gives the nodes masses
    proportional to sigma(-1), 1/2 and sigma(1), which sum to 3/2, so the posterior mean is tanh(1/2) / 1.5 = 0.3081.
    Using item 0, which the examinee did not answer, gives 0.548, the default grid 2.759 and the default normal prior
    0.253, whether the grid and prior come apart or as one GridPrior.
    """
    items = np.array([[1.0, 3.0, 0.0, 1.0], [1.0, 0.0, 0.0, 1.0]])
    grid = QuadratureGrid.uniform(n_nodes=3, low=-1.0, high=1.0)
    if precomputed:
      estimates = expected_a_posteriori(_rows([_NAN, 1.0]), items, grid_prior=GridPrior(grid, uniform_log_prior()))
    else:
      estimates = expected_a_posteriori(_rows([_NAN, 1.0]), items, grid=grid, log_prior=uniform_log_prior())

    assert estimates.theta[0] == pytest.approx(np.tanh(0.5) / 1.5, rel=1e-12)

  def test_a_grid_prior_with_a_grid_or_a_log_prior_is_rejected(self) -> None:
    """A GridPrior replaces the grid and the prior, so giving either with it is an error, not a silent choice."""
    grid_prior = GridPrior(QuadratureGrid.uniform(), normal_log_prior())
    responses, items = _rows([1.0]), np.array([[1.0, 0.0, 0.0, 1.0]])

    with pytest.raises(ValueError, match="grid_prior replaces grid and log_prior"):
      expected_a_posteriori(responses, items, grid_prior=grid_prior, grid=QuadratureGrid.uniform(5))
    with pytest.raises(ValueError, match="grid_prior replaces grid and log_prior"):
      expected_a_posteriori(responses, items, grid_prior=grid_prior, log_prior=uniform_log_prior())

  def test_standard_error_is_the_posterior_standard_deviation(self) -> None:
    """The mean and the SE are those of the posterior over the given grid, computed here by brute force.

    The posterior weighs each node by the N(0.5, 1.2^2) prior and the 2PL and 4PL likelihood. An SE that was the
    posterior variance, the Fisher SE at the posterior mean, or the spread of the prior or of another grid fails.
    """
    items = np.array([[1.4, -0.5, 0.0, 1.0], [0.9, 0.8, 0.15, 0.95], [1.8, 0.2, 0.0, 1.0]])
    pattern = np.array([1.0, 0.0, 1.0])
    grid = QuadratureGrid.uniform(n_nodes=41, low=-4.0, high=4.0)
    mass = grid.weights * np.exp(-0.5 * ((grid.nodes - 0.5) / 1.2) ** 2 + _log_likelihood(grid.nodes, items, pattern))
    mass /= mass.sum()
    mean = mass @ grid.nodes

    estimates = expected_a_posteriori(_rows(pattern), items, grid=grid, log_prior=normal_log_prior(mean=0.5, sd=1.2))

    assert estimates.theta[0] == pytest.approx(mean, rel=1e-12)
    assert estimates.standard_errors[0] == pytest.approx(np.sqrt(mass @ (grid.nodes - mean) ** 2), rel=1e-12)

  def test_evaluations_count_one_per_grid_node(self) -> None:
    """Each estimate evaluates the likelihood once per grid node: 31, not the items answered nor the default 121."""
    estimates = expected_a_posteriori(_RESPONSES, _ITEMS, grid=QuadratureGrid.uniform(n_nodes=31))

    np.testing.assert_array_equal(estimates.evaluations, np.full(len(_RESPONSES), 31))


class TestNumberCorrectEap:
  """The EAP estimate of each number correct, its posterior standard deviation and the number's probability."""

  def test_a_number_correct_with_no_probability_on_the_grid_raises(self) -> None:
    """On 400 steep items at b = 0, a prior on [3, 6] gives the low numbers correct probability 0, which raises.

    At theta >= 3 each item is answered correctly with probability at least 1 / (1 + e^-6), so none correct has
    probability below (e^-6)^400, far under the smallest double. Fails if the call returns NaN estimates for those
    numbers with a RuntimeWarning, as a division by the probability would, instead of an error that says why.
    """
    items = np.tile([2.0, 0.0, 0.0, 1.0], (400, 1))
    grid = QuadratureGrid.uniform(21, 3.0, 6.0)

    with pytest.raises(ValueError, match=r"numbers correct, from 0, have probability 0 on the grid"):
      number_correct_eap(items, grid=grid, log_prior=uniform_log_prior(3.0, 6.0))

  def test_each_number_correct_pools_the_patterns_with_that_number(self) -> None:
    """Each number correct's posterior pools the 16 patterns of _ITEMS with that number, enumerated here.

    Thissen et al.'s brute-force method (1995, p. 41) for their Equations 1 and 4 to 8 (p. 40): a number's likelihood
    sums its patterns' likelihoods, written out for the 4PL, on a 41-node grid under an N(0.5, 1.2^2) prior. Fails if
    the probabilities are not normalized by the prior's masses, a number correct is shifted by one, the standard error
    is the variance, or the default grid or prior replaces the given ones.
    """
    grid = QuadratureGrid.uniform(n_nodes=41, low=-4.0, high=4.0)
    masses = grid.weights * np.exp(-0.5 * ((grid.nodes - 0.5) / 1.2) ** 2)
    joint = np.zeros((5, grid.nodes.size))  # numbers correct x nodes
    for pattern in product((0.0, 1.0), repeat=4):
      joint[int(sum(pattern))] += np.exp(_log_likelihood(grid.nodes, _ITEMS, np.array(pattern))) * masses / masses.sum()
    probability = joint.sum(axis=1)
    mean = joint @ grid.nodes / probability
    sd = np.sqrt(np.sum(joint * (grid.nodes - mean[:, np.newaxis]) ** 2, axis=1) / probability)

    estimates = number_correct_eap(_ITEMS, grid=grid, log_prior=normal_log_prior(mean=0.5, sd=1.2))

    np.testing.assert_allclose(estimates.probability, probability, rtol=1e-12)
    np.testing.assert_allclose(estimates.theta, mean, rtol=1e-12)
    np.testing.assert_allclose(estimates.standard_errors, sd, rtol=1e-12)

  def test_recovers_the_mean_ability_and_the_frequency_of_each_number_correct(self) -> None:
    """Among 200,000 examinees drawn from the prior, each number correct's mean ability is its estimate.

    The EAP of a number correct is the mean ability of the examinees with that number, and its probability their
    share (Thissen et al., 1995, p. 40, Equations 4 and 7). Each mean lies within four sampling errors, its posterior
    standard deviation over the root of the group's size, and each share within four binomial standard errors; the
    standard deviation of the abilities in each group is the standard error within 2%. Fails if the estimates come from
    another prior, or the probabilities belong to the next number correct.
    """
    rng = np.random.default_rng(20261128)
    theta = rng.normal(size=200_000)
    scores = draw_responses(theta, _ITEMS, rng=rng).sum(axis=1).astype(int)
    sizes = np.bincount(scores, minlength=5)
    means = np.bincount(scores, weights=theta, minlength=5) / sizes
    spreads = np.array([theta[scores == k].std() for k in range(5)])

    estimates = number_correct_eap(_ITEMS)

    assert np.all(np.abs(means - estimates.theta) < 4 * estimates.standard_errors / np.sqrt(sizes))
    shares = sizes / theta.size
    assert np.all(np.abs(shares - estimates.probability) < 4 * np.sqrt(shares * (1 - shares) / theta.size))
    np.testing.assert_allclose(spreads, estimates.standard_errors, rtol=0.02)

  def test_no_items_give_the_prior(self) -> None:
    """With no items, the only number correct, 0, has probability 1 and the mean and spread of the prior's masses.

    The masses of the N(0.5, 1.2^2) prior on the default grid, 121 nodes on [-6, 6], are written out here. Fails if the
    given prior or the default grid is ignored.
    """
    nodes = np.linspace(-6.0, 6.0, 121)
    masses = np.exp(-0.5 * ((nodes - 0.5) / 1.2) ** 2)
    masses /= masses.sum()
    mean = masses @ nodes

    estimates = number_correct_eap(np.zeros((0, 4)), log_prior=normal_log_prior(mean=0.5, sd=1.2))

    np.testing.assert_allclose(estimates.probability, [1.0], rtol=1e-15)
    np.testing.assert_allclose(estimates.theta, [mean], rtol=1e-12)
    np.testing.assert_allclose(estimates.standard_errors, [np.sqrt(masses @ (nodes - mean) ** 2)], rtol=1e-12)


class TestSequentialBayes:
  """Owen's sequential Bayesian estimate: a normal approximation of the posterior, updated one column at a time.

  The tests that compare with SciPy's integrals to 1e-9 give each update a grid of 401 nodes over 10 SDs either side,
  whose sums match the integrals to rounding.
  """

  def test_without_responses_the_estimate_is_the_prior(self) -> None:
    """A row with no response gets the prior's mean and SD and no evaluation; the standard normal's 0 and 1 fail."""
    estimates = sequential_bayes(np.full((2, 4), _NAN), _ITEMS, prior_mean=0.4, prior_sd=1.3)

    np.testing.assert_array_equal(estimates.theta, [0.4, 0.4])
    np.testing.assert_array_equal(estimates.standard_errors, [1.3, 1.3])
    np.testing.assert_array_equal(estimates.evaluations, [0, 0])

  def test_each_column_updates_the_normal_approximation_of_the_columns_before_it(self) -> None:
    """After each answered column, the estimate and SE are the moments of the last approximation times its likelihood.

    The reference chains SciPy integrals of the normal density times one 4PL response's likelihood, from the
    N(0.3, 1.2^2) prior, in column order. Each row answers one more column than the row before, and leaves the rest
    NaN. An estimator that computed the full posterior of all the responses (EAP), carried the variance where the SD
    belongs, updated the prior afresh at each response, counted a missing response, or took the columns in another
    order fails.
    """
    items = np.array([[1.8, 0.2, 0.0, 1.0], [1.4, -0.5, 0.0, 1.0], [0.9, 0.8, 0.15, 0.95]])
    responses = [True, False, True]
    reference = _sequential_moments(0.3, 1.2, items, responses)
    matrix = np.array([[1.0, _NAN, _NAN], [1.0, 0.0, _NAN], [1.0, 0.0, 1.0]])

    estimates = sequential_bayes(matrix, items, prior_mean=0.3, prior_sd=1.2, n_nodes=401, half_width=10.0)

    np.testing.assert_allclose(estimates.theta, [mean for mean, _ in reference[1:]], rtol=0, atol=1e-9)
    np.testing.assert_allclose(estimates.standard_errors, [sd for _, sd in reference[1:]], rtol=0, atol=1e-9)

  @pytest.mark.parametrize(
    ("guessing", "tolerance"),
    [
      pytest.param((0.05, 0.25), 2e-3, id="guessing_0_or_from_0.05"),
      pytest.param((0.0, 0.05), 3e-3, id="guessing_to_0.05"),
    ],
  )
  def test_an_update_is_as_accurate_as_its_page_states(self, guessing: tuple[float, float], tolerance: float) -> None:
    """With the defaults, an update's mean and SD are within the page's accuracy, in prior SDs, of SciPy's integrals.

    The items are those of the method page's first two rows: a * sd up to 4, b within 3 SDs of the mean and d of 0.95
    or 1, with c of 0 or from 0.05 to 0.25, within 2e-3, or c up to 0.05, within 3e-3: the page's worst cases, 1.06e-3
    and 2.38e-3, rounded up. A grid that stayed around the prior, too few nodes, or nodes that missed the response's
    side fails.
    """
    rng = np.random.default_rng(20261208)
    for _ in range(40):
      mean, sd = rng.uniform(-2.0, 2.0), rng.uniform(0.3, 2.0)
      low, high = guessing
      item = np.array([
        rng.uniform(0.05, 4.0) / sd,
        mean + sd * rng.uniform(-3.0, 3.0),
        rng.uniform(low, high) if low == 0.0 or rng.integers(2) else 0.0,
        rng.choice([0.95, 1.0]),
      ])
      correct = bool(rng.integers(2))
      reference = _normal_times_response_moments(mean, sd, item, correct)

      estimates = sequential_bayes(_rows([float(correct)]), item[np.newaxis], prior_mean=mean, prior_sd=sd)

      assert (estimates.theta[0], estimates.standard_errors[0]) == pytest.approx(reference, abs=tolerance * sd)

  @pytest.mark.parametrize(
    ("item", "correct"),
    [
      pytest.param([3.5, 1.8, 0.002, 0.95], True, id="guessed_correct"),
      pytest.param([3.5, -1.8, 0.05, 0.998], False, id="slipped_incorrect"),
    ],
  )
  @pytest.mark.parametrize("n_nodes", [21, 161])
  def test_an_update_keeps_the_share_its_floor_leaves_near_the_prior_mean(
    self, item: list[float], correct: bool, n_nodes: int
  ) -> None:
    """A response to a steep item with a small floor gives SciPy's moments, 1.716 and 0.709 from N(0, 1), to 1e-4.

    A correct answer to an item at b = 1.8 of c = 0.002 leaves 3.7% of the update in a copy of the prior, c times
    N(0, 1), around 0, and the rest above b; a slip on an item at b = -1.8 of d = 0.998 mirrors it. A grid of the
    update's mean +- 5 of its SDs cuts that copy off below -1.83, and misses the moments by 9.5e-3 with 21 nodes and
    1.3e-2 with 161: more nodes do not reach it.
    """
    reference = _normal_times_response_moments(0.0, 1.0, np.array(item), correct)

    estimates = sequential_bayes(_rows([float(correct)]), np.array([item]), n_nodes=n_nodes)

    assert reference == pytest.approx((1.7157 if correct else -1.7157, 0.709), abs=1e-4)
    assert (estimates.theta[0], estimates.standard_errors[0]) == pytest.approx(reference, abs=1e-4)

  @pytest.mark.parametrize(
    ("prior", "item", "correct", "grid"),
    [
      # The response moves the mean at most past the difficulty and one SD: 0.6 + 1 is nearer than 0.5 + 2 * 1^2.
      pytest.param((0.5, 1.0), [2.0, 0.6, 0.0, 1.0], True, (-4.5, 6.6), id="correct_past_the_difficulty"),
      # The response moves the mean at most a * sd^2 down: 1 - 0.6 * 2^2 is nearer than 0 - 2.
      pytest.param((1.0, 2.0), [0.6, 0.0, 0.0, 1.0], False, (-11.4, 11.0), id="incorrect_by_the_slope"),
    ],
  )
  def test_an_update_sums_over_a_grid_reaching_past_the_mean_on_the_response_side(
    self, prior: tuple[float, float], item: list[float], correct: bool, grid: tuple[float, float]
  ) -> None:
    """An update's first grid reaches half_width SDs past the mean, and on the response's side past its reach.

    The response moves the mean by at most a * sd^2, and the posterior lies within about one SD past the difficulty,
    so the default grid's 21 nodes span the hand-worked ``grid``; the reference writes out the sums on them, each node
    weighed by the normal density and the response's likelihood. These updates fit that grid, so it is the only one
    (21 evaluations). A grid that stayed 5 SDs either side of the mean, that reached past the mean on the other side,
    or that halved the end nodes' weights fails.
    """
    (mean, sd), (a, b, c, d) = prior, item
    nodes = np.linspace(*grid, 21)
    p = c + (d - c) * expit(a * (nodes - b))
    mass = np.exp(-0.5 * ((nodes - mean) / sd) ** 2) * (p if correct else 1.0 - p)
    mass /= mass.sum()
    reference_mean = float(mass @ nodes)
    reference_sd = math.sqrt(mass @ (nodes - reference_mean) ** 2)

    estimates = sequential_bayes(_rows([float(correct)]), np.array([item]), prior_mean=mean, prior_sd=sd)

    assert (estimates.theta[0], estimates.standard_errors[0]) == pytest.approx(
      (reference_mean, reference_sd), rel=1e-12
    )
    assert estimates.evaluations[0] == 21

  @pytest.mark.parametrize(
    ("mean", "item", "correct"),
    [
      pytest.param(-1.0, [6.0, 40.0, 0.0, 1.0], True, id="a6_b40_correct"),
      pytest.param(1.0, [6.0, -40.0, 0.0, 1.0], False, id="a6_b-40_incorrect"),
      pytest.param(-3.0, [8.0, 40.0, 0.0, 1.0], True, id="a8_b40_correct"),
      pytest.param(3.0, [8.0, -40.0, 0.0, 1.0], False, id="a8_b-40_incorrect"),
      pytest.param(0.0, [4.0, 10.0, 0.0, 1.0], True, id="a4_b10_correct"),
      pytest.param(0.0, [4.0, -10.0, 0.0, 1.0], False, id="a4_b-10_incorrect"),
      pytest.param(0.0, [4.0, 3.0, 0.0, 1.0], True, id="a4_b3_correct"),
      pytest.param(0.0, [4.0, -3.0, 0.0, 1.0], False, id="a4_b-3_incorrect"),
    ],
  )
  def test_an_answer_against_the_odds_on_a_steep_far_item_moves_the_whole_posterior(
    self, mean: float, item: list[float], correct: bool
  ) -> None:
    """A response to a steep item far from the mean gives the moments of SciPy's integrals, to 1e-3.

    Far below the difficulty a correct response's likelihood is proportional to exp(a * theta), so the update of
    N(mean, 1) is N(mean + a, 1): the posterior lies a SDs from the mean, past the 5 SDs of a grid around it, and
    an incorrect response mirrors it. A grid that stays around the approximation's mean puts the update at its edge
    (4.65 instead of 6 for a = 6 from N(0, 1)) with too small a spread, and fails.
    """
    reference = _normal_times_response_moments(mean, 1.0, np.array(item), correct)

    estimates = sequential_bayes(_rows([float(correct)]), np.array([item]), prior_mean=mean)

    assert (estimates.theta[0], estimates.standard_errors[0]) == pytest.approx(reference, abs=1e-3)

  @pytest.mark.parametrize("difficulty", [0.0, 4.75])
  @pytest.mark.parametrize(("n_nodes", "tolerance"), [(21, 0.05), (401, 0.006)])
  def test_a_step_like_item_truncates_the_approximation(
    self, difficulty: float, n_nodes: int, tolerance: float
  ) -> None:
    """A correct answer to an item of a = 1000 gives N(0, 1) cut below b, to the accuracy the nodes give a step.

    The cut normal's mean is lambda and its SD sqrt(1 + b lambda - lambda^2), with lambda = phi(b) / (1 - Phi(b)):
    0.798 and 0.603 at b = 0, 4.945 and 0.189 at b = 4.75. 21 nodes resolve these steps to 0.05 and 401 nodes to
    0.006. An update that kept its first grid, whose nodes are 0.55 and 0.79 apart, gives means of 0.96 and 5.25.
    """
    tail = 0.5 * math.erfc(difficulty / math.sqrt(2.0))
    ratio = math.exp(-0.5 * difficulty**2) / math.sqrt(2.0 * math.pi) / tail
    expected = (ratio, math.sqrt(1.0 + difficulty * ratio - ratio**2))

    estimates = sequential_bayes(_rows([1.0]), np.array([[1000.0, difficulty, 0.0, 1.0]]), n_nodes=n_nodes)

    assert (estimates.theta[0], estimates.standard_errors[0]) == pytest.approx(expected, abs=tolerance)

  def test_the_estimate_depends_on_the_order_of_the_columns(self) -> None:
    """The same two responses in the two orders give opposite estimates, where EAP gives 0 for both.

    A correct answer to an item at b = 1.5 and an incorrect one to an item at b = -1.5, both of a = 2.5, mirror each
    other about 0, as does the N(0, 1) prior: the full posterior is symmetric, so EAP's estimate is 0, and either
    order is the mirror image of the other, so the two estimates are opposite. The approximation after the first
    response is not the posterior, so they are not 0: the chain of SciPy integrals gives 0.1704. An estimator that
    sorted the columns or computed the full posterior gives one estimate for both orders.
    """
    items = np.array([[2.5, 1.5, 0.0, 1.0], [2.5, -1.5, 0.0, 1.0]])
    reference = _sequential_moments(0.0, 1.0, items, [True, False])[-1][0]

    forward = sequential_bayes(_rows([1.0, 0.0]), items).theta[0]
    backward = sequential_bayes(_rows([0.0, 1.0]), items[::-1]).theta[0]
    eap = expected_a_posteriori(np.array([[1.0, 0.0]]), items).theta[0]

    assert reference == pytest.approx(0.1704, abs=1e-4)
    assert forward == pytest.approx(reference, abs=1e-3)
    assert backward == pytest.approx(-forward, abs=1e-12)
    assert eap == pytest.approx(0.0, abs=1e-12)

  def test_one_response_moves_the_mean_its_way(self) -> None:
    """One correct response never moves the mean down, and one incorrect response never moves it up.

    Each of 20 priors, of SDs from 1e-4 to 3, updates 500 items of slopes from 1e-6 to 1e3, difficulties within 10 SDs
    of the mean and asymptotes of 3PL and 4PL items, by a correct and by an incorrect response. Owen's update of the
    mean has the sign of the response (van der Linden, 1998, p. 215); a grid that cut the posterior on the response's
    side moves it back, beyond the 1e-12 prior SDs of rounding allowed.
    """
    rng = np.random.default_rng(20261208)
    n_items = 500
    columns = np.arange(n_items)
    matrix = np.full((2 * n_items, n_items), _NAN)
    matrix[2 * columns, columns], matrix[2 * columns + 1, columns] = 1.0, 0.0
    for _ in range(20):
      prior_mean, prior_sd = rng.uniform(-3.0, 3.0), 10 ** rng.uniform(-4.0, math.log10(3.0))
      items = np.column_stack([
        10 ** rng.uniform(-6.0, 3.0, n_items),
        prior_mean + prior_sd * rng.uniform(-10.0, 10.0, n_items),
        rng.uniform(0.0, 0.3, n_items),
        rng.uniform(0.9, 1.0, n_items),
      ])

      moves = (sequential_bayes(matrix, items, prior_mean=prior_mean, prior_sd=prior_sd).theta - prior_mean) / prior_sd

      assert moves[0::2].min() >= -1e-12
      assert moves[1::2].max() <= 1e-12

  def test_an_estimate_past_the_ability_scale_is_returned_and_carried(self) -> None:
    """A mean past 6 is the estimate, and the next column updates the mean itself.

    From the N(5.5, 1) prior, a correct answer to an item at b = 9 moves the mean to 7.32 (SciPy's integrals), and an
    incorrect answer to an item at b = 4.5 then moves it to 5.33; starting that update from 6 would give 4.63. An
    estimator that kept its estimates within [-6, 6], or that carried 6 to the next update, fails.
    """
    items = np.array([[2.0, 9.0, 0.0, 1.0], [3.0, 4.5, 0.0, 1.0]])
    reference = _sequential_moments(5.5, 1.0, items, [True, False])

    estimates = sequential_bayes(
      np.array([[1.0, _NAN], [1.0, 0.0]]), items, prior_mean=5.5, n_nodes=401, half_width=10.0
    )

    assert reference[1][0] == pytest.approx(7.32, abs=0.01)
    np.testing.assert_allclose(estimates.theta, [reference[1][0], reference[2][0]], rtol=0, atol=1e-9)
    np.testing.assert_allclose(estimates.standard_errors, [reference[1][1], reference[2][1]], rtol=0, atol=1e-9)

  def test_evaluations_count_every_node_of_every_grid_of_every_update(self) -> None:
    """Two updates of two grids of 31 nodes each are 124 evaluations, and one update 62.

    A correct answer to an item of a = 6 at b = 40 moves N(0, 1) to N(6, 1): the first grid, from -5 to 5 + 6, is
    16 wide, more than 1.5 times the 10 SDs the update needs, so a second grid, 6 +- 5, gives the update. The same
    item again moves N(6, 1) to N(12, 1) the same way. A count of the last grid or the last update only, of one grid
    per update, or of a missing response, fails.
    """
    items = np.array([[6.0, 40.0, 0.0, 1.0], [6.0, 40.0, 0.0, 1.0]])

    estimates = sequential_bayes(np.array([[1.0, 1.0], [1.0, _NAN]]), items, n_nodes=31)

    np.testing.assert_array_equal(estimates.evaluations, [124, 62])

  def test_a_grid_of_one_sd_either_side_reaches_the_update(self) -> None:
    """With half_width 1, a correct answer to an item of a = 1 at b = 0 gives SciPy's moments from N(0, 1), to 1e-4.

    SciPy's integrals give 0.4132 and 0.9106. A grid of the update's mean +- 1 SD cuts off its tails, so it gives a
    smaller SD, and a grid recentred on that SD a smaller one still: a grid that never reaches the tails carries an SE
    of 1e-5, the floor.
    """
    item = np.array([1.0, 0.0, 0.0, 1.0])
    reference = _normal_times_response_moments(0.0, 1.0, item, True)

    estimates = sequential_bayes(_rows([1.0]), item[np.newaxis], half_width=1.0)

    assert reference == pytest.approx((0.4132, 0.9106), abs=1e-4)
    assert (estimates.theta[0], estimates.standard_errors[0]) == pytest.approx(reference, abs=1e-4)

  @pytest.mark.parametrize("n_examinees", [1, 2])
  def test_a_grid_that_holds_the_update_but_not_its_tails_is_not_the_last(self, n_examinees: int) -> None:
    """With half_width 2, a correct answer to an item of a = 1 at b = -3 gives SciPy's moments from N(0, 1), to 1e-4.

    SciPy's integrals give 0.0643 and 0.9734. The first grid, from -2 to 3, holds the update's mean +- 2 of its SDs and
    is narrow enough for them, but leaves 1.6% of the update's mass below -2: taken as the last, it gives 0.0894 and
    0.936. One examinee and a matrix of two are updated by separate code, so both are checked. A grid accepted without
    its tails fails.
    """
    item = np.array([1.0, -3.0, 0.0, 1.0])
    reference = _normal_times_response_moments(0.0, 1.0, item, True)

    estimates = sequential_bayes(np.ones((n_examinees, 1)), item[np.newaxis], half_width=2.0)

    assert reference == pytest.approx((0.0643, 0.9734), abs=1e-4)
    np.testing.assert_allclose(estimates.theta, reference[0], rtol=0, atol=1e-4)
    np.testing.assert_allclose(estimates.standard_errors, reference[1], rtol=0, atol=1e-4)

  def test_a_grid_too_coarse_for_its_update_does_not_space_the_tails_by_it(self) -> None:
    """An update on 5 nodes over 8 SDs either side takes fewer than 1,000 evaluations.

    Nodes 4 SDs apart put nearly all of an update's mass on one node, so the SD they give is far too small. Spacing
    the nodes of the next grid's tails by that SD, from N(0.868, 0.701^2) and an incorrect answer to an item of
    a = 6.67 at b = -3.52 of c = 0.2 and d = 0.95, takes 122,346 nodes for one update. Nodes this far apart do not
    resolve the update, whose SD is 0.70, so the test bounds only the cost.
    """
    item = np.array([[6.668279322057307, -3.5177998647876416, 0.2, 0.95]])

    estimates = sequential_bayes(
      _rows([0.0]), item, prior_mean=0.8679314275428249, prior_sd=0.700727600805119, n_nodes=5, half_width=8.0
    )

    assert estimates.evaluations[0] < 1000

  def test_rows_whose_grids_differ_are_each_estimated_as_alone(self) -> None:
    """Each row of a matrix gets, to the bit, the estimate, SE and evaluations it gets alone.

    After their different first answers, the three rows' updates by the second item need grids of 26 and 28 nodes at
    once, to reach their tails. Summing them in one array of the larger size, or with each row's nodes spread across
    the array rather than contiguous, adds them in another order than a row alone, and fails.
    """
    items = np.array([[0.5, 0.0, 0.0, 1.0], [3.5, 1.8, 0.002, 0.95]])
    matrix = np.array([[_NAN, 1.0], [1.0, 1.0], [0.0, 1.0]])

    together = sequential_bayes(matrix, items)
    alone = [sequential_bayes(matrix[[row]], items) for row in range(len(matrix))]

    np.testing.assert_array_equal(together.theta, [estimates.theta[0] for estimates in alone])
    np.testing.assert_array_equal(together.standard_errors, [estimates.standard_errors[0] for estimates in alone])
    np.testing.assert_array_equal(together.evaluations, [estimates.evaluations[0] for estimates in alone])

  def test_each_row_gets_its_estimate_alone_in_random_sessions_that_take_several_grids(self) -> None:
    """Across random sessions, each row of a matrix gets, to the bit, the estimate, SE and evaluations it gets alone.

    A matrix of one row is updated in floats and a matrix of many in arrays, with the same arithmetic. The 150
    sessions of 4 examinees and up to 12 items, some responses missing, mix steep and far items, floors from 0 to 0.3
    and ceilings from 0.8 to 1, prior SDs from 0.03 to 3, 5 to 21 nodes and half widths of 1, 2 and 5, so that grids are
    recentred and reach for the tails: 480 of the 600 rows take more than one grid for some update. A grid placed,
    tested or recentred otherwise by one of the two, or tails bounded with another response's asymptotes, gives a row
    alone another estimate, SE or evaluation count, and fails.
    """
    rng = np.random.default_rng(20261209)
    recentred = 0
    for _ in range(150):
      n_items = int(rng.integers(1, 13))
      items = np.column_stack([
        10 ** rng.uniform(-1.0, 1.5, n_items),
        rng.normal(0.0, 2.5, n_items),
        rng.choice([0.0, 0.002, 0.1, 0.3], n_items),
        rng.choice([1.0, 0.998, 0.9, 0.8], n_items),
      ])
      matrix = (rng.random((4, n_items)) < 0.5).astype(float)
      matrix[rng.random((4, n_items)) < 0.2] = _NAN
      prior_mean, prior_sd = rng.uniform(-2.0, 2.0), 10 ** rng.uniform(-1.5, 0.5)
      n_nodes, half_width = int(rng.choice([5, 9, 21])), float(rng.choice([1.0, 2.0, 5.0]))

      estimate = functools.partial(
        sequential_bayes, items=items, prior_mean=prior_mean, prior_sd=prior_sd, n_nodes=n_nodes, half_width=half_width
      )

      together = estimate(matrix)
      alone = [estimate(matrix[[row]]) for row in range(len(matrix))]

      np.testing.assert_array_equal(together.theta, [estimates.theta[0] for estimates in alone])
      np.testing.assert_array_equal(together.standard_errors, [estimates.standard_errors[0] for estimates in alone])
      np.testing.assert_array_equal(together.evaluations, [estimates.evaluations[0] for estimates in alone])
      recentred += int(np.sum(together.evaluations > n_nodes * np.sum(~np.isnan(matrix), axis=1)))
    assert recentred > 400

  def test_the_estimate_stays_close_to_eap_on_a_short_test(self) -> None:
    """On every pattern of a 5-item test, the estimate is within 0.1 standard errors of EAP's under the same prior.

    The reference is EAP's posterior mean on a grid 0.01 apart, for five 3PL items of guessing 0.2. The largest
    difference, 0.029, is 0.033 of EAP's standard error; it comes from the normal approximation, which is not the
    posterior once a second response is in. A grid too coarse to keep the approximation's spread, or an update that
    dropped the responses before it, fails the first assertion; an estimator that computed the full posterior fails
    the second.
    """
    items = np.array([
      [1.0, -1.0, 0.2, 1.0],
      [1.4, -0.3, 0.2, 1.0],
      [0.8, 0.2, 0.2, 1.0],
      [1.8, 0.8, 0.2, 1.0],
      [1.2, 1.5, 0.2, 1.0],
    ])
    matrix = np.array(list(product([0.0, 1.0], repeat=5)))
    reference = expected_a_posteriori(matrix, items, grid=QuadratureGrid.uniform(n_nodes=1201))

    differences = np.abs(sequential_bayes(matrix, items).theta - reference.theta)

    assert np.all(differences < 0.1 * reference.standard_errors)
    assert differences.max() > 1e-3

  @pytest.mark.parametrize(
    ("settings", "message"),
    [
      pytest.param({"prior_mean": math.nan}, "prior_mean must be finite", id="nan_mean"),
      pytest.param({"prior_mean": math.inf}, "prior_mean must be finite", id="infinite_mean"),
      pytest.param({"prior_sd": 0.0}, "prior_sd must be finite and at least 1e-05", id="zero_sd"),
      pytest.param({"prior_sd": -1.0}, "prior_sd must be finite and at least", id="negative_sd"),
      pytest.param({"prior_sd": 9e-6}, "prior_sd must be finite and at least", id="sd_below_the_floor"),
      pytest.param({"prior_sd": math.inf}, "prior_sd must be finite and at least", id="infinite_sd"),
      pytest.param({"prior_sd": math.nan}, "prior_sd must be finite and at least", id="nan_sd"),
      pytest.param({"n_nodes": 4}, "n_nodes must be at least 5", id="four_nodes"),
      pytest.param({"half_width": 0.5}, "half_width must be finite and at least 1", id="narrow_width"),
      pytest.param({"half_width": math.nan}, "half_width must be finite and at least 1", id="nan_width"),
      pytest.param({"half_width": math.inf}, "half_width must be finite and at least 1", id="infinite_width"),
    ],
  )
  def test_settings_that_give_no_usable_grid_are_rejected(self, settings: dict[str, float], message: str) -> None:
    """Settings that leave an update no usable prior or grid fail before the first update.

    A NaN or infinite prior, an SD below the 1e-5 the estimator reports as its least standard error, too few nodes, or a
    grid narrower than one SD either side would give NaN estimates or an error from NumPy mid-matrix.
    """
    with pytest.raises(ValueError, match=message):
      sequential_bayes(_RESPONSES, _ITEMS, **settings)  # ty: ignore[invalid-argument-type]


class TestWeightedLikelihood:
  """Warm's weighted likelihood estimate: the root of the modified score, its ranking, and its standard error."""

  _TWO_MAXIMA = np.array([[2.13, -2.78, 0.13, 0.95], [1.11, 2.02, 0.3, 0.9]])

  def test_estimate_solves_warms_modified_score_equation(self) -> None:
    """Every estimate is an interior root of Warm's modified score, written out, for every pattern of five answers.

    The items guess and slip, where the WLE is not the maximizer of L sqrt(I), so this checks Warm's defining equation
    directly; patterns with a missing response are included. A one-step correction of the MLE, MLE + J / (2 I^2),
    returned about 2670 for a pattern whose likelihood is maximized at the search bound.
    """
    items = np.array([
      [1.1, -1.2, 0.2, 1.0],
      [0.9, -0.4, 0.15, 0.97],
      [1.5, 0.1, 0.25, 1.0],
      [1.3, 0.8, 0.1, 0.93],
      [0.7, 1.6, 0.2, 1.0],
    ])
    patterns = np.array(list(product([0.0, 1.0], repeat=5)))
    responses = np.vstack([patterns, np.where(np.eye(5, dtype=bool)[np.arange(32) % 5], _NAN, patterns)])

    estimates = weighted_likelihood(responses, items)

    for pattern, theta in zip(responses, estimates.theta, strict=True):
      answered = ~np.isnan(pattern)
      assert -6.0 < theta < 6.0, pattern
      assert _warm_modified_score(theta, items[answered], pattern[answered]) == pytest.approx(0.0, abs=1e-4), pattern

  def test_without_guessing_the_estimate_maximizes_the_likelihood_times_the_root_information(self) -> None:
    """Without guessing or slipping, w = sqrt(I) (Warm, 1989, p. 431): the estimate maximizes log L + log I / 2.

    The reference is a dense grid search of log L + 0.5 log I, written out, over every response pattern.
    """
    items = np.column_stack([np.linspace(0.8, 2.0, 5), np.linspace(-1.5, 1.5, 5), np.zeros(5), np.ones(5)])
    grid = np.linspace(-6.0, 6.0, 12_001)
    p = _probability(grid, items)
    log_information = np.log(np.sum(items[:, 0] ** 2 * p * (1.0 - p), axis=1))
    patterns = np.array(list(product([0.0, 1.0], repeat=5)))

    estimates = weighted_likelihood(patterns, items)

    for pattern, theta in zip(patterns, estimates.theta, strict=True):
      reference = grid[np.argmax(_log_likelihood(grid, items, pattern) + 0.5 * log_information)]
      assert theta == pytest.approx(reference, abs=2e-3), pattern

  def test_exact_bias_is_small_and_below_the_first_order_bias_of_the_maximum_likelihood_estimate(self) -> None:
    """The WLE removes the MLE's first-order bias, -J / (2 I^2) (Warm, 1989, p. 430, Equation 6; p. 431), on 2PL items.

    The expected bias is computed exactly by enumerating all 2^8 response patterns, weighted by their probabilities.
    Wherever the MLE's first-order bias is above 0.05, the WLE's exact bias must be less than half of it. An estimator
    that returned the MLE, or that applied the correction with the wrong sign, doubling the bias, fails.
    """
    items = np.column_stack([np.linspace(0.8, 2.0, 8), np.linspace(-2.0, 2.0, 8), np.zeros(8), np.ones(8)])
    patterns = np.array(list(product([0.0, 1.0], repeat=8)))
    estimates = weighted_likelihood(patterns, items).theta

    for theta in (-2.0, -1.0, 0.0, 1.0, 2.0):
      p = _probability(np.array(theta), items)
      probabilities = np.prod(np.where(patterns == 1, p, 1.0 - p), axis=1)
      wle_bias = float(probabilities @ (estimates - theta))
      first = items[:, 0] * p * (1.0 - p)
      second = items[:, 0] * first * (1.0 - 2.0 * p)
      information = np.sum(first**2 / (p * (1.0 - p)))
      mle_bias = -np.sum(first * second / (p * (1.0 - p))) / (2.0 * information**2)

      assert abs(wle_bias) < 0.1, theta
      if abs(mle_bias) > 0.05:
        assert abs(wle_bias) < 0.5 * abs(mle_bias), theta

  def test_standard_error_is_the_inverse_root_of_the_information_at_the_estimate(self) -> None:
    """The SE is 1 / sqrt(I) at the WLE, I written out, without the correction of Magis and Raiche's Equation 14.

    The items guess and slip, so the WLE is not the MLE. An SE taken at the MLE, the variance 1 / I, or one with
    (I'J - IJ') / (2 I^2) added to the information, fails.
    """
    items = np.array([[1.2, -1.0, 0.2, 1.0], [0.8, 0.0, 0.1, 0.95], [1.6, 0.7, 0.25, 1.0], [1.0, 1.5, 0.0, 0.9]])

    estimates = weighted_likelihood(_rows([1.0, 1.0, 0.0, 1.0]), items)

    assert estimates.standard_errors[0] == pytest.approx(
      1.0 / math.sqrt(_information(estimates.theta[0], items)), rel=1e-12
    )

  @pytest.mark.parametrize(
    ("se", "factor"),
    [
      pytest.param("fisher", 4.0 / math.sqrt(3.0), id="fisher"),
      pytest.param("corrected", math.sqrt(8.0 / 3.0), id="corrected"),
      pytest.param("sandwich", 2.0 / math.sqrt(3.0), id="sandwich"),
    ],
  )
  def test_standard_errors_of_one_rasch_item_worked_by_hand(self, se: str, factor: float) -> None:
    """Each formula's standard error of one 1PL item answered correctly is its closed form, a multiple of 1 / a.

    The estimate is where P = 3/4. There, with a = 1.3, I = 3a^2/16, I' = -3a^3/32 and I'' = -3a^4/128, and J = I'
    when c = 0 and d = 1 (Warm, 1989, p. 449), so the derivative of J / (2I) is F = (I''I - I'^2) / (2 I^2) = -3a^2/16
    and I - F = 3a^2/8. Fisher's is 1 / sqrt(I) (p. 431), Magis and Raiche's 1 / sqrt(I - F) (2012, p. 6, Equation
    14) and Magis's sqrt(I) / |I - F| (2016, Section 3.1, Equations 19 and 20). A formula that took F with the wrong
    sign, or dropped it, fails.
    """
    a = 1.3

    estimates = weighted_likelihood(_rows([1.0]), np.array([[a, 0.2, 0.0, 1.0]]), se=se)

    assert estimates.theta[0] == pytest.approx(0.2 + math.log(3.0) / a, abs=1e-6)
    assert estimates.standard_errors[0] == pytest.approx(factor / a, rel=1e-9)

  def test_corrected_and_sandwich_standard_errors_with_guessing_match_a_central_difference(self) -> None:
    """With guessing, F is the central difference of J / (2I), both written out, and a negative I - F leaves no SE.

    Of the two patterns, two incorrect answers on the 3PL items, with the third item missing, have I - F < 0 at the
    estimate: Magis and Raiche's 1 / sqrt(I - F) (2012, p. 6, Equation 14) is NaN there, and Magis's
    sqrt(I) / |I - F| (2016, Section 3.1, Equations 19 and 20) is finite; the missing item is left out of every sum.
    The other pattern answers every item. Where c > 0, J is not I', so a derivative of J or of I written for the 1PL
    alone fails.
    """
    items = np.array([[0.8, -0.5, 0.23, 1.0], [2.3, -0.1, 0.28, 1.0], [1.4, 0.6, 0.1, 0.92]])
    responses = np.array([[0.0, 0.0, _NAN], [1.0, 0.0, 1.0]])
    step = 1e-5

    corrected = weighted_likelihood(responses, items, se="corrected")
    sandwich = weighted_likelihood(responses, items, se="sandwich").standard_errors

    for row, theta in enumerate(corrected.theta):
      answered = items[~np.isnan(responses[row])]
      information = _information(theta, answered)
      slope = (_warm_term(theta + step, answered) - _warm_term(theta - step, answered)) / (2.0 * step)
      assert sandwich[row] == pytest.approx(math.sqrt(information) / abs(information - slope), rel=1e-7), row
      if row == 0:
        assert information - slope < 0.0
        assert np.isnan(corrected.standard_errors[row])
      else:
        assert corrected.standard_errors[row] == pytest.approx(1.0 / math.sqrt(information - slope), rel=1e-7)

  @pytest.mark.parametrize("guessing", [0.0, 0.2])
  @pytest.mark.parametrize("b", [18.0, 40.0])
  def test_far_from_the_only_item_the_standard_errors_keep_their_closed_forms(self, guessing: float, b: float) -> None:
    """With the estimate at a bound far below its one item, where I is below 1e-30, F still has every digit.

    For one item J / (2I) is P'' / (2P') = a (1 - 2L) / 2, L the logistic, so F = -a^2 L (1 - L) exactly, and I is
    P'^2 / (P Q), written out with P and Q each from its own side of the logistic. F computed as (J'I - JI') / (2 I^2)
    subtracts two numbers of order a^2 I^2 that agree in every digit there: it gave 2.4e-7 for a standard error of
    2.3e21, and NaN once I^2 underflows.
    """
    a = 3.0
    items = np.array([[a, b, guessing, 1.0]])
    logistic, complement = expit(a * (6.0 - b)), expit(-a * (6.0 - b))
    p, q = guessing + (1.0 - guessing) * logistic, (1.0 - guessing) * complement
    information = (a * (1.0 - guessing) * logistic * complement) ** 2 / (p * q)
    modified = information + a**2 * logistic * complement

    corrected = weighted_likelihood(_rows([0.0]), items, se="corrected")
    sandwich = weighted_likelihood(_rows([0.0]), items, se="sandwich").standard_errors[0]

    assert corrected.theta[0] == 6.0
    assert corrected.standard_errors[0] == pytest.approx(1.0 / math.sqrt(modified), rel=1e-9)
    assert sandwich == pytest.approx(math.sqrt(information) / modified, rel=1e-9)

  @pytest.mark.parametrize("se", ["corrected", "sandwich"])
  def test_an_examinee_who_answered_no_item_has_an_infinite_standard_error(self, se: str) -> None:
    """An examinee who answered no item has no estimate and an infinite standard error, by every formula, silently.

    The other examinee keeps the standard error it has alone. Fails if the empty row's 0 / 0 leaves NaN or warns.
    """
    items = np.array([[1.2, -0.5, 0.2, 1.0], [0.9, 0.4, 0.0, 0.95]])
    responses = np.array([[_NAN, _NAN], [1.0, 0.0]])

    estimates = weighted_likelihood(responses, items, se=se)

    assert np.isnan(estimates.theta[0])
    assert estimates.standard_errors[0] == math.inf
    alone = weighted_likelihood(responses[1:], items, se=se).standard_errors[0]
    assert estimates.standard_errors[1] == pytest.approx(alone, rel=1e-12)

  def test_an_unknown_standard_error_is_refused(self) -> None:
    """A formula that is not a WleStandardError raises a ValueError naming it."""
    with pytest.raises(ValueError, match="'observed' is not a valid WleStandardError"):
      weighted_likelihood(_rows([1.0]), np.array([[1.0, 0.0, 0.0, 1.0]]), se="observed")

  @pytest.mark.parametrize(
    ("b", "correct", "expected"),
    [
      pytest.param(10.0, 1.0, 6.0, id="correct_beyond_the_upper_bound"),
      pytest.param(-10.0, 0.0, -6.0, id="incorrect_beyond_the_lower_bound"),
    ],
  )
  def test_without_a_root_the_estimate_is_the_bound_the_score_points_to(
    self, b: float, correct: float, expected: float
  ) -> None:
    """With no root in the bounds the estimate is the bound the modified score points to.

    For one 2PL item the weighted likelihood P^1.5 Q^0.5 peaks where P = 3/4 after a correct answer (1/4 after an
    incorrect one), at b +- ln 3 / a, beyond [-6, 6] for b = +-10.
    """
    estimates = weighted_likelihood(_rows([correct]), np.array([[1.0, b, 0.0, 1.0]]))

    assert estimates.theta[0] == expected

  def test_estimate_is_the_root_of_largest_weighted_likelihood(self) -> None:
    """Of several maxima the estimate is the global maximum of the weighted likelihood.

    The weighted log-likelihood is the integral of the modified score, so its maximum is found here by integrating the
    score written out on a fine grid, after checking that the scan sees at least two maxima.
    """
    pattern = np.array([1.0, 1.0])
    scan = np.linspace(-6.0, 6.0, 121)
    scan_scores = np.array([_warm_modified_score(theta, self._TWO_MAXIMA, pattern) for theta in scan])
    fine = np.linspace(-6.0, 6.0, 24_001)
    fine_scores = np.array([_warm_modified_score(theta, self._TWO_MAXIMA, pattern) for theta in fine])
    weighted = np.concatenate([[0.0], np.cumsum((fine_scores[1:] + fine_scores[:-1]) / 2 * np.diff(fine))])

    estimates = weighted_likelihood(_rows(pattern), self._TWO_MAXIMA)

    assert np.sum((scan_scores[:-1] > 0) & (scan_scores[1:] <= 0)) + (scan_scores[0] <= 0) + (scan_scores[-1] > 0) >= 2
    assert estimates.theta[0] == pytest.approx(fine[int(np.argmax(weighted))], abs=1e-3)

  @pytest.mark.parametrize(
    ("b", "theta", "correct"),
    [
      pytest.param(5.0, -2.0, 1.0, id="correct_on_a_far_too_hard_item"),
      pytest.param(-5.0, 2.0, 0.0, id="incorrect_on_a_far_too_easy_item"),
    ],
  )
  def test_modified_score_keeps_its_digits_where_the_probability_rounds_off(
    self, b: float, theta: float, correct: float
  ) -> None:
    """At a logit of +-70 one of P and Q is below 1e-30, and the score must keep it.

    For one item without guessing or slipping the modified score is a Q + a (Q - P) / 2 after a correct answer and
    -a P + a (Q - P) / 2 after an incorrect one. Computing Q as 1 - P and clipping P Q at machine epsilon lost the
    likelihood term entirely, leaving only the correction: 5 instead of 15 for the far-too-hard item.
    """
    a = 10.0
    p, q = expit(a * (theta - b)), expit(-a * (theta - b))

    examinee = _search._Examinee.of(np.array([correct]), np.array([[a, b, 0.0, 1.0]]))  # noqa: SLF001
    value = examinee.modified_score(theta)[0]

    assert value == pytest.approx((a * q if correct else -a * p) + a * (q - p) / 2.0, rel=1e-12)

  def test_evaluations_count_the_scan_the_root_search_and_the_ranking(self) -> None:
    """The count includes every modified-score evaluation: the scan, Brent's searches and the ranking integrals.

    The reference counts SciPy's own evaluations on the score written out: the 121-point scan, Brent's search in each
    interval where the score turns from + to -, less the two at its ends, which the scan has evaluated, and, with
    several candidates, the integral from the lower bound to each. A count that left out the Brent steps or the
    integrals, or counted the ends twice, fails.
    """
    cases = [
      (np.array([[1.0, 0.0, 0.0, 1.0], [1.2, 0.5, 0.0, 1.0]]), np.array([1.0, 0.0]), 1),
      (self._TWO_MAXIMA, np.array([1.0, 1.0]), 2),
    ]
    for items, pattern, n_candidates in cases:
      scan = np.linspace(-6.0, 6.0, 121)
      values = np.array([_warm_modified_score(theta, items, pattern) for theta in scan])
      brackets = np.flatnonzero((values[:-1] > 0) & (values[1:] <= 0)).tolist()
      score = functools.partial(_warm_modified_score, items=items, responses=pattern)
      searches = [brentq(score, scan[k], scan[k + 1], xtol=1e-6, full_output=True) for k in brackets]
      expected = 121 + sum(result.function_calls - 2 for _, result in searches)
      if len(searches) > 1:
        expected += sum(quad(score, -6.0, root, limit=200, full_output=1)[2]["neval"] for root, _ in searches)

      estimates = weighted_likelihood(_rows(pattern), items)

      assert len(searches) == n_candidates
      assert estimates.evaluations[0] == expected

  def test_a_scan_of_many_items_is_taken_a_few_rows_at_a_time(self) -> None:
    """With 3,000 items the scan takes two rows at a time, and each row still gets its estimate alone.

    A chunk of 2^20 floats holds the terms of two rows at 121 points and 3,000 items, so five rows take three chunks. A
    chunk written to the wrong rows, or a short one, gives another row's estimate or raises.
    """
    rng = np.random.default_rng(3000)
    items = np.column_stack([rng.uniform(0.5, 2.0, 3000), rng.normal(0.0, 1.0, 3000), np.zeros(3000), np.ones(3000)])
    matrix = np.full((5, 3000), _NAN)
    for row in range(5):
      answered = rng.choice(3000, 8, replace=False)
      matrix[row, answered] = rng.random(8) < 0.2 * (row + 1)

    together = weighted_likelihood(matrix, items)

    for row in range(5):
      alone = weighted_likelihood(matrix[row : row + 1], items)
      np.testing.assert_allclose(together.theta[row], alone.theta[0], rtol=1e-12)
      assert together.evaluations[row] == alone.evaluations[0], row

  def test_a_ranking_integral_that_does_not_converge_warns_from_the_callers_line(self) -> None:
    """A ranking integral that does not converge warns, naming the row, from the line that called the estimator.

    After a wrong answer to a steep item that guesses (a = 200, c = 0.2), the modified score spikes at b and quad runs
    out of its 200 subdivisions. quad returns that message instead of warning, so dropping it loses the warning, and a
    wrong stacklevel blames a line inside irtlib.
    """
    items = np.array([[1.0, 0.0, 0.0, 1.0], [200.0, 0.0, 0.2, 1.0]])
    responses = np.array([[1.0, _NAN], [_NAN, 0.0]])

    def estimate() -> AbilityEstimates:
      return weighted_likelihood(responses, items)

    with pytest.warns(IntegrationWarning, match=r"examinee in row 1: .*subdivisions") as caught:
      estimates = estimate()

    call_line = estimate.__code__.co_firstlineno + 1
    assert {(warning.filename, warning.lineno) for warning in caught} == {(__file__, call_line)}
    assert estimates.warnings[0] == ()
    assert ["examinee in row 1: " + str(warning) for warning in estimates.warnings[1]] == [
      str(warning.message) for warning in caught
    ]
    assert {type(warning) for warning in estimates.warnings[1]} == {IntegrationWarning}

  def test_the_warning_of_a_matrix_of_one_row_names_no_row(self) -> None:
    """A matrix of one row, as a package that estimates one examinee per call passes it, warns without naming a row.

    The row is the second of the case above alone. A warning naming row 0 would name a row the caller never wrote; the
    estimates carry the same warning.
    """
    items = np.array([[1.0, 0.0, 0.0, 1.0], [200.0, 0.0, 0.2, 1.0]])

    with pytest.warns(IntegrationWarning) as caught:
      estimates = weighted_likelihood(_rows([_NAN, 0.0]), items)

    assert caught
    assert not any(str(warning.message).startswith("examinee in row") for warning in caught)
    assert [str(warning) for warning in estimates.warnings[0]] == [str(warning.message) for warning in caught]
