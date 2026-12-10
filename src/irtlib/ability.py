"""Ability estimation: each examinee's ability, with its standard error, from responses to items of known parameters.

Each estimator takes a response matrix with one row per examinee and one column per item, holding 1, 0 or NaN where the
examinee did not answer the item, and the items, one row ``[a, b, c, d]`` per column, and returns an
:py:class:`AbilityEstimates`. :py:func:`sequential_bayes` takes the answered items in column order, the order they were
given; the other estimators ignore the order of the columns. :py:func:`number_correct_eap`, whose estimate depends on
the number correct alone, takes the items only and returns a :py:class:`NumberCorrectEstimates`, one entry per number
correct.

A warning about one examinee's estimate comes from the line that called the estimator and names the examinee's row
when the matrix has more than one; the result's ``warnings`` keep it, without the row.
"""

import contextlib
import functools
import math
import operator
import os
import warnings
from collections.abc import Callable, Generator, Iterable
from contextvars import ContextVar
from dataclasses import dataclass, replace
from enum import StrEnum
from pathlib import Path
from typing import Self, assert_never, override

import numpy
import numpy.typing as npt
from scipy.integrate import IntegrationWarning, quad
from scipy.special import log_expit, log_ndtr

from . import irt
from ._responses import responses_and_items
from ._search import (
  _SEARCH_POINTS,
  _BatchObjective,
  _Bounds,
  _Derivatives,
  _Examinee,
  _maxima,
  _maximum,
  _PriorTerms,
  _root,
  _roots,
  _Rows,
)
from ._text import Column, counted, listed, summary, table
from .irt import THETA_MAX_EXTENDED, THETA_MIN_EXTENDED, _curve, _log_response_probability
from .quadrature import (
  GridPrior,
  LogPrior,
  QuadratureGrid,
  _normalized_and_log_sums,
  _NormalLogPrior,
  normal_log_prior,
  posterior,
  posterior_mean,
  posterior_variance,
  prior_masses,
)
from .typing import BoolArray, FloatArray, IntArray

# Step of the central difference that gives a prior's curvature at the posterior mode.
_CURVATURE_STEP = 1e-4
# Points on which Warm's modified score is scanned to bracket its roots: 0.1 apart on [-6, 6].
_SCAN_POINTS = 121
# How often the maximum likelihood search without bounds may move an end of its range out, doubling the distance each
# time: past 6 * 2**64, about 1e20, only items of a vanishing discrimination still change the likelihood.
_MAX_EXTENSIONS = 64
# The package's directory, whose frames a warning skips, so that it points at the caller's line.
_PACKAGE = str(Path(__file__).parent) + os.sep
# How a warning about one examinee begins: the examinee's row in the response matrix.
_ROW = "examinee in row {}: "
# Set while code in irtlib that calls an estimator issues the estimator's warnings itself, with the rows of its own
# matrix: the estimator keeps them in its result without issuing them. A context variable, unlike the warning filters,
# is the calling thread's alone.
_QUIET: ContextVar[bool] = ContextVar("_QUIET", default=False)
# Log-likelihoods closer than this, relative to their size, count as equal: the rounding of a sum over the items.
_RELATIVE_SLACK = 1e-12
# The fewest nodes of a grid of an update of sequential_bayes, catsim's.
_MIN_UPDATE_NODES = 5
# The smallest standard deviation of sequential_bayes's prior and of the approximation it carries to its next update. A
# grid a few such SDs wide still has width at the extremes of the ability scale, where floating-point spacing is ~1e-15.
_MIN_SD = 1e-5
# The most grids one update of sequential_bayes sums over; the last one gives the update when none passes its check.
_MAX_GRIDS = 30
# How many times wider than half_width standard deviations either side of the update's mean a grid of an update of
# sequential_bayes may be, so that its nodes resolve the update.
_MAX_WIDTH_RATIO = 1.5
# The most of an update of sequential_bayes's mass its grid may leave past either end.
_TAIL_MASS = 1e-6
_LOG_TAIL_MASS = math.log(_TAIL_MASS)
# How finely, and in how many rounds, an update's grid searches how far its tails need it to reach: the bracket shrinks
# to 32^-3, about 3e-5, of its first width.
_TAIL_CANDIDATES = 32
_TAIL_ROUNDS = 3
# log(2 pi) / 2, the log of the normal density's constant.
_LOG_ROOT_TWO_PI = 0.5 * math.log(2.0 * math.pi)


@functools.cache
def _default_grid() -> QuadratureGrid:
  """Return the grid of EAP estimates without one, built once and never handed out."""
  return QuadratureGrid.uniform()


@functools.cache
def _default_prior() -> LogPrior:
  """Return the standard normal prior of EAP and MAP estimates without one, built once."""
  return normal_log_prior()


@dataclass(frozen=True, slots=True)
class AbilityEstimates:
  """Each examinee's ability estimate, its standard error, and the evaluations of the estimator's objective it took.

  Printed, it names the examinees estimated by the fallback or with warnings, and shows a table of each examinee's
  values.

  Parameters
  ----------
  theta : numpy.ndarray
      The estimates, one per row of the response matrix.
  standard_errors : numpy.ndarray
      Their standard errors, by the estimator's formula.
  evaluations : numpy.ndarray
      For each examinee, the number of evaluations of the estimator's objective, the likelihood, the posterior or
      Warm's modified score, or of the objective's derivatives, each ability of a grid counted once.
  from_fallback : numpy.ndarray
      For each examinee, whether its estimate, standard error, evaluations and warnings are those of the fallback
      estimator of :py:func:`maximum_likelihood`; False everywhere for the other estimators.
  warnings : tuple[tuple[Warning, ...], ...]
      For each examinee, the warnings about its estimate, each a :py:class:`Warning` of the category it is issued
      with, whose message leaves out the examinee's row; empty where there are none.
  """

  theta: FloatArray
  standard_errors: FloatArray
  evaluations: IntArray
  from_fallback: BoolArray
  warnings: tuple[tuple[Warning, ...], ...]

  @override
  def __repr__(self) -> str:
    """Return the class and the number of examinees, on one line."""
    return f"AbilityEstimates(n_examinees={self.theta.size})"

  @override
  def __str__(self) -> str:
    """Return the examinees estimated by the fallback or with warnings, and a table of every examinee's values."""
    warned = numpy.array([bool(found) for found in self.warnings], dtype=bool)
    columns = [
      Column("theta", self.theta),
      Column("standard_errors", self.standard_errors),
      Column("evaluations", self.evaluations),
      Column("from_fallback", self.from_fallback),
    ]
    return summary(
      f"AbilityEstimates of {counted(self.theta.size, 'examinee')}",
      [("from_fallback", _examinees(self.from_fallback)), ("warnings", _examinees(warned))],
      rows=table(columns, self.theta.size),
    )


def _examinees(chosen: BoolArray) -> str:
  """Return how many examinees a mask chooses and the first of their rows, such as ``2 examinees: 4, 17``."""
  rows = numpy.flatnonzero(chosen)
  if not rows.size:
    return "none"
  return f"{counted(rows.size, 'examinee')}: {listed(rows)}"


def _check_tol(tol: float) -> float:
  """Return ``tol`` as a float, after checking that it is positive.

  Returns
  -------
  float
      The tolerance.

  Raises
  ------
  ValueError
      If ``tol`` is not positive, NaN included.
  """
  if not tol > 0:
    msg = f"tol must be positive, got {tol}"
    raise ValueError(msg)
  return float(tol)


def _check_bounds(bounds: _Bounds) -> _Bounds:
  """Return ``bounds`` as floats, after checking that they are finite with low < high.

  Returns
  -------
  tuple[float, float]
      The lower and the upper bound.

  Raises
  ------
  ValueError
      If either bound is not finite, or the lower bound is not below the upper one.
  """
  low, high = bounds
  if not (math.isfinite(low) and math.isfinite(high) and low < high):
    msg = f"bounds must be finite with low < high, got {bounds}"
    raise ValueError(msg)
  return float(low), float(high)


def _answered(matrix: FloatArray, items: FloatArray) -> Iterable[tuple[FloatArray, FloatArray]]:
  """Yield each examinee's responses and items, the items it did not answer left out."""
  for row in matrix:
    answered = ~numpy.isnan(row)
    yield row[answered], items[answered]


def _estimates(rows: Iterable[tuple[float, float, int, tuple[Warning, ...]]]) -> AbilityEstimates:
  """Return the estimates, standard errors, evaluation counts and warnings of the examinees, one tuple per examinee."""
  values = list(rows)
  return AbilityEstimates(
    theta=numpy.array([value[0] for value in values], dtype=float),
    standard_errors=numpy.array([value[1] for value in values], dtype=float),
    evaluations=numpy.array([value[2] for value in values], dtype=int),
    from_fallback=numpy.zeros(len(values), dtype=bool),
    warnings=tuple(value[3] for value in values),
  )


@contextlib.contextmanager
def _quiet() -> Generator[None]:
  """Keep the estimators called within from issuing their warnings, which their results still hold."""
  token = _QUIET.set(True)
  try:
    yield
  finally:
    _QUIET.reset(token)


def _no_warnings(n_examinees: int) -> tuple[tuple[Warning, ...], ...]:
  """Return the warnings of examinees whose estimates gave none."""
  return ((),) * n_examinees


def _warn(found: tuple[tuple[Warning, ...], ...]) -> None:
  """Issue each examinee's warnings from the line that called irtlib, naming its row when there are several rows."""
  if _QUIET.get():
    return
  for row, row_warnings in enumerate(found):
    prefix = _ROW.format(row) if len(found) > 1 else ""
    for warning in row_warnings:
      warnings.warn(prefix + str(warning), type(warning), skip_file_prefixes=(_PACKAGE,))


def expected_a_posteriori(
  responses: npt.ArrayLike,
  items: FloatArray,
  *,
  grid: QuadratureGrid | None = None,
  log_prior: LogPrior | None = None,
  grid_prior: GridPrior | None = None,
) -> AbilityEstimates:
  """Return each examinee's EAP estimate, the mean of its posterior over a grid, with the posterior standard deviation.

  Every estimate is finite, whatever the responses; an examinee who answered no item gets the prior's mean and standard
  deviation on the grid. The evaluation count is the number of grid nodes.

  The :doc:`/methods/ability/eap` page gives the method, its sources and the origin of each default.

  Parameters
  ----------
  responses : array_like
      The response matrix, one row per examinee and one column per item: 1 or True for a correct response, 0 or
      False for an incorrect one, and NaN for a missing one.
  items : numpy.ndarray
      The items ``[a, b, c, d]``, a matrix of shape ``(n, 4)``, one row per column of ``responses``, with ``a > 0``
      and ``0 <= c < d <= 1``.
  grid : QuadratureGrid or None, optional
      The nodes the posterior is computed on. Default is ``QuadratureGrid.uniform()``, 121 nodes on [-6, 6].
  log_prior : LogPrior or None, optional
      The prior's log-density. Default is ``normal_log_prior()``, the standard normal.
  grid_prior : GridPrior or None, optional
      A grid and prior evaluated once, in place of ``grid`` and ``log_prior``, for a caller that estimates with the
      same ones many times. Default is None.

  Returns
  -------
  AbilityEstimates
      The posterior means, the posterior standard deviations and the grid's size, one of each per examinee.

  Raises
  ------
  TypeError
      If the responses are neither Booleans, integers nor floats.
  ValueError
      If ``grid_prior`` is given together with ``grid`` or ``log_prior``. Also if ``items`` is not an ``(n, 4)``
      matrix of finite numbers, ``responses`` is not a matrix with one column per item, a response is not 0, 1 or NaN,
      or the log-prior is NaN or +inf at a node or has no mass on the grid.

  Examples
  --------
  >>> import numpy
  >>> items = numpy.array([[1.0, -1.0, 0.0, 1.0], [1.5, 0.0, 0.2, 1.0], [0.8, 1.0, 0.0, 0.95]])
  >>> estimates = expected_a_posteriori(numpy.array([[1, 0, numpy.nan], [1, 1, 1]]), items)
  >>> estimates.theta.round(4), estimates.standard_errors.round(4)
  (array([-0.2809,  0.8555]), array([0.7837, 0.828 ]))
  """
  if grid_prior is None:
    grid = _default_grid() if grid is None else grid
    nodes = grid.nodes
    post = posterior(
      irt.log_likelihood(nodes, responses, items), grid, _default_prior() if log_prior is None else log_prior
    )
  elif grid is None and log_prior is None:
    nodes = grid_prior.nodes
    post = grid_prior.posterior(irt.log_likelihood(nodes, responses, items))
  else:
    msg = "grid_prior replaces grid and log_prior: give either grid_prior or them"
    raise ValueError(msg)
  n_examinees = post.shape[0]
  return AbilityEstimates(
    theta=posterior_mean(post, nodes),
    standard_errors=numpy.sqrt(posterior_variance(post, nodes)),
    evaluations=numpy.full(n_examinees, nodes.size),
    from_fallback=numpy.zeros(n_examinees, dtype=bool),
    warnings=_no_warnings(n_examinees),
  )


@dataclass(frozen=True, slots=True)
class NumberCorrectEstimates:
  """The EAP estimate of each number correct on a set of items, its standard error, and the number's probability.

  Entry ``k`` of each array is that of the number correct ``k``, from 0 to the number of items. Printed, it shows a
  table of each number correct's values.

  Parameters
  ----------
  theta : numpy.ndarray
      The mean of the ability's posterior given each number correct.
  standard_errors : numpy.ndarray
      The posterior standard deviations.
  probability : numpy.ndarray
      The probability of each number correct for an examinee whose ability is drawn from the prior, summing to 1.
  """

  theta: FloatArray
  standard_errors: FloatArray
  probability: FloatArray

  @override
  def __repr__(self) -> str:
    """Return the class and the number of items, on one line."""
    return f"NumberCorrectEstimates(n_items={self.theta.size - 1})"

  @override
  def __str__(self) -> str:
    """Return a table of each number correct's estimate, standard error and probability."""
    columns = [
      Column("theta", self.theta),
      Column("standard_errors", self.standard_errors),
      Column("probability", self.probability),
    ]
    n_scores = self.theta.size
    return summary(f"NumberCorrectEstimates of the numbers correct 0 to {n_scores - 1}", rows=table(columns, n_scores))


def number_correct_eap(
  items: FloatArray, *, grid: QuadratureGrid | None = None, log_prior: LogPrior | None = None
) -> NumberCorrectEstimates:
  """Return the EAP estimate of every number correct on the items, the mean of the posterior given the number alone.

  An examinee who answered every item, ``k`` of them correctly, has entry ``k``, whichever items those were. The
  probabilities of the numbers correct are the distribution of number correct the items and the prior predict.

  The :doc:`/methods/ability/number-correct-eap` page gives the method, its sources and the origin of each default.

  Parameters
  ----------
  items : numpy.ndarray
      The items ``[a, b, c, d]``, a matrix of shape ``(n, 4)``, with ``a > 0`` and ``0 <= c < d <= 1``.
  grid : QuadratureGrid or None, optional
      The nodes the posterior is computed on. Default is ``QuadratureGrid.uniform()``, 121 nodes on [-6, 6].
  log_prior : LogPrior or None, optional
      The prior's log-density. Default is ``normal_log_prior()``, the standard normal.

  Returns
  -------
  NumberCorrectEstimates
      The posterior mean and standard deviation, and the probability, of each number correct from 0 to ``n``.

  Raises
  ------
  ValueError
      If ``items`` is not an ``(n, 4)`` matrix of finite numbers, the log-prior is NaN or +inf at a node or has no
      mass on the grid, or a number correct has probability 0 on the grid, as on a long test under a prior far from its
      items.

  Examples
  --------
  >>> import numpy
  >>> items = numpy.array([[1.0, -1.0, 0.0, 1.0], [1.5, 0.0, 0.2, 1.0], [0.8, 1.0, 0.0, 0.95]])
  >>> estimates = number_correct_eap(items)
  >>> estimates.theta.round(4), estimates.standard_errors.round(4)
  (array([-0.9932, -0.4077,  0.2652,  0.8555]), array([0.7846, 0.7986, 0.8274, 0.828 ]))
  >>> round(float(estimates.probability.sum()), 12)
  1.0
  """
  grid = _default_grid() if grid is None else grid
  masses = prior_masses(grid, _default_prior() if log_prior is None else log_prior)
  joint = irt.number_correct_probabilities(grid.nodes, items).T * masses  # numbers correct x nodes
  probability = joint.sum(axis=1)
  if not numpy.all(probability > 0):
    empty = numpy.flatnonzero(~(probability > 0))
    msg = (
      f"{empty.size} numbers correct, from {empty[0]}, have probability 0 on the grid, so they have no posterior; "
      "use a grid and prior that reach the abilities where they occur"
    )
    raise ValueError(msg)
  post = joint / probability[:, numpy.newaxis]
  return NumberCorrectEstimates(
    theta=posterior_mean(post, grid.nodes),
    standard_errors=numpy.sqrt(posterior_variance(post, grid.nodes)),
    probability=probability,
  )


def sequential_bayes(
  responses: npt.ArrayLike,
  items: FloatArray,
  *,
  prior_mean: float = 0.0,
  prior_sd: float = 1.0,
  n_nodes: int = 21,
  half_width: float = 5.0,
) -> AbilityEstimates:
  """Return each examinee's estimate by Owen's sequential Bayesian procedure, the answered items taken in column order.

  A normal approximation of the posterior, at first the normal prior, is updated by each answered item in column
  order, so the order of the columns can change an estimate. The estimate is the last approximation's mean, which can
  lie beyond [-6, 6], and its standard error is that approximation's standard deviation, at least 1e-5. An examinee who
  answered no item gets the prior's mean and standard deviation. The evaluation count adds up the nodes of every grid
  of every update.

  The :doc:`/methods/ability/sequential-bayes` page gives the method, its sources and the origin of each default.

  Parameters
  ----------
  responses : array_like
      The response matrix, one row per examinee and one column per item, the columns in the order the items were
      given: 1 or True for a correct response, 0 or False for an incorrect one, and NaN for a missing one.
  items : numpy.ndarray
      The items ``[a, b, c, d]``, a matrix of shape ``(n, 4)``, one row per column of ``responses``, with ``a > 0``
      and ``0 <= c < d <= 1``.
  prior_mean : float, optional
      Mean of the normal prior, finite. Default is 0.
  prior_sd : float, optional
      Standard deviation of the normal prior, finite and at least 1e-5. Default is 1.
  n_nodes : int, optional
      Number of nodes of a grid over an update's mean plus or minus ``half_width`` of its standard deviations, both
      ends included, at least 5; a grid that reaches further for the update's tails has more. Default is 21.
  half_width : float, optional
      How many standard deviations a grid reaches at least either side of an update's mean, finite and at least 1.
      Default is 5.

  Returns
  -------
  AbilityEstimates
      The means of the last approximations, their standard deviations and the evaluation counts, one of each per
      examinee.

  Raises
  ------
  TypeError
      If the responses are neither Booleans, integers nor floats.
  ValueError
      If ``prior_mean`` is not finite, ``prior_sd`` is not finite and at least 1e-5, ``n_nodes`` is below 5,
      ``half_width`` is not finite and at least 1, ``items`` is not an ``(n, 4)`` matrix of finite numbers,
      ``responses`` is not a matrix with one column per item, or a response is not 0, 1 or NaN.

  Examples
  --------
  >>> import numpy
  >>> items = numpy.array([[1.0, -1.0, 0.0, 1.0], [1.5, 0.0, 0.2, 1.0], [0.8, 1.0, 0.0, 0.95]])
  >>> estimates = sequential_bayes(numpy.array([[1, 0, numpy.nan], [1, 1, 1]]), items)
  >>> estimates.theta.round(4), estimates.standard_errors.round(4)
  (array([-0.2835,  0.8533]), array([0.7932, 0.8212]))

  The first examinee's responses, the columns in the other order, give another estimate:

  >>> sequential_bayes(numpy.array([[0, 1]]), items[[1, 0]]).theta.round(4)
  array([-0.2808])
  """
  if not math.isfinite(prior_mean):
    msg = f"prior_mean must be finite, got {prior_mean}"
    raise ValueError(msg)
  if not (math.isfinite(prior_sd) and prior_sd >= _MIN_SD):
    msg = f"prior_sd must be finite and at least {_MIN_SD}, got {prior_sd}"
    raise ValueError(msg)
  if not n_nodes >= _MIN_UPDATE_NODES:
    msg = f"n_nodes must be at least {_MIN_UPDATE_NODES}, got {n_nodes}"
    raise ValueError(msg)
  if not (math.isfinite(half_width) and half_width >= 1):
    msg = f"half_width must be finite and at least 1, got {half_width}"
    raise ValueError(msg)
  matrix, items = responses_and_items(responses, items)
  estimate = _estimate_row if matrix.shape[0] == 1 else _estimate_rows
  mean, sd, evaluations = estimate(
    matrix, items, prior=(float(prior_mean), float(prior_sd)), n_nodes=n_nodes, half_width=float(half_width)
  )
  n_examinees = matrix.shape[0]
  return AbilityEstimates(mean, sd, evaluations, numpy.zeros(n_examinees, dtype=bool), _no_warnings(n_examinees))


def _estimate_rows(
  matrix: FloatArray, items: FloatArray, *, prior: tuple[float, float], n_nodes: int, half_width: float
) -> tuple[FloatArray, FloatArray, IntArray]:
  """Return each row's last mean and SD of sequential_bayes and its evaluations, the rows updated together."""
  n_examinees = matrix.shape[0]
  mean, sd = numpy.full(n_examinees, prior[0]), numpy.full(n_examinees, prior[1])
  evaluations = numpy.zeros(n_examinees, dtype=int)
  for column, item in zip(matrix.T, items, strict=True):
    rows = numpy.flatnonzero(~numpy.isnan(column))
    if rows.size:
      mean[rows], sd[rows], used = _sequential_updates(
        _Update(mean[rows], sd[rows], item, column[rows] == 1), n_nodes=n_nodes, half_width=half_width
      )
      evaluations[rows] += used
  return mean, sd, evaluations


def _estimate_row(
  matrix: FloatArray, items: FloatArray, *, prior: tuple[float, float], n_nodes: int, half_width: float
) -> tuple[FloatArray, FloatArray, IntArray]:
  """Return what _estimate_rows returns for a matrix of one row, updated in floats by :class:`_Row`, to the bit."""
  mean, sd = prior
  evaluations = 0
  for response, item in zip(matrix[0].tolist(), items, strict=True):
    if not math.isnan(response):
      mean, sd, used = _Row(mean, sd, item, correct=response == 1).update(n_nodes=n_nodes, half_width=half_width)
      evaluations += used
  return _one(mean), _one(sd), numpy.array([evaluations])


@dataclass(frozen=True, slots=True)
class _RowGrid:
  """One row's grid of an update of sequential_bayes, in floats: :class:`_Grids`'s arithmetic for a single row."""

  low: float
  high: float
  count: int

  def ends(self) -> tuple[float, float]:
    """Return :meth:`_Grids.ends` for this grid."""
    slack = (self.high - self.low) / (self.count - 1) / 2
    return self.low - slack, self.high + slack

  def cover(self, mean: float, spread: float, *, n_nodes: int) -> bool:
    """Return :meth:`_Grids.cover` for this grid."""
    low, high = self.ends()
    width = self.high - self.low
    return (
      low <= mean - spread
      and mean + spread <= high
      and width <= _MAX_WIDTH_RATIO * 2 * spread * ((self.count - 1) / (n_nodes - 1))
    )

  def around(self, mean: float, spread: float, below: float, above: float, *, n_nodes: int) -> Self:
    """Return :meth:`_Grids.around` for this grid."""
    width = self.high - self.low
    half = max(spread + (below + above) / 2, width / 4)
    centre = mean + (above - below) / 2
    spacing = max(2 * spread / (n_nodes - 1), width / (self.count - 1) / 2)
    return replace(self, low=centre - half, high=centre + half, count=n_nodes + math.ceil((below + above) / spacing))


@dataclass(frozen=True, slots=True)
class _Grids:
  """Each row's grid of an update of sequential_bayes: its ends and its number of equally spaced nodes."""

  low: FloatArray
  high: FloatArray
  counts: IntArray

  def of_rows(self, rows: IntArray) -> Self:
    """Return the grids of the given rows."""
    return replace(self, low=self.low[rows], high=self.high[rows], counts=self.counts[rows])

  def ends(self) -> tuple[FloatArray, FloatArray]:
    """Return each grid's ends moved out by half its node spacing, as far as its end nodes stand for the update."""
    slack = (self.high - self.low) / (self.counts - 1) / 2
    return self.low - slack, self.high + slack

  def cover(self, mean: FloatArray, spread: FloatArray, *, n_nodes: int) -> BoolArray:
    """Return whether each grid covers its update's ``mean`` +- ``spread`` with nodes close enough to follow it.

    A grid covers it when it reaches past ``mean`` +- ``spread`` to within half a node spacing, and its nodes are not
    so far apart that they miss the update's shape: at most _MAX_WIDTH_RATIO times the spacing of ``n_nodes`` over the
    mean +- spread.

    Returns
    -------
    numpy.ndarray
        Whether each grid covers its update.
    """
    low, high = self.ends()
    return (
      (low <= mean - spread)
      & (mean + spread <= high)
      & (self.high - self.low <= _MAX_WIDTH_RATIO * 2 * spread * ((self.counts - 1) / (n_nodes - 1)))
    )

  def around(self, mean: FloatArray, spread: FloatArray, below: FloatArray, above: FloatArray, *, n_nodes: int) -> Self:
    """Return grids that reach ``below`` and ``above`` past each ``mean`` +- ``spread``.

    Each is at least half as wide as this one, and has ``n_nodes`` nodes and as many more as cover ``below`` and
    ``above`` at the spacing of ``n_nodes`` over the mean +- spread, or at half this grid's spacing if that is wider:
    a grid too coarse for its update gives it an SD no finer than its spacing.

    Returns
    -------
    _Grids
        One grid per row.
    """
    width = self.high - self.low
    half = numpy.maximum(spread + (below + above) / 2, width / 4)
    centre = mean + (above - below) / 2
    spacing = numpy.maximum(2 * spread / (n_nodes - 1), width / (self.counts - 1) / 2)
    return replace(
      self, low=centre - half, high=centre + half, counts=n_nodes + numpy.ceil((below + above) / spacing).astype(int)
    )


@dataclass(frozen=True, slots=True)
class _Tails[Value: (float, FloatArray)]:
  """Bounds on the mass of each row's update of sequential_bayes past an ability: floats for one row, else arrays.

  Each row's update is N(mean, sd^2) times the likelihood of its response. A correct response's likelihood
  c + (d - c) / (1 + e^{-a (theta - b)}) rises from c to d, so below an ability it is at most its value there, and above
  it at most d; and it is at most c + (d - c) e^{a (theta - b)}, whose integral against the normal density is a closed
  form. Each bound is the smaller of the two, as a log. An incorrect response's likelihood is a correct one's mirrored
  about 0, with b, c and d taken to -b, 1 - d and 1 - c, so each row is bounded as a correct response, in coordinates
  multiplied by ``sign``; ``mean`` and ``b`` are in those coordinates.
  """

  sign: Value
  """1 where the response is correct, -1 where it is not."""
  mean: Value
  sd: Value
  a: float
  b: Value
  log_floor: Value
  """log c, or log(1 - d) where the response is incorrect; -inf where that is 0."""
  log_ceiling: Value
  """log d, or log(1 - c) where the response is incorrect."""
  log_rise: float
  """log(d - c)."""

  def of_rows(self: "_Tails[FloatArray]", rows: IntArray) -> "_Tails[FloatArray]":
    """Return the bounds of the given rows."""
    return replace(
      self,
      sign=self.sign[rows],
      mean=self.mean[rows],
      sd=self.sd[rows],
      b=self.b[rows],
      log_floor=self.log_floor[rows],
      log_ceiling=self.log_ceiling[rows],
    )

  def mirrored(self: "_Tails[FloatArray]", low: FloatArray, high: FloatArray) -> tuple[FloatArray, FloatArray]:
    """Return each row's ``low`` and ``high`` in its coordinates, the end below first: mirrored, they swap."""
    correct = self.sign > 0
    return numpy.where(correct, low, -high), numpy.where(correct, high, -low)

  def past_ends(self: "_Tails[FloatArray]", low: FloatArray, high: FloatArray) -> FloatArray:
    """Return the log of the larger of the bounds on each row's mass below its ``low`` and above its ``high``."""
    lower, upper = self.mirrored(low, high)
    return numpy.maximum(self.past(lower, -1.0), self.past(upper, 1.0))

  def past_row_ends(self: "_Tails[float]", low: float, high: float) -> float:
    """Return :meth:`past_ends` for one row, in floats."""
    lower, upper = (low, high) if self.sign > 0 else (-high, -low)
    return max(self.past(lower, -1.0), self.past(upper, 1.0))

  def reach(
    self: "_Tails[FloatArray]", low: FloatArray, high: FloatArray, target: FloatArray
  ) -> tuple[FloatArray, FloatArray]:
    """Return how far below ``low`` and above ``high`` each row's bound falls to its ``target``, as a log-mass.

    Returns
    -------
    tuple[numpy.ndarray, numpy.ndarray]
        Each row's distance below ``low`` and above ``high``, 0 where the bound past it is already at most ``target``.
    """
    lower, upper = self.mirrored(low, high)
    below, above = self.search(lower, -1.0, target), self.search(upper, 1.0, target)
    correct = self.sign > 0
    return numpy.where(correct, below, above), numpy.where(correct, above, below)

  def past(self, theta: Value, direction: float) -> Value:
    """Return the log of a bound on each row's mass below its ``theta`` for ``direction`` -1, above it for 1."""
    z = (theta - self.mean) / self.sd
    a_sd = self.a * self.sd
    # the log of the integral of the normal density times e^{a (theta - b)} over the whole line
    log_envelope = self.a * (self.mean - self.b) + 0.5 * a_sd * a_sd
    if direction < 0:
      at = numpy.logaddexp(self.log_floor, self.log_rise + log_expit(self.a * (theta - self.b)))
      envelope = numpy.logaddexp(self.log_floor + log_ndtr(z), self.log_rise + log_envelope + log_ndtr(z - a_sd))
      return numpy.minimum(at + log_ndtr(z), envelope)
    envelope = numpy.logaddexp(self.log_floor + log_ndtr(-z), self.log_rise + log_envelope + log_ndtr(a_sd - z))
    return numpy.minimum(self.log_ceiling + log_ndtr(-z), envelope)

  def search(self: "_Tails[FloatArray]", end: FloatArray, direction: float, target: FloatArray) -> FloatArray:
    """Return how far past each row's ``end``, in ``direction``, the bound past it falls to the row's ``target``.

    The search starts from a bracket between the end and a point far enough that the normal density alone leaves at
    most the target past it: ``z^2 / 2`` at least the target's magnitude, and ``|z|`` at least 1, where the normal tail
    is below ``e^{-z^2 / 2}``. Each round splits the bracket into _TAIL_CANDIDATES equal steps, all evaluated at once,
    and keeps the step where the bound first holds; the bound only falls with the distance.

    Returns
    -------
    numpy.ndarray
        Each row's distance past ``end`` to a point where the bound holds, within _TAIL_CANDIDATES^-_TAIL_ROUNDS of the
        first bracket of the nearest; 0 where it holds at the end.
    """
    short = numpy.flatnonzero(self.past(end, direction) > target)
    distance = numpy.zeros(end.size)
    if not short.size:
      return distance
    rows, target = self.of_rows(short), target[short]
    failed = end[short]
    held = rows.mean + direction * rows.sd * numpy.sqrt(numpy.maximum(-2.0 * target, 1.0))
    steps = numpy.arange(1, _TAIL_CANDIDATES + 1)[:, numpy.newaxis] / _TAIL_CANDIDATES
    columns = numpy.arange(short.size)
    for _ in range(_TAIL_ROUNDS):
      # one candidate per step and row, the last of them the point that holds
      candidates = failed + (held - failed) * steps
      candidates[-1] = held
      first = numpy.argmax(rows.past(candidates, direction) <= target, axis=0)
      held = candidates[first, columns]
      failed = numpy.where(first > 0, candidates[first - 1, columns], failed)
    distance[short] = numpy.abs(held - end[short])
    return distance


@dataclass(frozen=True, slots=True)
class _Update:
  """The updates of sequential_bayes by one item, one row per examinee who answered it.

  Each row carries the normal approximation N(mean, sd^2) and the response, correct or not, that updates it.
  """

  mean: FloatArray
  sd: FloatArray
  item: FloatArray
  correct: BoolArray

  def of_rows(self, rows: IntArray) -> Self:
    """Return the updates of the given rows."""
    return replace(self, mean=self.mean[rows], sd=self.sd[rows], correct=self.correct[rows])

  def first_grids(self, half_width: float, n_nodes: int) -> _Grids:
    """Return each row's first grid, of ``n_nodes`` nodes, which reaches as far as the response can move the mean."""
    a, b = float(self.item[0]), float(self.item[1])
    mean, sd, correct = self.mean, self.sd, self.correct
    # The log-likelihood's slope lies between 0 and the discrimination, so the response moves the posterior by at most
    # a * sd**2 its way; and the likelihood levels off past the difficulty, so the posterior's mode lies within about
    # one sd past it. The first grid reaches half_width standard deviations past the mean, and past the nearer of the
    # two on the response's side.
    reach = numpy.minimum(a * sd * sd, numpy.maximum(numpy.where(correct, b - mean, mean - b), 0.0) + sd)
    low = mean - half_width * sd - numpy.where(correct, 0.0, reach)
    high = mean + half_width * sd + numpy.where(correct, reach, 0.0)
    return _Grids(low, high, numpy.full(mean.size, n_nodes))

  def tails(self) -> _Tails[FloatArray]:
    """Return the bounds on each row's mass of N(mean, sd^2) times its likelihood past an ability."""
    a, b, c, d = (float(value) for value in self.item)
    correct = self.correct
    sign = numpy.where(correct, 1.0, -1.0)
    # a floor of 0 gives log(0) = -inf, which logaddexp handles exactly
    with numpy.errstate(divide="ignore"):
      log_floor = numpy.log(numpy.where(correct, c, 1.0 - d))
    return _Tails(
      sign=sign,
      mean=sign * self.mean,
      sd=self.sd,
      a=a,
      b=sign * b,
      log_floor=log_floor,
      log_ceiling=numpy.log(numpy.where(correct, d, 1.0 - c)),
      log_rise=math.log(d - c),
    )

  def moments(self, grids: _Grids) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Return each row's mean, SD and log-mass of N(mean, sd^2) times its likelihood, over the nodes of its grid.

    Returns
    -------
    tuple[numpy.ndarray, numpy.ndarray, numpy.ndarray]
        Each row's mean and SD over its grid, and the log of the grid's sum of the normal density times the
        likelihood, the integral it approximates.
    """
    counts = grids.counts
    if counts.min() == counts.max():
      return self.moments_on(grids.low, grids.high, int(counts[0]))
    found = numpy.empty((3, self.mean.size))
    # the rows whose grids have as many nodes are summed together, each with the arithmetic of a row alone
    for count in numpy.unique(counts).tolist():
      group = numpy.flatnonzero(counts == count)
      found[:, group] = self.of_rows(group).moments_on(grids.low[group], grids.high[group], count)
    return found[0], found[1], found[2]

  def moments_on(self, low: FloatArray, high: FloatArray, n_nodes: int) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Return what :meth:`moments` returns, every row's grid with ``n_nodes`` nodes."""
    spacing = (high - low) / (n_nodes - 1)
    # numpy.linspace's nodes, without its overhead; each row's are contiguous, so its sums add them as a row alone's
    nodes = numpy.arange(n_nodes) * spacing[:, numpy.newaxis] + low[:, numpy.newaxis]
    nodes[:, -1] = high
    correct = self.correct
    if correct.min() == correct.max():
      log_likelihood = _log_response_probability(nodes, self.item, correct=bool(correct[0]))
    else:
      log_p, log_q = irt.log_response_probabilities(nodes, self.item)
      log_likelihood = numpy.where(correct[:, numpy.newaxis], log_p, log_q)
    # the normal prior's log-density, up to its constant, which the normalization removes
    deviation = (nodes - self.mean[:, numpy.newaxis]) / self.sd[:, numpy.newaxis]
    post, log_sums = _normalized_and_log_sums(log_likelihood - 0.5 * deviation * deviation)
    return (
      posterior_mean(post, nodes),
      numpy.sqrt(posterior_variance(post, nodes)),
      log_sums + numpy.log(spacing / self.sd) - _LOG_ROOT_TWO_PI,
    )


def _sequential_updates(update: _Update, *, n_nodes: int, half_width: float) -> tuple[FloatArray, FloatArray, IntArray]:
  """Return the mean and SD of each row's N(mean, sd^2) times the likelihood of its response to one item.

  Each row's update is the EAP estimate of its one response on a grid: the first of ``n_nodes`` nodes, placed by where
  the response can move the mean, the next ones recentred on the update until one covers its mean, ``half_width`` of
  its SDs either side, and leaves at most _TAIL_MASS of its mass past either end, or until _MAX_GRIDS grids, the last
  of which gives the update. Every row is updated at once, with the arithmetic of a row alone.

  Returns
  -------
  tuple[numpy.ndarray, numpy.ndarray, numpy.ndarray]
      Each row's updated mean, its SD, at least 1e-5, and the nodes of every grid it took.
  """
  grids, tails = update.first_grids(half_width, n_nodes), update.tails()
  updated = numpy.empty((2, update.mean.size))
  evaluations = numpy.zeros(update.mean.size, dtype=int)
  rows = numpy.arange(update.mean.size)
  for _ in range(_MAX_GRIDS):
    mean, sd, log_mass = update.moments(grids)
    updated[:, rows] = mean, sd
    evaluations[rows] += grids.counts
    spread, target = half_width * sd, log_mass + _LOG_TAIL_MASS
    holds = grids.cover(mean, spread, n_nodes=n_nodes) & (tails.past_ends(*grids.ends()) <= target)
    if holds.all():
      break
    # the search for how far the tails reach runs only for the grids that do not hold, to place the next ones
    keep = numpy.flatnonzero(~holds)
    rows, update, tails = rows[keep], update.of_rows(keep), tails.of_rows(keep)
    mean, spread = mean[keep], spread[keep]
    below, above = tails.reach(mean - spread, mean + spread, target[keep])
    grids = grids.of_rows(keep).around(mean, spread, below, above, n_nodes=n_nodes)
  return updated[0], numpy.maximum(updated[1], _MIN_SD), evaluations


@dataclass(frozen=True, slots=True)
class _Row:
  """One row's update of sequential_bayes by one item, in floats: the arithmetic of :class:`_Update` for a single row.

  A matrix of one row is estimated this way, its grids placed and its tails checked in floats and its sums taken on
  arrays of one row, and gets the estimate a row gets in a matrix of many, to the bit.
  """

  mean: float
  sd: float
  item: FloatArray
  correct: bool

  def first_grid(self, half_width: float, n_nodes: int) -> _RowGrid:
    """Return :meth:`_Update.first_grids` for this row."""
    a, b = float(self.item[0]), float(self.item[1])
    mean, sd, correct = self.mean, self.sd, self.correct
    reach = min(a * sd * sd, max(b - mean if correct else mean - b, 0.0) + sd)
    low = mean - half_width * sd - (0.0 if correct else reach)
    high = mean + half_width * sd + (reach if correct else 0.0)
    return _RowGrid(low, high, n_nodes)

  def tails(self) -> _Tails[float]:
    """Return :meth:`_Update.tails` for this row."""
    a, b, c, d = (float(value) for value in self.item)
    sign = 1.0 if self.correct else -1.0
    # the logs of an array, as _Update.tails takes them, whose bits a scalar's log need not share
    with numpy.errstate(divide="ignore"):
      log_floor, log_ceiling = numpy.log(numpy.array([c, d] if self.correct else [1.0 - d, 1.0 - c])).tolist()
    return _Tails(
      sign=sign,
      mean=sign * self.mean,
      sd=self.sd,
      a=a,
      b=sign * b,
      log_floor=log_floor,
      log_ceiling=log_ceiling,
      log_rise=math.log(d - c),
    )

  def update(self, *, n_nodes: int, half_width: float) -> tuple[float, float, int]:
    """Return what :func:`_sequential_updates` returns for this row, in floats.

    The grids are placed and tested by :class:`_RowGrid`, and the sums over each grid are :meth:`_Update.moments_on`'s
    on arrays of one row.

    Returns
    -------
    tuple[float, float, int]
        The updated mean, its SD, at least 1e-5, and the nodes of every grid the update took.
    """
    rows = _Update(_one(self.mean), _one(self.sd), self.item, numpy.array([self.correct]))
    grid, tails = self.first_grid(half_width, n_nodes), self.tails()
    evaluations = 0
    for _ in range(_MAX_GRIDS):
      mean, sd, log_mass = (float(value[0]) for value in rows.moments_on(_one(grid.low), _one(grid.high), grid.count))
      evaluations += grid.count
      spread, target = half_width * sd, log_mass + _LOG_TAIL_MASS
      if grid.cover(mean, spread, n_nodes=n_nodes) and tails.past_row_ends(*grid.ends()) <= target:
        break
      below, above = rows.tails().reach(_one(mean - spread), _one(mean + spread), _one(target))
      grid = grid.around(mean, spread, float(below[0]), float(above[0]), n_nodes=n_nodes)
    return mean, max(sd, _MIN_SD), evaluations


def _one(value: float) -> FloatArray:
  """Return an array of the one value."""
  return numpy.array([value])


class Information(StrEnum):
  """The information at an estimate that its standard error comes from.

  :py:func:`maximum_likelihood` takes its inverse square root, and :py:func:`maximum_a_posteriori` first subtracts the
  second derivative of the prior's log-density from it. ``"observed"`` is the negative second derivative of the
  examinee's log-likelihood at the estimate, which depends on the responses; ``"fisher"`` is the test information there,
  :py:func:`irtlib.irt.total_information`, which does not. The two are equal when every item answered has ``c = 0`` and
  ``d = 1``. The :doc:`/methods/ability/ml` and :doc:`/methods/ability/map` pages give the formulas and their sources. A
  member equals its value, so either can be passed where an information is expected.

  Examples
  --------
  >>> Information("observed") is Information.OBSERVED
  True
  """

  FISHER = "fisher"
  OBSERVED = "observed"


def maximum_a_posteriori(
  responses: npt.ArrayLike,
  items: FloatArray,
  *,
  log_prior: LogPrior | None = None,
  bounds: tuple[float, float] = (THETA_MIN_EXTENDED, THETA_MAX_EXTENDED),
  tol: float = 1e-6,
  se: Information | str = Information.FISHER,
) -> AbilityEstimates:
  """Return each examinee's MAP estimate, the mode of its posterior within the bounds, with its standard error.

  The estimate is the highest mode the search finds, inside the prior's support, and finite whatever the responses; an
  examinee who answered no item gets the prior's mode. The evaluation count is the number of evaluations of the
  posterior or of its derivatives.

  The :doc:`/methods/ability/map` page gives the method, its sources and the origin of each default.

  Parameters
  ----------
  responses : array_like
      The response matrix, one row per examinee and one column per item: 1 or True for a correct response, 0 or
      False for an incorrect one, and NaN for a missing one.
  items : numpy.ndarray
      The items ``[a, b, c, d]``, a matrix of shape ``(n, 4)``, one row per column of ``responses``, with ``a > 0``
      and ``0 <= c < d <= 1``.
  log_prior : LogPrior or None, optional
      The prior's log-density. Default is ``normal_log_prior()``, the standard normal.
  bounds : tuple[float, float], optional
      The range the mode is searched in. Default is ``(THETA_MIN_EXTENDED, THETA_MAX_EXTENDED)``, [-6, 6].
  tol : float, optional
      The absolute tolerance of the refinement, in the ability scale. Default is 1e-6.
  se : Information or str, optional
      The information from which the standard error subtracts the second derivative of the prior's log-density, an
      :py:class:`Information`. Default is ``"fisher"``.

  Returns
  -------
  AbilityEstimates
      The modes, their standard errors, ``inf`` where the information and the prior's curvature give none, and the
      evaluation counts.

  Raises
  ------
  TypeError
      If the responses are neither Booleans, integers nor floats.
  ValueError
      If ``tol`` is not positive, ``bounds`` is not a finite interval, ``se`` is not an :py:class:`Information`,
      ``items`` is not an ``(n, 4)`` matrix of finite numbers, ``responses`` is not a matrix with one column per item,
      a response is not 0, 1 or NaN, or the log-posterior is not finite at any search point.

  Examples
  --------
  >>> import numpy
  >>> items = numpy.array([[1.0, -1.0, 0.0, 1.0], [1.5, 0.0, 0.2, 1.0], [0.8, 1.0, 0.0, 0.95]])
  >>> estimates = maximum_a_posteriori(numpy.array([[1, 0, numpy.nan], [1, 1, 1]]), items)
  >>> estimates.theta.round(4), estimates.standard_errors.round(4)
  (array([-0.2728,  0.823 ]), array([0.8029, 0.8002]))
  """
  log_prior = _default_prior() if log_prior is None else log_prior
  bounds = _check_bounds(bounds)
  tol = _check_tol(tol)
  se = Information(se)
  matrix, items = responses_and_items(responses, items)
  prior = _normal_prior_terms(log_prior)
  # one examinee keeps the search of one row, which a step of an adaptive test calls and which has less to set up
  if prior is not None and matrix.shape[0] > 1:
    return _posterior_modes(matrix, items, prior, bounds, tol, se=se)
  return _estimates(
    (*_posterior_mode(row_responses, row_items, log_prior, bounds, tol, prior=prior, se=se), ())
    for row_responses, row_items in _answered(matrix, items)
  )


def _posterior_mode(  # noqa: PLR0913 - the row and its items, the prior and its terms, the search's bounds and tolerance, the information
  responses: FloatArray,
  items: FloatArray,
  log_prior: LogPrior,
  bounds: _Bounds,
  tol: float,
  *,
  prior: _PriorTerms | None,
  se: Information,
) -> tuple[float, float, int]:
  """Return one examinee's posterior mode, its standard error and the posterior evaluations it took.

  Returns
  -------
  tuple[float, float, int]
      The mode, its standard error and the number of evaluations of the posterior or of its derivatives.

  Raises
  ------
  ValueError
      If the log-posterior is not finite at any search point.
  """
  examinee = _Examinee.of(responses, items)
  derivatives = _posterior_derivatives(examinee, prior)
  theta, _, evaluations = _maximum(
    lambda theta: examinee.log_likelihood(theta) + log_prior(theta),
    bounds,
    tol,
    derivatives,
    concave=derivatives is not None and examinee.concave,
    n_points=_SEARCH_POINTS if derivatives is None else examinee.search_points,
  )
  h = _CURVATURE_STEP
  below, at, above = log_prior(numpy.array([theta - h, theta, theta + h]))
  curvature = float((above - 2.0 * at + below) / h**2)
  precision = _information(examinee, theta, se) - (curvature if math.isfinite(curvature) else 0.0)
  standard_error = 1.0 / math.sqrt(precision) if precision > 0.0 and math.isfinite(precision) else math.inf
  return theta, standard_error, evaluations


def _posterior_modes(
  matrix: FloatArray, items: FloatArray, prior: _PriorTerms, bounds: _Bounds, tol: float, *, se: Information
) -> AbilityEstimates:
  """Return what :py:func:`_posterior_mode` returns for each row, every row searched at once."""
  batch = _Rows.of(matrix, items)
  rows = numpy.arange(matrix.shape[0])
  theta, _, evaluations = _maxima(_BatchObjective(batch, prior), rows, bounds, tol)
  h = _CURVATURE_STEP
  below, at, above = prior.log_density(theta - h), prior.log_density(theta), prior.log_density(theta + h)
  curvature = (above - 2.0 * at + below) / h**2
  precision = _rows_information(batch, theta, rows, se) - numpy.where(numpy.isfinite(curvature), curvature, 0.0)
  standard_errors = numpy.full(rows.size, math.inf)
  positive = (precision > 0.0) & numpy.isfinite(precision)
  standard_errors[positive] = 1.0 / numpy.sqrt(precision[positive])
  return AbilityEstimates(
    theta, standard_errors, evaluations, numpy.zeros(rows.size, dtype=bool), _no_warnings(rows.size)
  )


def _normal_prior_terms(log_prior: LogPrior) -> _PriorTerms | None:
  """Return a normal prior's terms for the searches' derivatives; None for any other prior.

  Returns
  -------
  _PriorTerms or None
      The prior's log-density, mean and precision, or None.
  """
  if not isinstance(log_prior, _NormalLogPrior):
    return None
  inverse = 1.0 / log_prior.sd
  return _PriorTerms(log_prior, log_prior.mean, inverse * inverse)


def _posterior_derivatives(examinee: _Examinee, prior: _PriorTerms | None) -> _Derivatives | None:
  """Return the log-posterior's first and second derivatives at one ability, under a normal prior's terms, or None.

  Returns
  -------
  Callable or None
      The derivatives as a function of one ability, or None without a normal prior.
  """
  if prior is None:
    return None

  def derivatives(theta: float) -> tuple[float, float]:
    slope, curvature = examinee.derivatives(theta)
    return slope - prior.precision * (theta - prior.mean), curvature - prior.precision

  return derivatives


def maximum_likelihood(
  responses: npt.ArrayLike,
  items: FloatArray,
  *,
  bounds: tuple[float, float] | None = None,
  fallback: Callable[[FloatArray, FloatArray], AbilityEstimates] | None = None,
  tol: float = 1e-6,
  se: Information | str = Information.OBSERVED,
) -> AbilityEstimates:
  """Return each examinee's maximum likelihood estimate, with its standard error.

  Without ``bounds`` the estimate maximizes the likelihood over the whole ability scale, infinities included: it is
  ``inf`` or ``-inf`` where the likelihood comes closest to its supremum only in that limit, as it does for responses
  all correct or all incorrect, and its standard error is then ``inf``. With ``bounds`` it maximizes the likelihood
  within them, and is finite. An examinee who answered no item has no estimate, NaN, and standard error ``inf``. A
  ``fallback`` replaces every estimate that is not finite, infinite or NaN. A search that cannot settle whether a larger
  likelihood lies beyond its range warns with :py:class:`RuntimeWarning`, and the estimate is the best ability found.

  The :doc:`/methods/ability/ml` page gives the method, its sources and the origin of each default.

  Parameters
  ----------
  responses : array_like
      The response matrix, one row per examinee and one column per item: 1 or True for a correct response, 0 or
      False for an incorrect one, and NaN for a missing one.
  items : numpy.ndarray
      The items ``[a, b, c, d]``, a matrix of shape ``(n, 4)``, one row per column of ``responses``, with ``a > 0``
      and ``0 <= c < d <= 1``.
  bounds : tuple[float, float] or None, optional
      The range the estimate is searched in; responses all correct or all incorrect give the bound they point to.
      Default is None, the whole ability scale.
  fallback : Callable or None, optional
      An estimator called as ``fallback(responses, items)``, once, on the rows whose estimate is not finite, such as
      ``functools.partial(expected_a_posteriori, log_prior=normal_log_prior(0.0, 1.0))``; its estimates, standard
      errors, evaluation counts and warnings replace theirs, and ``from_fallback`` marks them. The warnings of its
      estimates are issued with the rows of ``responses``, and those of irtlib's estimators it calls only through them:
      a warning it issues itself passes through unchanged, and an estimator it runs in another thread issues its own.
      Default is None, which keeps them.
  tol : float, optional
      The absolute tolerance of the search, in the ability scale. Default is 1e-6.
  se : Information or str, optional
      The information whose inverse square root is the standard error, an :py:class:`Information`; the standard error
      is ``inf`` where it is not positive. Default is ``"observed"``.

  Returns
  -------
  AbilityEstimates
      The estimates, their standard errors, the number of evaluations of each examinee's likelihood or of its
      derivatives, each examinee's warnings, and which rows the fallback gave.

  Raises
  ------
  TypeError
      If the responses are neither Booleans, integers nor floats.
  ValueError
      If both ``bounds`` and ``fallback`` are given, ``bounds`` is not a finite interval, ``tol`` is not positive,
      ``se`` is not an :py:class:`Information`, ``items`` is not an ``(n, 4)`` matrix of finite numbers,
      ``responses`` is not a matrix with one column per item, a response is not 0, 1 or NaN, or the fallback does not
      return one estimate and one entry of ``warnings`` per row it is given.

  Examples
  --------
  >>> import numpy
  >>> items = numpy.array([[1.0, -1.0, 0.0, 1.0], [1.5, 0.0, 0.2, 1.0], [0.8, 1.0, 0.0, 0.95]])
  >>> responses = numpy.array([[1, 0, numpy.nan], [1, 1, 1]])
  >>> estimates = maximum_likelihood(responses, items)
  >>> estimates.theta.round(4), estimates.standard_errors.round(4)
  (array([-0.6463,     inf]), array([1.2031,    inf]))
  >>> maximum_likelihood(responses, items, se="fisher").standard_errors.round(4)
  array([1.4474,    inf])
  >>> maximum_likelihood(responses, items, bounds=(-4.0, 4.0)).theta.round(4)
  array([-0.6463,  4.    ])
  >>> estimates = maximum_likelihood(responses, items, fallback=expected_a_posteriori)
  >>> estimates.theta.round(4), estimates.from_fallback
  (array([-0.6463,  0.8555]), array([False,  True]))
  """
  if bounds is not None and fallback is not None:
    msg = "bounds and fallback cannot be given together: with bounds every estimate is finite"
    raise ValueError(msg)
  bounds = None if bounds is None else _check_bounds(bounds)
  tol = _check_tol(tol)
  se = Information(se)
  matrix, items = responses_and_items(responses, items)
  # one examinee keeps the search of one row, which a step of an adaptive test calls and which has less to set up
  estimates = (
    _likelihood_maxima(matrix, items, bounds, tol, se)
    if matrix.shape[0] > 1
    else _estimates(
      _likelihood_maximum(row_responses, row_items, bounds, tol, se)
      for row_responses, row_items in _answered(matrix, items)
    )
  )
  replaced = ~numpy.isfinite(estimates.theta)
  if fallback is not None and replaced.any():
    # the fallback's warnings are issued below with the rows of the whole matrix, from its estimates' warnings, so the
    # estimators it calls keep them without issuing them with the rows of the matrix it is given
    with _quiet():
      substitute = fallback(matrix[replaced], items)
    estimates = _with_fallback(estimates, substitute, replaced)
  _warn(estimates.warnings)
  return estimates


def _with_fallback(estimates: AbilityEstimates, substitute: AbilityEstimates, replaced: BoolArray) -> AbilityEstimates:
  """Return the estimates with the fallback's estimates, standard errors, evaluations and warnings in its rows.

  Returns
  -------
  AbilityEstimates
      The merged estimates, ``from_fallback`` marking the rows replaced.

  Raises
  ------
  ValueError
      If the fallback does not return one estimate and one entry of warnings per row it was given.
  """
  n_replaced = int(replaced.sum())
  if substitute.theta.shape != (n_replaced,):
    msg = f"the fallback returned {substitute.theta.shape} estimates for {n_replaced} rows"
    raise ValueError(msg)
  if len(substitute.warnings) != n_replaced:
    msg = f"the fallback returned {len(substitute.warnings)} entries of warnings for {n_replaced} rows"
    raise ValueError(msg)
  theta, standard_errors = estimates.theta.copy(), estimates.standard_errors.copy()
  evaluations, found = estimates.evaluations.copy(), list(estimates.warnings)
  theta[replaced], standard_errors[replaced] = substitute.theta, substitute.standard_errors
  evaluations[replaced] = substitute.evaluations
  for row, row_warnings in zip(numpy.flatnonzero(replaced).tolist(), substitute.warnings, strict=True):
    found[row] = row_warnings
  return AbilityEstimates(theta, standard_errors, evaluations, replaced, tuple(found))


def _likelihood_maximum(
  responses: FloatArray, items: FloatArray, bounds: _Bounds | None, tol: float, se: Information
) -> tuple[float, float, int, tuple[Warning, ...]]:
  """Return one examinee's maximum likelihood estimate, its standard error, evaluations and the search's warnings."""
  if not responses.size:
    # every ability maximizes the likelihood of no response, which gives no information
    return math.nan, math.inf, 0, ()
  n_correct = int(numpy.count_nonzero(responses))
  if n_correct in {0, responses.size}:
    # the likelihood of responses all correct rises with the ability, and that of responses all incorrect falls
    all_correct = n_correct == responses.size
    if bounds is None:
      return (math.inf if all_correct else -math.inf), math.inf, 0, ()
    theta = bounds[1] if all_correct else bounds[0]
    return theta, _inverse_root(_information(_Examinee.of(responses, items), theta, se)), 0, ()
  examinee = _Examinee.of(responses, items)
  unsettled: tuple[Warning, ...] = ()
  if bounds is None:
    theta, evaluations, unsettled = _supremum(examinee, tol)
  else:
    theta, _, evaluations = _maximum(
      examinee.log_likelihood,
      bounds,
      tol,
      examinee.derivatives,
      concave=examinee.concave,
      n_points=examinee.search_points,
    )
  standard_error = _inverse_root(_information(examinee, theta, se)) if math.isfinite(theta) else math.inf
  return theta, standard_error, evaluations, unsettled


def _likelihood_maxima(
  matrix: FloatArray, items: FloatArray, bounds: _Bounds | None, tol: float, se: Information
) -> AbilityEstimates:
  """Return what :py:func:`_likelihood_maximum` returns for each row, every row searched at once."""
  batch = _Rows.of(matrix, items)
  n_answered, n_correct = batch.answered.sum(axis=1), batch.correct.sum(axis=1)
  theta = numpy.full(matrix.shape[0], math.nan)
  evaluations = numpy.zeros(matrix.shape[0], dtype=int)
  unsettled = list(_no_warnings(matrix.shape[0]))
  all_correct = (n_answered > 0) & (n_correct == n_answered)
  all_incorrect = (n_answered > 0) & (n_correct == 0)
  # the likelihood of responses all correct rises with the ability, and that of responses all incorrect falls
  low, high = (-math.inf, math.inf) if bounds is None else bounds
  theta[all_correct], theta[all_incorrect] = high, low
  mixed = numpy.flatnonzero((n_correct > 0) & (n_correct < n_answered))
  if mixed.size:
    search = (THETA_MIN_EXTENDED, THETA_MAX_EXTENDED) if bounds is None else bounds
    found, value, used = _maxima(_BatchObjective(batch), mixed, search, tol)
    theta[mixed], evaluations[mixed] = found, used
    if bounds is None:
      for row, row_warnings in _settle_ends(batch, mixed, value, theta, evaluations, tol=tol).items():
        unsettled[row] = row_warnings
  return AbilityEstimates(
    theta,
    _inverse_root_information(batch, theta, se),
    evaluations,
    numpy.zeros(theta.size, dtype=bool),
    tuple(unsettled),
  )


def _information(examinee: _Examinee, theta: float, se: Information) -> float:
  """Return one examinee's information of the kind ``se`` at a finite ability, over the items it answered."""
  match se:
    case Information.FISHER:
      return irt.total_information(theta, examinee.items)
    case Information.OBSERVED:
      return -examinee.derivatives(theta)[1]
    case _:
      assert_never(se)


def _rows_information(batch: _Rows, theta: FloatArray, rows: IntArray, se: Information) -> FloatArray:
  """Return what :py:func:`_information` returns for each of the rows at its own ability."""
  match se:
    case Information.FISHER:
      return batch.total_information(theta, rows)
    case Information.OBSERVED:
      return -batch.derivatives(theta, rows)[1]
    case _:
      assert_never(se)


def _inverse_root(information: float) -> float:
  """Return the standard error from an information: its inverse square root, or ``inf`` where it is not positive."""
  return math.sqrt(1.0 / information) if information > 0.0 else math.inf


def _inverse_root_information(batch: _Rows, theta: FloatArray, se: Information) -> FloatArray:
  """Return each row's :py:func:`_inverse_root` of its information at its estimate, ``inf`` where that is infinite."""
  standard_errors = numpy.full(theta.size, math.inf)
  finite = numpy.flatnonzero(numpy.isfinite(theta))
  information = _rows_information(batch, theta[finite], finite, se)
  # a subnormal information's reciprocal overflows to inf, the standard error a row alone gets with no warning
  with numpy.errstate(over="ignore"):
    variance = numpy.divide(1.0, information, out=numpy.full(finite.size, math.inf), where=information > 0.0)
  standard_errors[finite] = numpy.sqrt(variance)
  return standard_errors


def _settle_ends(
  batch: _Rows, rows: IntArray, value: FloatArray, theta: FloatArray, evaluations: IntArray, *, tol: float
) -> dict[int, tuple[Warning, ...]]:
  """Settle each row's maximum over the extended real line, as :py:func:`_supremum` does, in ``theta``.

  ``value`` is each row's log-likelihood at its maximum on [-6, 6]. A row whose range ends leave no room for a larger
  log-likelihood beyond them is settled at once, at an infinity or at that maximum; the others search on as
  :py:func:`_supremum` does, one row at a time, which also sets their ``evaluations``.

  Returns
  -------
  dict[int, tuple[Warning, ...]]
      The warnings of each row whose search warned, by row.
  """
  lower_ceiling, lower_limit, upper_ceiling, upper_limit = _end_sums(batch, rows)
  # max takes the lower of two equal limits, as _supremum's does
  upper = upper_limit > lower_limit
  largest = numpy.where(upper, upper_limit, lower_limit)
  target = numpy.maximum(value, largest)
  slack = _RELATIVE_SLACK * numpy.maximum(1.0, numpy.abs(target))
  unresolved = (lower_ceiling > target + slack) | (upper_ceiling > target + slack)
  infinite = ~unresolved & (largest >= value - slack)
  theta[rows[infinite]] = numpy.where(upper[infinite], math.inf, -math.inf)
  # few rows need a wider range, mostly those of a near-flat likelihood, so they are searched on one at a time
  unsettled = {}
  for row in rows[unresolved].tolist():
    kept = batch.answered[row]
    responses = numpy.where(batch.correct[row, kept], 1.0, 0.0)
    theta[row], evaluations[row], found = _supremum(_Examinee.of(responses, batch.items[kept]), tol)
    if found:
      unsettled[row] = found
  return unsettled


def _end_sums(batch: _Rows, rows: IntArray) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
  """Return what :py:func:`_end` sums for each row at -6 and at 6: the ceilings and the limits there."""
  _, _, c, d = batch.items.T
  log_p, _ = irt.log_response_probabilities(THETA_MIN_EXTENDED, batch.items)
  _, log_q = irt.log_response_probabilities(THETA_MAX_EXTENDED, batch.items)
  correct = batch.correct[rows]
  # c = 0 and d = 1 give log(0) = -inf, a limit of 0
  with numpy.errstate(divide="ignore"):
    terms = (
      numpy.where(correct, log_p, numpy.log1p(-c)),
      numpy.where(correct, numpy.log(c), numpy.log1p(-c)),
      numpy.where(correct, numpy.log(d), log_q),
      numpy.where(correct, numpy.log(d), numpy.log1p(-d)),
    )
  lower_ceiling, lower_limit, upper_ceiling, upper_limit = (
    numpy.where(batch.answered[rows], term, 0.0).sum(axis=-1) for term in terms
  )
  return lower_ceiling, lower_limit, upper_ceiling, upper_limit


@dataclass(frozen=True, slots=True)
class _End:
  """One end of the search range, with the largest log-likelihood beyond it and the log-likelihood's limit there."""

  direction: float
  """-1 for the lower end, 1 for the upper one."""
  theta: float
  """The ability at the end."""
  ceiling: float
  """The largest log-likelihood any ability beyond the end can have."""
  limit: float
  """The log-likelihood's limit as the ability goes to infinity in the end's direction."""


def _end(theta: float, direction: float, responses: FloatArray, items: FloatArray) -> _End:
  """Return an end of the search range: the largest log-likelihood any ability beyond it can have, and the limit."""
  log_p, log_q = irt.log_response_probabilities(theta, items)
  _, _, c, d = items.T
  correct = responses == 1
  # c = 0 and d = 1 give log(0) = -inf, a limit of 0
  with numpy.errstate(divide="ignore"):
    if direction < 0:
      ceiling = numpy.where(correct, log_p, numpy.log1p(-c))
      limit = numpy.where(correct, numpy.log(c), numpy.log1p(-c))
    else:
      ceiling = numpy.where(correct, numpy.log(d), log_q)
      limit = numpy.where(correct, numpy.log(d), numpy.log1p(-d))
  return _End(direction, theta, float(ceiling.sum()), float(limit.sum()))


def _supremum(examinee: _Examinee, tol: float) -> tuple[float, int, tuple[Warning, ...]]:
  """Return the maximizer of one examinee's likelihood over the extended real line, the evaluations and any warning."""

  def search(bounds: _Bounds) -> tuple[float, float, int]:
    return _maximum(
      examinee.log_likelihood,
      bounds,
      tol,
      examinee.derivatives,
      concave=examinee.concave,
      n_points=examinee.search_points,
    )

  low, high = THETA_MIN_EXTENDED, THETA_MAX_EXTENDED
  theta, value, evaluations = search((low, high))
  step = high - low
  for _ in range(_MAX_EXTENSIONS):
    ends = [_end(low, -1.0, examinee.responses, examinee.items), _end(high, 1.0, examinee.responses, examinee.items)]
    largest = max(ends, key=operator.attrgetter("limit"))
    target = max(value, largest.limit)
    slack = _RELATIVE_SLACK * max(1.0, abs(target))
    unresolved = [end for end in ends if end.ceiling > target + slack]
    if not unresolved:
      if largest.limit >= value - slack:
        return math.copysign(math.inf, largest.direction), evaluations, ()
      return theta, evaluations, ()
    for end in unresolved:
      stretch = (end.theta - step, end.theta) if end.direction < 0 else (end.theta, end.theta + step)
      low, high = min(low, stretch[0]), max(high, stretch[1])
      found, found_value, used = search(stretch)
      evaluations += used
      if found_value > value:
        theta, value = found, found_value
    step *= 2
  return (
    theta,
    evaluations,
    (
      RuntimeWarning(
        f"the maximum likelihood search reached [{low:.3g}, {high:.3g}] without settling whether a larger likelihood "
        "lies beyond; the estimate is the best ability found"
      ),
    ),
  )


class WleStandardError(StrEnum):
  """The formula of the standard error of a weighted likelihood estimate, for :py:func:`weighted_likelihood`.

  ``"fisher"`` is the inverse square root of the test information at the estimate. ``"corrected"`` and ``"sandwich"``
  also take the derivative of Warm's term of the modified score there; ``"corrected"`` gives NaN where the corrected
  information is negative. Each is ``inf`` where the information is 0. The :doc:`/methods/ability/wle` page gives the
  formulas and their sources. A member equals its value, so either can be passed where a formula is expected.

  Examples
  --------
  >>> WleStandardError("sandwich") is WleStandardError.SANDWICH
  True
  """

  FISHER = "fisher"
  CORRECTED = "corrected"
  SANDWICH = "sandwich"


def weighted_likelihood(
  responses: npt.ArrayLike,
  items: FloatArray,
  *,
  bounds: tuple[float, float] = (THETA_MIN_EXTENDED, THETA_MAX_EXTENDED),
  tol: float = 1e-6,
  se: WleStandardError | str = WleStandardError.FISHER,
) -> AbilityEstimates:
  """Return each examinee's weighted likelihood estimate, Warm's, with its standard error.

  The estimate is the root of Warm's modified score within the bounds; of several, the one of largest weighted
  likelihood, and of none, the bound the score points to. An examinee who answered no item has no estimate, NaN, and
  standard error ``inf``. The evaluation count is the number of modified-score evaluations. A ranking integral that does
  not converge warns with :py:class:`scipy.integrate.IntegrationWarning`.

  The :doc:`/methods/ability/wle` page gives the method, its sources and the origin of each default.

  Parameters
  ----------
  responses : array_like
      The response matrix, one row per examinee and one column per item: 1 or True for a correct response, 0 or
      False for an incorrect one, and NaN for a missing one.
  items : numpy.ndarray
      The items ``[a, b, c, d]``, a matrix of shape ``(n, 4)``, one row per column of ``responses``, with ``a > 0``
      and ``0 <= c < d <= 1``.
  bounds : tuple[float, float], optional
      The range the estimate is searched in. Default is ``(THETA_MIN_EXTENDED, THETA_MAX_EXTENDED)``, [-6, 6].
  tol : float, optional
      The absolute tolerance of the root search, in the ability scale. Default is 1e-6.
  se : WleStandardError or str, optional
      The formula of the standard error, a :py:class:`WleStandardError`. Default is ``"fisher"``.

  Returns
  -------
  AbilityEstimates
      The estimates, their standard errors by the formula ``se``, and the evaluation counts.

  Raises
  ------
  TypeError
      If the responses are neither Booleans, integers nor floats.
  ValueError
      If ``bounds`` is not a finite interval, ``tol`` is not positive, ``se`` is not a :py:class:`WleStandardError`,
      ``items`` is not an ``(n, 4)`` matrix of finite numbers, ``responses`` is not a matrix with one column per item,
      or a response is not 0, 1 or NaN.

  Examples
  --------
  >>> import numpy
  >>> items = numpy.array([[1.0, -1.0, 0.0, 1.0], [1.5, 0.0, 0.2, 1.0], [0.8, 1.0, 0.0, 0.95]])
  >>> estimates = weighted_likelihood(numpy.array([[1, 0, numpy.nan], [1, 1, 1]]), items)
  >>> estimates.theta.round(4), estimates.standard_errors.round(4)
  (array([-0.5154,  1.8903]), array([1.4041, 1.9431]))
  >>> weighted_likelihood(numpy.array([[1, 0, numpy.nan], [1, 1, 1]]), items, se="sandwich").standard_errors.round(4)
  array([0.9436, 1.8597])
  """
  bounds = _check_bounds(bounds)
  tol = _check_tol(tol)
  se = WleStandardError(se)
  matrix, items = responses_and_items(responses, items)
  search = _weighted_likelihood_roots if matrix.shape[0] > 1 else _weighted_likelihood_row
  estimates = search(matrix, items, bounds, tol)
  _warn(estimates.warnings)
  if se is WleStandardError.FISHER:
    return estimates
  information, modified = _modified_information(matrix, items, estimates.theta)
  # a modified information of 0 leaves an infinite standard error, and a negative one leaves "corrected" none, NaN
  with numpy.errstate(divide="ignore", invalid="ignore"):
    match se:
      case WleStandardError.CORRECTED:
        formula = 1.0 / numpy.sqrt(modified)
      case WleStandardError.SANDWICH:
        formula = numpy.sqrt(information) / numpy.abs(modified)
      case _:
        assert_never(se)
  return replace(estimates, standard_errors=numpy.where(information > 0.0, formula, math.inf))


def _weighted_likelihood_row(matrix: FloatArray, items: FloatArray, bounds: _Bounds, tol: float) -> AbilityEstimates:
  """Return the estimate, standard error, evaluations and ranking's warnings of a matrix of one row.

  Returns
  -------
  AbilityEstimates
      The row's estimate, standard error, evaluations of the modified score and warnings.
  """
  return _estimates(
    _weighted_likelihood_root(row_responses, row_items, bounds, tol)
    for row_responses, row_items in _answered(matrix, items)
  )


def _modified_information(matrix: FloatArray, items: FloatArray, theta: FloatArray) -> tuple[FloatArray, FloatArray]:
  """Return each row's test information I at its estimate, and I - F, with F the derivative of Warm's J / (2 I).

  Both sum over the items the row answered; a row without a finite estimate, or whose information is 0, gets 0 for
  both. J / (2 I) is half the mean of each item's P'' / P' weighted by its information, so F is half the weighted mean
  of their derivatives plus the weighted covariance of each item's P'' / P' with its log-information's derivative: no
  term grows with 1 / I, which keeps F accurate where I is close to 0.

  Returns
  -------
  tuple[numpy.ndarray, numpy.ndarray]
      Each row's I and I - F.
  """
  rows = numpy.flatnonzero(numpy.isfinite(theta))
  item_information, log_slope, shape, shape_slope = _warm_item_terms(theta[rows], items)
  item_information = numpy.where(~numpy.isnan(matrix[rows]), item_information, 0.0)
  total = item_information.sum(axis=-1)
  with numpy.errstate(divide="ignore", invalid="ignore"):
    weights = item_information / total[:, numpy.newaxis]
  log_slope -= (weights * log_slope).sum(axis=-1, keepdims=True)
  shape -= (weights * shape).sum(axis=-1, keepdims=True)
  slope = 0.5 * (weights * (shape_slope + log_slope * shape)).sum(axis=-1)
  information, modified = numpy.zeros(theta.size), numpy.zeros(theta.size)
  information[rows] = total
  modified[rows] = numpy.where(total > 0.0, total - slope, 0.0)
  return information, modified


def _warm_item_terms(theta: FloatArray, items: FloatArray) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
  """Return each item's information, its log-derivative, and P'' / P' with its derivative, every ability by every item.

  The information is that of :py:func:`irtlib.irt.information`, term for term.

  Returns
  -------
  tuple[numpy.ndarray, numpy.ndarray, numpy.ndarray, numpy.ndarray]
      Each item's I_i, I_i' / I_i, P'' / P' and its derivative, of shape ``theta.shape + (n,)``.
  """
  a, _, c, d = items.T
  curve = _curve(theta, items)
  rising, falling = curve.logistic, curve.complement
  # with L the logistic, P' = a (d - c) L (1 - L) and P'' = a P' (1 - 2L)
  shape = a * (falling - rising)
  # P' / (P Q) from the curve's ratios, which stay finite where P' underflows, and 1 - 2P, with (P Q)' = P' (1 - 2P)
  ratio = a * curve.floor_ratio * curve.ceiling_ratio / (d - c)
  return (
    a**2 * rising * falling * curve.floor_ratio * curve.ceiling_ratio,
    2.0 * shape - ratio * (curve.q - curve.p),
    shape,
    -2.0 * a * a * rising * falling,
  )


def _weighted_likelihood_root(
  responses: FloatArray, items: FloatArray, bounds: _Bounds, tol: float
) -> tuple[float, float, int, tuple[Warning, ...]]:
  """Return one examinee's WLE, its standard error, the score evaluations it took and the ranking's warnings."""
  if not responses.size:
    # every ability maximizes the weighted likelihood of no response, which gives no information
    return math.nan, math.inf, 0, ()

  examinee = _Examinee.of(responses, items)
  score = examinee.modified_score_at
  low, high = bounds
  scan = numpy.linspace(low, high, _SCAN_POINTS)
  values = examinee.modified_score(scan)
  evaluations = scan.size
  candidates: list[float] = []
  for index in _brackets(values).tolist():
    ends, ends_values = scan[index : index + 2].tolist(), values[index : index + 2].tolist()
    root, used = _root(score, ends[0], ends[1], ends_values[0], ends_values[1], tol=tol)
    candidates.append(root)
    evaluations += used
  candidates.extend(_outward_bounds(values, bounds))
  ranking: tuple[Warning, ...] = ()
  if len(candidates) == 1:
    theta = candidates[0]
  else:
    theta, ranking_evaluations, ranking = _most_likely(score, low, candidates)
    evaluations += ranking_evaluations
  return theta, irt.see(theta, items), evaluations, ranking


def _brackets(values: FloatArray) -> IntArray:
  """Return the flat indices where the modified score at the scan's points turns from + to -, along its last axis.

  Each is a maximum of the weighted likelihood between a point and the next; a zero at the right is a valid end of
  Brent's bracket.

  Returns
  -------
  numpy.ndarray
      The index of each such point, flat over the other axes.
  """
  return numpy.flatnonzero((values[..., :-1] > 0.0) & (values[..., 1:] <= 0.0))


def _outward_bounds(values: FloatArray, bounds: _Bounds) -> list[float]:
  """Return the bounds that the modified score, at the scan's ends, points out of: maxima of the weighted likelihood."""
  return [bound for bound, outward in zip(bounds, (values[0] <= 0.0, values[-1] > 0.0), strict=True) if outward]


def _weighted_likelihood_roots(matrix: FloatArray, items: FloatArray, bounds: _Bounds, tol: float) -> AbilityEstimates:
  """Return what :py:func:`_weighted_likelihood_root` returns for each row, every row's scan and roots at once.

  The rows with several maxima, or none, are ranked one at a time, each with the warnings it gets alone.

  Returns
  -------
  AbilityEstimates
      Each row's estimate, standard error, evaluations of the modified score and warnings.
  """
  batch = _Rows.of(matrix, items)
  rows = numpy.flatnonzero(batch.answered.any(axis=1))
  scans = _Scans.of(batch, rows, bounds, tol)
  theta = numpy.full(matrix.shape[0], math.nan)
  evaluations = numpy.zeros(matrix.shape[0], dtype=int)
  evaluations[rows] = _SCAN_POINTS
  numpy.add.at(evaluations, rows[scans.owner], scans.used)
  settled = scans.settled
  theta[rows[settled]] = scans.only_candidate(bounds)[settled]
  ranking = list(_no_warnings(matrix.shape[0]))
  for k in numpy.flatnonzero(~settled).tolist():
    row = int(rows[k])
    examinee = _Examinee.of(matrix[row, batch.answered[row]], items[batch.answered[row]])
    theta[row], ranking_evaluations, ranking[row] = _most_likely(
      examinee.modified_score_at, bounds[0], scans.candidates(k, bounds)
    )
    evaluations[row] += ranking_evaluations
  return AbilityEstimates(
    theta,
    _inverse_root_information(batch, theta, Information.FISHER),
    evaluations,
    numpy.zeros(theta.size, dtype=bool),
    tuple(ranking),
  )


@dataclass(frozen=True, slots=True)
class _Scans:
  """Many rows' scans of Warm's modified score, and the roots Brent's method finds in their brackets."""

  values: FloatArray
  """The modified score of each row, by rows, at each of the scan's points."""
  owner: IntArray
  """Each bracket's row, as its position among the rows scanned: in the order of the rows, and within each, of the
  brackets."""
  roots: FloatArray
  """Each bracket's root."""
  used: IntArray
  """Each bracket's evaluations of the modified score, besides the two at its ends."""
  starts: IntArray
  """Where each row's brackets start, and after the last row's, where they end."""

  @classmethod
  def of(cls, batch: _Rows, rows: IntArray, bounds: _Bounds, tol: float) -> Self:
    """Return the scans of the given rows at the scan's points within the bounds, and the roots in their brackets."""
    scan = numpy.linspace(*bounds, _SCAN_POINTS)
    values = batch.modified_score_grid(scan, rows)
    owner, index = numpy.divmod(_brackets(values), scan.size - 1)
    roots, used = _roots(
      batch.modified_score,
      rows[owner],
      (scan[index], scan[index + 1]),
      (values[owner, index], values[owner, index + 1]),
      tol=tol,
    )
    return cls(values, owner, roots, used, numpy.searchsorted(owner, numpy.arange(rows.size + 1)))

  def of_row(self, k: int) -> slice:
    """Return the brackets of the row at position ``k``, which are consecutive."""
    return slice(int(self.starts[k]), int(self.starts[k + 1]))

  @property
  def n_candidates(self) -> IntArray:
    """Return each row's number of maxima of the weighted likelihood: roots, and bounds the score points out of."""
    return numpy.diff(self.starts) + (self.values[:, 0] <= 0.0) + (self.values[:, -1] > 0.0)

  @property
  def settled(self) -> BoolArray:
    """Return whether each row has a single maximum."""
    return self.n_candidates == 1

  def only_candidate(self, bounds: _Bounds) -> FloatArray:
    """Return the maximum of each row that has one: its root, else the bound the score points out of."""
    root = numpy.full(self.values.shape[0], math.nan)
    root[self.owner] = self.roots
    bound = numpy.where(self.values[:, 0] <= 0.0, bounds[0], bounds[1])
    return numpy.where(numpy.isnan(root), bound, root)

  def candidates(self, k: int, bounds: _Bounds) -> list[float]:
    """Return the maxima of the row at position ``k``, its roots then the bounds, in the order of the one-row search."""
    return self.roots[self.of_row(k)].tolist() + _outward_bounds(self.values[k], bounds)


def _most_likely(
  score: Callable[[float], float], low: float, candidates: list[float]
) -> tuple[float, int, tuple[Warning, ...]]:
  """Return the candidate of largest weighted likelihood, the score evaluations spent, and quad's warnings."""
  # The modified score is the derivative of the weighted log-likelihood, so its integral from the lower bound ranks the
  # candidates by weighted likelihood
  heights = []
  evaluations = 0
  found: list[Warning] = []
  for candidate in candidates:
    # with full_output, quad returns its convergence warning instead of raising it
    height, _, info, *message = quad(score, low, candidate, limit=200, full_output=1)
    heights.append(height)
    evaluations += info["neval"]
    found.extend(IntegrationWarning(text) for text in message[:1])
  return candidates[int(numpy.argmax(heights))], evaluations, tuple(found)
