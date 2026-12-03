"""The quadrature grid, the ability priors, and each examinee's posterior over the grid."""

import math
from collections.abc import Callable
from dataclasses import dataclass, field, fields
from typing import Self, override

import numpy

from .irt import THETA_MAX_EXTENDED, THETA_MIN_EXTENDED
from .typing import FloatArray

type LogPrior = Callable[[FloatArray], FloatArray]
"""A log prior density: maps an array of abilities to their log-densities, elementwise, without writing to the array."""

_MIN_NODES = 2
_POSTERIOR_NDIM = 2


def normal_log_prior(mean: float = 0.0, sd: float = 1.0) -> LogPrior:
  """Return the log-density of a normal prior with the given mean and standard deviation.

  The prior pickles, equals any prior this function returns for the same arguments, and its repr is the call that
  builds it.

  Parameters
  ----------
  mean : float, optional
      Mean of the prior. Default is 0.
  sd : float, optional
      Standard deviation of the prior. Default is 1.

  Returns
  -------
  LogPrior
      A vectorized callable mapping abilities to their log-densities under the prior.

  Raises
  ------
  ValueError
      If ``mean`` is not finite, or ``sd`` is not finite and positive.

  Examples
  --------
  >>> normal_log_prior(mean=0.5, sd=2.0)
  normal_log_prior(mean=0.5, sd=2.0)
  """
  if not math.isfinite(mean):
    msg = f"mean must be finite, got {mean}"
    raise ValueError(msg)
  if not (math.isfinite(sd) and sd > 0):
    msg = f"sd must be positive and finite, got {sd}"
    raise ValueError(msg)
  return _NormalLogPrior(float(mean), float(sd))


# The priors are module-level classes rather than closures, so that an object holding one pickles, as one sent to a
# worker process must.
@dataclass(frozen=True, slots=True)
class _NormalLogPrior:
  """The normal log-density that :py:func:`normal_log_prior` returns."""

  mean: float
  sd: float
  _log_scale: float = field(init=False, repr=False, compare=False)
  """log(sd) + log(2 pi) / 2, the part of the log-density that does not depend on the ability."""

  def __post_init__(self) -> None:
    """Compute the part of the log-density that does not depend on the ability."""
    object.__setattr__(self, "_log_scale", math.log(self.sd) + 0.5 * math.log(2.0 * math.pi))

  def __call__(self, theta: FloatArray) -> FloatArray:
    """Return the log-density at each ability."""
    deviation = (theta - self.mean) / self.sd
    return -0.5 * deviation * deviation - self._log_scale

  @override
  def __repr__(self) -> str:
    """Return the call to :py:func:`normal_log_prior` that builds this prior."""
    return f"normal_log_prior(mean={self.mean!r}, sd={self.sd!r})"


def uniform_log_prior(low: float = THETA_MIN_EXTENDED, high: float = THETA_MAX_EXTENDED) -> LogPrior:
  """Return the log-density of a uniform prior on ``[low, high]``.

  The log-density is minus the log of the width inside the bounds, the bounds included, and -inf outside them. The
  prior pickles, equals any prior this function returns for the same arguments, and its repr is the call that builds
  it.

  Parameters
  ----------
  low : float, optional
      Lower bound of the prior's support. Default is ``irtlib.irt.THETA_MIN_EXTENDED``.
  high : float, optional
      Upper bound of the prior's support. Default is ``irtlib.irt.THETA_MAX_EXTENDED``.

  Returns
  -------
  LogPrior
      A vectorized callable mapping abilities to their log-densities under the prior.

  Raises
  ------
  ValueError
      If either bound is not finite or ``high <= low``.

  Examples
  --------
  >>> uniform_log_prior()
  uniform_log_prior(low=-6.0, high=6.0)
  """
  if not (math.isfinite(low) and math.isfinite(high)):
    msg = f"low and high must be finite, got low={low}, high={high}"
    raise ValueError(msg)
  if high <= low:
    msg = f"high must be greater than low, got low={low}, high={high}"
    raise ValueError(msg)
  return _UniformLogPrior(float(low), float(high))


@dataclass(frozen=True, slots=True)
class _UniformLogPrior:
  """The uniform log-density that :py:func:`uniform_log_prior` returns."""

  low: float
  high: float

  def __call__(self, theta: FloatArray) -> FloatArray:
    """Return the log-density at each ability: minus the log of the width inside the bounds, -inf outside."""
    inside = (theta >= self.low) & (theta <= self.high)
    return numpy.where(inside, float(numpy.log(1.0 / (self.high - self.low))), -numpy.inf)

  @override
  def __repr__(self) -> str:
    """Return the call to :py:func:`uniform_log_prior` that builds this prior."""
    return f"uniform_log_prior(low={self.low!r}, high={self.high!r})"


# eq=False: generated equality and hashing would compare the arrays, which raises; a grid is compared by identity
@dataclass(frozen=True, slots=True, eq=False)
class QuadratureGrid:
  """The nodes abilities are integrated over, each with a weight.

  A node's mass is proportional to its weight times the prior density there, so the weights take part in the
  posterior itself; equal weights, as :py:meth:`uniform` builds, cancel in the normalization. Two grids are equal only
  if they are the same object, and a grid can be a set member or a dictionary key.

  Parameters
  ----------
  nodes : numpy.ndarray
      One-dimensional array of finite abilities.
  weights : numpy.ndarray
      One-dimensional array of finite, positive weights, one per node.

  Raises
  ------
  ValueError
      If the arrays are not one-dimensional, differ in length, have fewer than two entries, or hold nodes that are
      not finite or weights that are not finite and positive.
  """

  nodes: FloatArray
  weights: FloatArray

  @override
  def __repr__(self) -> str:
    """Return the class, the number of nodes and the lowest and highest node, on one line."""
    return (
      f"QuadratureGrid(n_nodes={self.nodes.size}, low={float(self.nodes.min())!r}, high={float(self.nodes.max())!r})"
    )

  def __post_init__(self) -> None:
    """Validate the nodes and weights."""
    if self.nodes.ndim != 1 or self.weights.ndim != 1:
      msg = "nodes and weights must be one-dimensional"
      raise ValueError(msg)
    if self.nodes.shape != self.weights.shape:
      msg = f"nodes and weights must have the same length, got {self.nodes.size} and {self.weights.size}"
      raise ValueError(msg)
    if self.nodes.size < _MIN_NODES:
      msg = f"a grid needs at least {_MIN_NODES} nodes, got {self.nodes.size}"
      raise ValueError(msg)
    if not numpy.isfinite(self.nodes).all():
      msg = "nodes must be finite"
      raise ValueError(msg)
    if not (numpy.isfinite(self.weights).all() and (self.weights > 0).all()):
      msg = "weights must be finite and positive"
      raise ValueError(msg)

  @classmethod
  def uniform(cls, n_nodes: int = 121, low: float = THETA_MIN_EXTENDED, high: float = THETA_MAX_EXTENDED) -> Self:
    """Return a grid of equally spaced nodes from ``low`` to ``high``, each weighing the spacing.

    Parameters
    ----------
    n_nodes : int, optional
        Number of nodes, both bounds included. Default is 121, a spacing of 0.1 on the default bounds.
    low : float, optional
        First node. Default is ``irtlib.irt.THETA_MIN_EXTENDED``.
    high : float, optional
        Last node. Default is ``irtlib.irt.THETA_MAX_EXTENDED``.

    Returns
    -------
    QuadratureGrid
        The grid, with every weight equal to the spacing of the nodes.

    Raises
    ------
    ValueError
        If ``n_nodes < 2`` or ``high <= low``.

    Examples
    --------
    >>> grid = QuadratureGrid.uniform()
    >>> grid.nodes.size, float(grid.nodes[0]), float(grid.nodes[-1]), float(grid.weights[0])
    (121, -6.0, 6.0, 0.1)
    """
    if n_nodes < _MIN_NODES:
      msg = f"n_nodes must be at least {_MIN_NODES}, got {n_nodes}"
      raise ValueError(msg)
    if high <= low:
      msg = f"high must be greater than low, got low={low}, high={high}"
      raise ValueError(msg)
    nodes = numpy.linspace(low, high, n_nodes, dtype=float)
    weights = numpy.full(n_nodes, (high - low) / (n_nodes - 1), dtype=float)
    return cls(nodes=nodes, weights=weights)


# eq=False: a precomputed prior holds arrays, so it is compared by identity, like a grid
@dataclass(frozen=True, slots=True, eq=False)
class GridPrior:
  """A prior over the nodes of a grid, evaluated and checked once, for posteriors computed many times on them.

  It keeps copies of the grid's nodes and of each node's log weight plus log prior density, so changing the grid's
  arrays afterwards does not change it. :py:meth:`posterior` returns what :py:func:`posterior` returns for the same
  grid and prior, without evaluating the prior again.

  Parameters
  ----------
  grid : QuadratureGrid
      The nodes and their weights.
  log_prior : LogPrior
      Vectorized log-density of the prior.

  Raises
  ------
  ValueError
      If the log-prior is NaN or +inf at a node, or -inf at every node.

  Examples
  --------
  >>> import numpy
  >>> prior = GridPrior(QuadratureGrid.uniform(3, -1.0, 1.0), uniform_log_prior(-1.0, 1.0))
  >>> prior.posterior(numpy.log(numpy.array([[0.2, 0.5, 0.8]]))).round(4)
  array([[0.1333, 0.3333, 0.5333]])
  """

  grid: QuadratureGrid
  log_prior: LogPrior
  nodes: FloatArray = field(init=False, repr=False)
  """The grid's nodes when the prior was evaluated, read-only."""
  _node_log_masses: FloatArray = field(init=False, repr=False)
  """Each node's log weight plus log prior density, checked."""

  def __post_init__(self) -> None:
    """Copy the grid's nodes, and evaluate and check the prior on them, both read-only."""
    nodes, log_masses = self.grid.nodes.copy(), _log_masses(self.grid, self.log_prior)
    nodes.setflags(write=False)
    log_masses.setflags(write=False)
    object.__setattr__(self, "nodes", nodes)
    object.__setattr__(self, "_node_log_masses", log_masses)

  def __setstate__(self, state: list[object]) -> None:
    """Restore the fields from ``state``, with the nodes and log-masses read-only."""
    # NumPy's pickling does not keep an array's read-only flag; the state is the dataclass's, each field's value in the
    # fields' order
    for name, value in zip((item.name for item in fields(self)), state, strict=True):
      object.__setattr__(self, name, value)
    self.nodes.setflags(write=False)
    self._node_log_masses.setflags(write=False)

  def posterior(self, log_likelihood: FloatArray) -> FloatArray:
    """Return each examinee's posterior over the nodes, from its log-likelihood at them.

    Parameters
    ----------
    log_likelihood : numpy.ndarray
        Each examinee's log-likelihood at each node, shape ``(examinees, nodes)``; -inf where the likelihood is 0.

    Returns
    -------
    numpy.ndarray
        The posterior probabilities, shape ``(examinees, nodes)``, each row summing to 1.

    Raises
    ------
    ValueError
        If ``log_likelihood`` is not of shape ``(examinees, nodes)``, if the log-likelihood is NaN or +inf at a node,
        or if an examinee's posterior has no mass at any node.
    """
    return _posterior(log_likelihood, self._node_log_masses)


def _log_masses(grid: QuadratureGrid, log_prior: LogPrior) -> FloatArray:
  """Return the log of each node's weight times the prior density there, unnormalized, after checking it."""
  log_masses = log_prior(grid.nodes) + numpy.log(grid.weights)
  if numpy.isnan(log_masses).any() or numpy.isposinf(log_masses).any():
    msg = "the log-prior is NaN or +inf at some node"
    raise ValueError(msg)
  if not numpy.isfinite(log_masses).any():
    msg = "the prior has no mass at any node of the grid"
    raise ValueError(msg)
  return log_masses


def _normalized(log_masses: FloatArray) -> FloatArray:
  """Return the exponential of log-masses normalized along the last axis, each row shifted by its maximum first."""
  return _normalized_and_log_sums(log_masses)[0]


def _normalized_and_log_sums(log_masses: FloatArray) -> tuple[FloatArray, FloatArray]:
  """Return :py:func:`_normalized`'s masses, and the log of each row's sum of the masses before it normalizes them."""
  peak = log_masses.max(axis=-1, keepdims=True)
  masses = numpy.exp(log_masses - peak)
  sums = masses.sum(axis=-1, keepdims=True)
  return masses / sums, (peak + numpy.log(sums))[..., 0]


def prior_masses(grid: QuadratureGrid, log_prior: LogPrior) -> FloatArray:
  """Return the prior's mass at each node of a grid: the node's weight times the prior density there, normalized.

  The masses are the posterior of an examinee who answered no item.

  Parameters
  ----------
  grid : QuadratureGrid
      The nodes and their weights.
  log_prior : LogPrior
      Vectorized log-density of the prior.

  Returns
  -------
  numpy.ndarray
      One mass per node, summing to 1.

  Raises
  ------
  ValueError
      If the log-prior is NaN or +inf at a node, or -inf at every node.

  Examples
  --------
  >>> prior_masses(QuadratureGrid.uniform(4, -1.0, 2.0), uniform_log_prior(-1.0, 2.0))
  array([0.25, 0.25, 0.25, 0.25])
  """
  return _normalized(_log_masses(grid, log_prior))


def posterior(log_likelihood: FloatArray, grid: QuadratureGrid, log_prior: LogPrior) -> FloatArray:
  """Return each examinee's posterior over the nodes of a grid, from its log-likelihood at the nodes.

  An examinee's posterior mass at a node is proportional to the node's weight times the prior density and the
  likelihood there. A row of zeros, the log-likelihood of an examinee who answered no item, gives the prior's masses.

  Parameters
  ----------
  log_likelihood : numpy.ndarray
      Each examinee's log-likelihood at each node, shape ``(examinees, nodes)``; -inf where the likelihood is 0.
  grid : QuadratureGrid
      The nodes and their weights.
  log_prior : LogPrior
      Vectorized log-density of the prior.

  Returns
  -------
  numpy.ndarray
      The posterior probabilities, shape ``(examinees, nodes)``, each row summing to 1.

  Raises
  ------
  ValueError
      If ``log_likelihood`` is not of shape ``(examinees, nodes)``, if the log-prior or the log-likelihood is NaN or
      +inf at a node, or if an examinee's posterior has no mass at any node.

  Examples
  --------
  >>> import numpy
  >>> grid = QuadratureGrid.uniform(3, -1.0, 1.0)
  >>> likelihood = numpy.array([[0.2, 0.5, 0.8], [1.0, 1.0, 1.0]])
  >>> posterior(numpy.log(likelihood), grid, uniform_log_prior(-1.0, 1.0)).round(4)
  array([[0.1333, 0.3333, 0.5333],
         [0.3333, 0.3333, 0.3333]])
  """
  return _posterior(log_likelihood, _log_masses(grid, log_prior))


def _posterior(log_likelihood: FloatArray, log_masses: FloatArray) -> FloatArray:
  """Return each examinee's posterior from its log-likelihood at the nodes and the nodes' checked log-masses."""
  return _posterior_and_log_sums(log_likelihood, log_masses)[0]


def _posterior_and_log_sums(log_likelihood: FloatArray, log_masses: FloatArray) -> tuple[FloatArray, FloatArray]:
  """Return each examinee's posterior, and the log of the sum over the nodes of its likelihood times the masses."""
  log_likelihood = numpy.asarray(log_likelihood, dtype=float)
  n_nodes = log_masses.size
  if log_likelihood.ndim != _POSTERIOR_NDIM or log_likelihood.shape[1] != n_nodes:
    msg = (
      f"log_likelihood must have one row per examinee and one column per node, shape (examinees, {n_nodes}), got "
      f"{log_likelihood.shape}"
    )
    raise ValueError(msg)
  # a log-likelihood of +inf meets the prior's -inf as NaN, which the checks below name
  with numpy.errstate(invalid="ignore"):
    log_joint = log_likelihood + log_masses
  # a log-joint finite at every node has mass in every row and no NaN or +inf log-likelihood, so it passes both checks
  if not numpy.isfinite(log_joint).all():
    undefined = (numpy.isnan(log_likelihood) | numpy.isposinf(log_likelihood)).any(axis=1)
    if undefined.any():
      msg = f"the log-likelihood is NaN or +inf for the examinees in rows {numpy.flatnonzero(undefined).tolist()}"
      raise ValueError(msg)
    massless = ~numpy.isfinite(log_joint).any(axis=1)
    if massless.any():
      msg = f"the posterior has no mass at any node for the examinees in rows {numpy.flatnonzero(massless).tolist()}"
      raise ValueError(msg)
  return _normalized_and_log_sums(log_joint)


def posterior_mean(post: FloatArray, nodes: FloatArray) -> FloatArray:
  """Return the mean of each examinee's posterior over the nodes.

  Parameters
  ----------
  post : numpy.ndarray
      Posterior probabilities, shape ``(examinees, nodes)``, as :py:func:`posterior` returns.
  nodes : numpy.ndarray
      The nodes the probabilities refer to.

  Returns
  -------
  numpy.ndarray
      The probability-weighted mean of the nodes, one per examinee.

  Examples
  --------
  >>> import numpy
  >>> posterior_mean(numpy.array([[0.25, 0.5, 0.25], [0.0, 0.5, 0.5]]), numpy.array([-1.0, 0.0, 1.0]))
  array([0. , 0.5])
  """
  return (post * nodes).sum(axis=1)


def posterior_variance(post: FloatArray, nodes: FloatArray) -> FloatArray:
  """Return the variance of each examinee's posterior over the nodes.

  Parameters
  ----------
  post : numpy.ndarray
      Posterior probabilities, shape ``(examinees, nodes)``, as :py:func:`posterior` returns.
  nodes : numpy.ndarray
      The nodes the probabilities refer to.

  Returns
  -------
  numpy.ndarray
      The probability-weighted mean of the squared distances between the nodes and the examinee's
      :py:func:`posterior_mean`, one per examinee.

  Examples
  --------
  >>> import numpy
  >>> posterior_variance(numpy.array([[0.25, 0.5, 0.25], [0.0, 0.5, 0.5]]), numpy.array([-1.0, 0.0, 1.0]))
  array([0.5 , 0.25])
  """
  mean = posterior_mean(post, nodes)
  return (post * (nodes - mean[:, numpy.newaxis]) ** 2).sum(axis=1)


def expected_posterior_variance(post: FloatArray, nodes: FloatArray, probabilities: FloatArray) -> FloatArray:
  """Return the variance each examinee's posterior is expected to have after one more response to each item.

  For each examinee and item, the posterior is updated with a correct and with an incorrect response to the item, and
  the variances of the two updated posteriors are averaged, each weighted by the probability the examinee's posterior
  predicts for its response. A response that the posterior predicts with probability 0 adds nothing. Identical columns
  of ``probabilities`` give identical values, bit for bit. The :doc:`/methods/models/quadrature` page gives the
  definition and its sources.

  Parameters
  ----------
  post : numpy.ndarray
      Posterior probabilities, shape ``(examinees, nodes)``, as :py:func:`posterior` returns.
  nodes : numpy.ndarray
      The nodes the probabilities refer to, shape ``(nodes,)``.
  probabilities : numpy.ndarray
      Each item's probability of a correct response at each node, shape ``(nodes, items)``, as
      :py:func:`irtlib.irt.icc` returns for the nodes.

  Returns
  -------
  numpy.ndarray
      The expected posterior variances, shape ``(examinees, items)``.

  Raises
  ------
  ValueError
      If ``nodes`` is not one-dimensional, ``post`` is not of shape ``(examinees, nodes)`` or ``probabilities`` is not
      of shape ``(nodes, items)``.

  Examples
  --------
  >>> import numpy
  >>> post = numpy.array([[0.2, 0.8], [0.5, 0.5]])
  >>> expected_posterior_variance(post, numpy.array([-1.0, 1.0]), numpy.array([[0.2], [0.8]])).round(4)
  array([[0.4706],
         [0.64  ]])
  """
  n_nodes = nodes.shape[0] if nodes.ndim == 1 else None
  if (
    n_nodes is None
    or post.ndim != _POSTERIOR_NDIM
    or post.shape[1] != n_nodes
    or probabilities.ndim != _POSTERIOR_NDIM
    or probabilities.shape[0] != n_nodes
  ):
    msg = (
      "post must have one row per examinee and one column per node, and probabilities one row per node and one column "
      f"per item, for one-dimensional nodes; got post {post.shape}, nodes {nodes.shape} and probabilities "
      f"{probabilities.shape}"
    )
    raise ValueError(msg)
  column = nodes[:, numpy.newaxis]
  responses = (probabilities, 1.0 - probabilities)
  expected = numpy.zeros((post.shape[0], probabilities.shape[1]))
  # one examinee at a time, so that memory stays at the nodes-by-items arrays below, whatever the number of examinees
  for examinee, masses in enumerate(post):
    for likelihood in responses:
      # The posterior times the probability of the response at each node: its sum over the nodes is the response's
      # predicted probability, and its sums over the node axis, not matrix products, round identical items alike.
      joint = masses[:, numpy.newaxis] * likelihood
      predicted = joint.sum(axis=0)
      mean = numpy.divide((joint * column).sum(axis=0), predicted, out=numpy.zeros_like(predicted), where=predicted > 0)
      # the predicted probability times the updated posterior's variance, 0 for a response predicted with probability 0
      expected[examinee] += (joint * (column - mean) ** 2).sum(axis=0)
  return expected
