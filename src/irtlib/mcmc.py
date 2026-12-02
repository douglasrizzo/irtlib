"""Calibration of the 1PL to 3PL by Markov chain Monte Carlo, from several chains, with their potential scale reduction.

A calibration draws every examinee's ability and every item's parameters, in turn, from their posterior given the
responses, under a prior on every item parameter (:py:class:`irtlib.mml.Priors`) and abilities normal with mean 0 and
variance 1. Several chains start from random values and run side by side; :py:func:`potential_scale_reduction`
compares them. The draws are kept in the parameters of an item bank, ``[a, b, c, d]``.
"""

import math
import warnings
from dataclasses import dataclass
from typing import override

import numpy
import numpy.typing as npt
from scipy.special import logit

from ._m_step import _GUESSING, _INTERCEPT, _SLOPE, _UPPER, _log_prior_densities, _PriorTerm, _to_items
from ._responses import _N_COLUMNS
from ._text import scalar
from .bank import IrtModel
from .calibration import Calibration, ConvergenceWarning, Likelihood, _valid_items, default_grid, validate_responses
from .irt import log_response_probabilities
from .mml import Priors, _prior_terms_of, marginal_log_likelihood
from .typing import BoolArray, FloatArray

# Patz and Junker's (1999b, p. 353) proposal spreads: the abilities', and the slopes' and intercepts' for the 2PL and
# for the 3PL
_ABILITY_SPREAD = 0.8
_ITEM_SPREAD = 0.09
_THREE_PL_SPREAD = 0.12
# their uniform step of c within 0.05 of its value has a standard deviation of 0.05 / sqrt(3), which at their prior
# mean c = 1/4 is 0.154 on the logit of c, whose derivative there is 1 / (c (1 - c))
_GUESSING_SPREAD = 0.15
# Culpepper's (2016, Section 3.1) random starts: slopes uniform on (0, 3), intercepts and abilities standard normal
_START_SLOPE_HIGH = 3.0
# draws have an axis of chains and one of draws, at least two of each
_CHAIN_AXES = 2
_MIN_CHAINS = 2
_MIN_DRAWS = 2
# a t distribution has a finite variance above 2 degrees of freedom
_MIN_FREEDOM = 2


@dataclass(frozen=True, slots=True)
class Proposals:
  """The spreads of the random-walk steps of a Markov chain Monte Carlo calibration.

  Each is the standard deviation of a normal step: of an ability, of the log of a slope, of an intercept, or of the
  logit of a guessing parameter. Larger steps are accepted less often; the calibration reports how often each was.

  Parameters
  ----------
  ability : float, optional
      The step of every ability. Default is 0.8.
  slope : float or None, optional
      The step of the log of every slope, the 1PL's shared slope included. Default is 0.12 for the 3PL and 0.09
      otherwise.
  intercept : float or None, optional
      The step of every intercept, ``-a * b``. Default is 0.12 for the 3PL and 0.09 otherwise.
  guessing : float, optional
      The step of the logit of every guessing parameter, for the 3PL. Default is 0.15.

  Raises
  ------
  ValueError
      If a spread is not finite and positive.

  Examples
  --------
  >>> Proposals(ability=1.1).ability
  1.1
  """

  ability: float = _ABILITY_SPREAD
  slope: float | None = None
  intercept: float | None = None
  guessing: float = _GUESSING_SPREAD

  def __post_init__(self) -> None:
    """Check that every spread given is finite and positive."""
    for name, spread in [
      ("ability", self.ability),
      ("slope", self.slope),
      ("intercept", self.intercept),
      ("guessing", self.guessing),
    ]:
      if spread is not None and not (math.isfinite(spread) and spread > 0):
        msg = f"the {name} proposal must be finite and positive, got {spread}"
        raise ValueError(msg)


# repr=False: the decorator would generate a repr of every array, over Calibration's one line
@dataclass(frozen=True, slots=True, repr=False)
class MCMCCalibration(Calibration):
  """The result of a calibration by Markov chain Monte Carlo: its summaries, and every chain's draws.

  It is a :py:class:`~irtlib.calibration.Calibration`, whose fields summarize the draws kept, so item fit and model
  comparison take it, and it prints as one does, with its burn-in.

  Parameters
  ----------
  estimates, covariances : numpy.ndarray
      The posterior means of each item's ``[a, b, c, d]`` over the draws of every chain, and the posterior covariance
      of each item's draws, whose variances give the standard errors; a parameter the model does not draw keeps its
      value, with NaN in its row and column.
  log_likelihood, log_likelihoods, likelihood, grid : float, numpy.ndarray, Likelihood, QuadratureGrid
      The marginal log-likelihood at the estimates, and after each iteration at the mean of the items the chains
      drew in it, so that ``cycles`` is the iterations of each chain, burn-in included; abilities are integrated over
      the default grid, which item fit reuses.
  converged, change : bool, float
      Whether every potential scale reduction is below the calibrator's limit, with a
      :py:class:`~irtlib.calibration.ConvergenceWarning` if not, and the largest of them.
  items, n_parameters, item_parameters, abilities : ItemBank or None, int, numpy.ndarray, None
      As in every :py:class:`~irtlib.calibration.Calibration`; ``abilities`` is None.
  draws : numpy.ndarray
      Every chain's draws ``[a, b, c, d]`` of every item after the burn-in, of shape ``(chains, iterations - burn_in,
      n_items, 4)``: ``draws[k, t, i]`` is item ``i`` after iteration ``burn_in + t + 1`` of chain ``k``. A parameter
      not estimated keeps its value in every draw. The burn-in is not kept.
  burn_in : int
      The iterations of each chain before the first draw kept.
  potential_scale_reduction : numpy.ndarray
      The potential scale reduction of each estimate over the chains, in the shape of ``estimates``, NaN for a
      parameter not estimated.
  ability_acceptance : numpy.ndarray
      For each chain, the share of the steps of the abilities accepted after the burn-in, over every examinee.
  item_acceptance : numpy.ndarray
      For each chain and item, the share of the steps of the item's parameters accepted after the burn-in, of shape
      ``(chains, n_items)``; for the 1PL with an estimated slope, of the item's intercept.
  slope_acceptance : numpy.ndarray or None
      For each chain, the share of the steps of the 1PL's shared slope accepted after the burn-in; None unless the
      1PL estimates its slope.
  """

  draws: FloatArray
  burn_in: int
  potential_scale_reduction: FloatArray
  ability_acceptance: FloatArray
  item_acceptance: FloatArray
  slope_acceptance: FloatArray | None

  @override
  def _attributes(self, names: list[str]) -> list[tuple[str, str]]:
    """Return the calibration's attributes, with the burn-in and, when it is None, the slope's acceptance."""
    # zero-argument super() fails in a dataclass with slots on Python 3.13, whose decorator builds a new class
    attributes = Calibration._attributes(self, names)  # noqa: SLF001 - the method this one extends
    after_cycles = [label for label, _ in attributes].index("cycles") + 1
    attributes.insert(after_cycles, ("burn_in", scalar(self.burn_in)))
    return attributes if self.slope_acceptance is not None else [*attributes, ("slope_acceptance", "None")]


def potential_scale_reduction(draws: npt.ArrayLike) -> FloatArray:
  """Return Gelman and Rubin's potential scale reduction of each quantity drawn by several chains.

  It is the factor by which the spread of the draws could still shrink if the chains ran on: near 1 once the chains
  agree, and large while each still covers only part of the distribution. The
  :doc:`/methods/calibration/mcmc` page gives its formula.

  Parameters
  ----------
  draws : array_like
      The draws kept from each chain, of shape ``(chains, n, ...)``: ``n`` draws per chain of a scalar, or of an array
      of quantities.

  Returns
  -------
  numpy.ndarray
      The potential scale reduction of each quantity, of shape ``draws.shape[2:]``; ``inf`` where no chain varies, or
      where the estimated degrees of freedom of the pooled variance are at most 2.

  Raises
  ------
  ValueError
      If there are fewer than two chains or fewer than two draws per chain.

  Examples
  --------
  >>> import numpy
  >>> draws = numpy.random.default_rng(0).normal(size=(4, 1000))
  >>> float(potential_scale_reduction(draws).round(2))
  1.0
  >>> draws[3] += 1  # one chain away from the others
  >>> float(potential_scale_reduction(draws).round(2))
  1.2
  """
  x = numpy.asarray(draws, dtype=float)
  if x.ndim < _CHAIN_AXES or x.shape[0] < _MIN_CHAINS or x.shape[1] < _MIN_DRAWS:
    msg = f"draws must hold at least two chains of at least two draws each, got shape {x.shape}"
    raise ValueError(msg)
  m, n = x.shape[:2]
  # Gelman and Rubin's (1992, pp. 460-461) steps: each chain's mean and variance, B and W, then V and its variance
  means, variances = x.mean(axis=1), x.var(axis=1, ddof=1)
  b = n * means.var(axis=0, ddof=1)
  w = variances.mean(axis=0)
  v = (n - 1) / n * w + b / n + b / (m * n)
  covariances = _chain_covariance(variances, means**2) - 2 * means.mean(axis=0) * _chain_covariance(variances, means)
  v_variance = (
    ((n - 1) / n) ** 2 / m * variances.var(axis=0, ddof=1)
    + ((m + 1) / (m * n)) ** 2 * 2 / (m - 1) * b**2
    + 2 * (m + 1) * (n - 1) / (m * n**2) * n / m * covariances
  )
  with numpy.errstate(divide="ignore", invalid="ignore"):
    # an estimated variance of V that is not positive leaves V's degrees of freedom infinite, and no correction
    df = numpy.where(v_variance > 0, 2 * v**2 / v_variance, numpy.inf)
    correction = numpy.where(numpy.isinf(df), 1.0, df / (df - 2))
    reduction = numpy.sqrt(v / w * correction)
  return numpy.where((w > 0) & (df > _MIN_FREEDOM), reduction, numpy.inf)


def _covariances(draws: FloatArray, estimated: BoolArray) -> FloatArray:
  """Return the covariance of each item's draws over every chain, NaN in the rows and columns of a parameter not drawn.

  Parameters
  ----------
  draws : numpy.ndarray
      The draws kept, of shape ``(chains, n, n_items, 4)``.
  estimated : numpy.ndarray
      Which of each item's parameters were drawn, of shape ``(n_items, 4)``.

  Returns
  -------
  numpy.ndarray
      One 4 x 4 matrix per item, with divisor the number of draws less one.
  """
  pooled = draws.reshape(-1, *draws.shape[2:])
  deviations = pooled - pooled.mean(axis=0)
  covariances = numpy.einsum("nij,nik->ijk", deviations, deviations) / (pooled.shape[0] - 1)
  return numpy.where(estimated[:, :, numpy.newaxis] & estimated[:, numpy.newaxis, :], covariances, numpy.nan)


def _chain_covariance(first: FloatArray, second: FloatArray) -> FloatArray:
  """Return the sample covariance of two quantities over the chains, the first axis, with divisor m - 1."""
  deviations = (first - first.mean(axis=0)) * (second - second.mean(axis=0))
  return deviations.sum(axis=0) / (first.shape[0] - 1)


def _open_uniform(generator: numpy.random.Generator, high: float, size: int) -> FloatArray:
  """Return draws uniform on the open interval (0, high), whose lower end, unlike NumPy's, is never drawn."""
  return generator.uniform(math.nextafter(0.0, 1.0), high, size)


@dataclass(frozen=True, slots=True)
class _Posterior:
  """The posterior a chain draws from: the responses, the item priors, and which parameters each step draws."""

  correct: BoolArray
  """Where a response is correct."""
  incorrect: BoolArray
  """Where a response is incorrect; a missing response is neither."""
  priors: tuple[_PriorTerm, ...]
  item_columns: tuple[int, ...]
  """The columns of each item's parameters that the item step draws together."""
  shared_slope: bool
  """Whether a slope every item shares is drawn by a step of its own, the 1PL's."""

  def terms(self, theta: FloatArray, values: FloatArray) -> FloatArray:
    """Return the log-likelihood of each response, 0 where it is missing, examinees by items."""
    log_p, log_q = log_response_probabilities(theta, _to_items(values))
    return numpy.where(self.correct, log_p, numpy.where(self.incorrect, log_q, 0.0))


def _ability_log_ratio(new_terms: FloatArray, old_terms: FloatArray, new: FloatArray, old: FloatArray) -> FloatArray:
  """Return each examinee's log acceptance ratio of a symmetric step of its ability, under the normal prior."""
  return new_terms.sum(axis=1) - old_terms.sum(axis=1) - (new**2 - old**2) / 2


def _item_log_ratio(
  posterior: _Posterior, new_terms: FloatArray, old_terms: FloatArray, new: FloatArray, old: FloatArray
) -> FloatArray:
  """Return each item's log acceptance ratio of a step of its parameters in the item step's columns."""
  columns = list(posterior.item_columns)
  log_prior = _log_prior_densities(new, posterior.priors) - _log_prior_densities(old, posterior.priors)
  log_ratio = new_terms.sum(axis=0) - old_terms.sum(axis=0) + log_prior[:, columns].sum(axis=1)
  if _SLOPE in columns:
    # the lognormal step's proposal density at the old slope from the new over the reverse: new slope / old slope
    log_ratio += numpy.log(new[:, _SLOPE]) - numpy.log(old[:, _SLOPE])
  return log_ratio


def _slope_log_ratio(
  posterior: _Posterior, new_terms: FloatArray, old_terms: FloatArray, new: FloatArray, old: FloatArray
) -> float:
  """Return the log acceptance ratio of a lognormal step of the slope every item shares, its prior counted once."""
  log_prior = _log_prior_densities(new[:1], posterior.priors) - _log_prior_densities(old[:1], posterior.priors)
  hastings = math.log(new[0, _SLOPE]) - math.log(old[0, _SLOPE])
  return float(new_terms.sum() - old_terms.sum() + log_prior[0, _SLOPE] + hastings)


@dataclass(slots=True)
class _Chain:
  """One chain's state: the abilities, the item parameters in mirt's parameterization, and each response's term."""

  posterior: _Posterior
  spreads: tuple[float, float, float, float]
  """The steps of an ability, a log slope, an intercept and a logit of c."""
  generator: numpy.random.Generator
  theta: FloatArray
  values: FloatArray
  terms: FloatArray
  item_accepted: FloatArray
  """The steps of each item accepted while counting; the next two count the abilities', over the examinees, and the
  shared slope's."""
  ability_accepted: int = 0
  slope_accepted: int = 0

  def iterate(self, *, count: bool) -> FloatArray:
    """Draw every ability, then the 1PL's shared slope, then every item, counting the steps accepted if asked.

    Returns
    -------
    numpy.ndarray
        The items ``[a, b, c, d]`` drawn.
    """
    abilities = self.abilities()
    slope = int(self.slope()) if self.posterior.shared_slope else 0
    items = self.items()
    if count:
      self.ability_accepted += abilities
      self.slope_accepted += slope
      self.item_accepted += items
    return _to_items(self.values)

  def abilities(self) -> int:
    """Draw every ability by a Metropolis step, and return how many steps were accepted."""
    proposal = self.theta + self.spreads[0] * self.generator.standard_normal(self.theta.size)
    terms = self.posterior.terms(proposal, self.values)
    accept = self._accept(_ability_log_ratio(terms, self.terms, proposal, self.theta))
    self.theta = numpy.where(accept, proposal, self.theta)
    self.terms[accept] = terms[accept]
    return int(accept.sum())

  def slope(self) -> bool:
    """Draw the slope every item shares by a lognormal Metropolis-Hastings step, and return whether it was accepted."""
    proposal = self.values.copy()
    proposal[:, _SLOPE] *= math.exp(self.spreads[1] * self.generator.standard_normal())
    terms = self.posterior.terms(self.theta, proposal)
    accept = bool(
      self._accept(numpy.array([_slope_log_ratio(self.posterior, terms, self.terms, proposal, self.values)]))[0]
    )
    if accept:
      self.values, self.terms = proposal, terms
    return accept

  def items(self) -> BoolArray:
    """Draw every item's parameters by a Metropolis-Hastings step, and return which steps were accepted."""
    n_items = self.values.shape[0]
    proposal = self.values.copy()
    columns = self.posterior.item_columns
    if _SLOPE in columns:
      proposal[:, _SLOPE] *= numpy.exp(self.spreads[1] * self.generator.standard_normal(n_items))
    proposal[:, _INTERCEPT] += self.spreads[2] * self.generator.standard_normal(n_items)
    if _GUESSING in columns:
      proposal[:, _GUESSING] += self.spreads[3] * self.generator.standard_normal(n_items)
    terms = self.posterior.terms(self.theta, proposal)
    accept = self._accept(_item_log_ratio(self.posterior, terms, self.terms, proposal, self.values))
    self.values[accept] = proposal[accept]
    self.terms[:, accept] = terms[:, accept]
    return accept

  def _accept(self, log_ratio: FloatArray) -> BoolArray:
    """Return which steps are accepted: each with probability min(1, ratio), never where the ratio is NaN."""
    # log(1 - U) for U uniform on [0, 1) is the log of a uniform draw on (0, 1], never log(0)
    return numpy.log1p(-self.generator.random(log_ratio.shape)) < log_ratio


class MCMCCalibrator:
  """Calibrate the 1PL to 3PL by Markov chain Monte Carlo, from several chains, with priors on every item parameter.

  Each call to :py:meth:`calibrate` draws from the posterior of the items of one response matrix, which may have
  missing responses, with abilities normal with mean 0 and variance 1. Every chain starts from random values, keeps
  its draws after the burn-in, and the chains are compared by their potential scale reduction.

  The :doc:`/methods/calibration/mcmc` page gives the method, its sources and the origin of each default.

  Parameters
  ----------
  model : irtlib.IrtModel or str, optional
      ``"2PL"``, the default, draws a slope per item; ``"1PL"`` one slope shared by every item; ``"3PL"`` also a
      guessing parameter per item.
  priors : irtlib.mml.Priors
      Priors on the slope, the intercept and the logit of the guessing parameter of every item: one on each parameter
      the model draws.
  fixed_slope : float, optional
      A slope every item keeps instead of drawing it, with any model.
  chains : int, optional
      The number of chains. Default is 5.
  iterations : int, optional
      The iterations of each chain, burn-in included; each draws every ability and then every item. Default is
      10,000.
  burn_in : int, optional
      The iterations of each chain before the first draw kept. Default is half of ``iterations``.
  proposals : Proposals, optional
      The spreads of the random-walk steps. Default is :py:class:`Proposals`' defaults.
  max_scale_reduction : float, optional
      The convergence check: the calibration converges when every potential scale reduction is below this. Default
      is 1.1.

  Raises
  ------
  ValueError
      If the model is the 4PL; a prior is missing on a parameter the model draws, or given on one it does not draw;
      ``fixed_slope`` is not finite and positive; ``chains`` is less than 2; ``burn_in`` is negative or leaves fewer
      than two draws per chain; or ``max_scale_reduction`` is not above 1.

  Examples
  --------
  >>> import numpy
  >>> from irtlib.drawing import draw_responses
  >>> items = numpy.array([[1.0, -1.0, 0.0, 1.0], [1.0, 0.0, 0.0, 1.0], [1.0, 1.0, 0.0, 1.0]])
  >>> responses = draw_responses(numpy.random.default_rng(0).normal(size=200), items, rng=1)
  >>> calibrator = MCMCCalibrator(
  ...   fixed_slope=1.0, priors=Priors(intercept=(0.0, 2.0)), iterations=1000, proposals=Proposals(intercept=0.3)
  ... )
  >>> calibration = calibrator.calibrate(responses, rng=2)
  >>> calibration.draws.shape, calibration.converged
  ((5, 500, 3, 4), True)
  """

  def __init__(  # noqa: PLR0913 - a calibrator takes its settings at construction (ADR-0006)
    self,
    model: IrtModel | str = IrtModel.PL2,
    *,
    priors: Priors,
    fixed_slope: float | None = None,
    chains: int = 5,
    iterations: int = 10_000,
    burn_in: int | None = None,
    proposals: Proposals | None = None,
    max_scale_reduction: float = 1.1,
  ) -> None:
    self._model = IrtModel(model)
    match self._model:
      case IrtModel.PL1 | IrtModel.PL2 | IrtModel.PL3:
        pass
      case _:
        msg = f"MCMCCalibrator calibrates the 1PL to the 3PL, got {self._model}"
        raise ValueError(msg)
    if fixed_slope is not None and not (math.isfinite(fixed_slope) and fixed_slope > 0):
      msg = f"fixed_slope must be finite and positive, got {fixed_slope}"
      raise ValueError(msg)
    if chains < _MIN_CHAINS:
      msg = f"chains must be at least 2, got {chains}"
      raise ValueError(msg)
    burn_in = iterations // 2 if burn_in is None else burn_in
    if burn_in < 0 or iterations - burn_in < _MIN_DRAWS:
      msg = f"burn_in must be at least 0 and leave at least two of the {iterations} iterations, got {burn_in}"
      raise ValueError(msg)
    if not max_scale_reduction > 1:
      msg = f"max_scale_reduction must be above 1, got {max_scale_reduction}"
      raise ValueError(msg)
    self._fixed_slope = fixed_slope
    self._estimated = self._estimated_columns()
    self._check_priors(priors)
    self._priors = _prior_terms_of(priors)
    self._chains = chains
    self._iterations = iterations
    self._burn_in = burn_in
    self._spreads = self._resolved(proposals if proposals is not None else Proposals())
    self._max_scale_reduction = max_scale_reduction

  def calibrate(self, responses: FloatArray, rng: int | numpy.random.Generator | None = None) -> MCMCCalibration:
    """Draw from the posterior of the items of a response matrix.

    Parameters
    ----------
    responses : numpy.ndarray
        The response matrix: one row per examinee, one column per item, holding 1, 0 or NaN for a missing response.
    rng : int or numpy.random.Generator or None, optional
        The source of the draws; each chain draws from a stream spawned from it. None draws fresh entropy.

    Returns
    -------
    MCMCCalibration
        The posterior means, their posterior standard deviations and the marginal log-likelihood at them, with every
        chain's draws after the burn-in, their potential scale reduction and how often each step was accepted. If a
        potential scale reduction is not below ``max_scale_reduction``, the result says so and a
        :py:class:`~irtlib.calibration.ConvergenceWarning` is issued; if an item's estimates are not valid in an item
        bank, the result's bank leaves the item out and a ``RuntimeWarning`` names it.

    Raises
    ------
    TypeError
        If the responses are neither Booleans, integers nor floats.
    ValueError
        If the responses fail :py:func:`irtlib.calibration.validate_responses`.
    """
    matrix = validate_responses(responses)
    posterior = self._posterior(matrix)
    chains = [self._start(posterior, generator) for generator in numpy.random.default_rng(rng).spawn(self._chains)]
    kept = self._iterations - self._burn_in
    draws = numpy.empty((self._chains, kept, matrix.shape[1], _N_COLUMNS))
    log_likelihoods = numpy.empty(self._iterations)
    grid = default_grid()
    for iteration in range(self._iterations):
      items = numpy.stack([chain.iterate(count=iteration >= self._burn_in) for chain in chains])
      if iteration >= self._burn_in:
        draws[:, iteration - self._burn_in] = items
      log_likelihoods[iteration] = marginal_log_likelihood(matrix, items.mean(axis=0), grid)
    estimated = numpy.broadcast_to(self._estimated, draws.shape[2:])
    # a parameter not estimated keeps its value exactly
    estimates = numpy.where(estimated, draws.mean(axis=(0, 1)), draws[0, 0])
    covariances = _covariances(draws, estimated)
    reduction = numpy.full(estimated.shape, numpy.nan)
    reduction[estimated] = potential_scale_reduction(draws[..., estimated])
    largest = float(reduction[estimated].max())
    converged = largest < self._max_scale_reduction
    if not converged:
      warnings.warn(
        f"the chains' largest potential scale reduction is {largest:.3g}, not below {self._max_scale_reduction:g}; "
        "run longer chains",
        ConvergenceWarning,
        stacklevel=2,
      )
    return MCMCCalibration(
      estimates=estimates,
      items=_valid_items(estimates),
      covariances=covariances,
      log_likelihood=marginal_log_likelihood(matrix, estimates, grid),
      log_likelihoods=log_likelihoods,
      likelihood=Likelihood.MARGINAL,
      n_parameters=int(estimated[:, 1:].sum()) + (1 if posterior.shared_slope else int(estimated[:, _SLOPE].sum())),
      item_parameters=estimated.sum(axis=1),
      converged=converged,
      change=largest,
      grid=grid,
      abilities=None,
      draws=draws,
      burn_in=self._burn_in,
      potential_scale_reduction=reduction,
      ability_acceptance=numpy.array([chain.ability_accepted for chain in chains]) / (kept * matrix.shape[0]),
      item_acceptance=numpy.stack([chain.item_accepted for chain in chains]) / kept,
      slope_acceptance=numpy.array([chain.slope_accepted for chain in chains]) / kept
      if posterior.shared_slope
      else None,
    )

  def _posterior(self, matrix: FloatArray) -> _Posterior:
    """Return the posterior of the items of a response matrix, under the calibrator's model and priors."""
    shared_slope = self._model is IrtModel.PL1 and self._fixed_slope is None
    return _Posterior(
      correct=matrix == 1,
      incorrect=matrix == 0,
      priors=self._priors,
      item_columns=tuple(
        column
        for column in (_SLOPE, _INTERCEPT, _GUESSING)
        if self._estimated[column] and not (column == _SLOPE and shared_slope)
      ),
      shared_slope=shared_slope,
    )

  def _start(self, posterior: _Posterior, generator: numpy.random.Generator) -> _Chain:
    """Return a chain at random starting values, drawn from its generator."""
    n_examinees, n_items = posterior.correct.shape
    values = numpy.empty((n_items, _N_COLUMNS))
    if self._fixed_slope is not None:
      values[:, _SLOPE] = self._fixed_slope
    elif posterior.shared_slope:
      values[:, _SLOPE] = _open_uniform(generator, _START_SLOPE_HIGH, 1)
    else:
      values[:, _SLOPE] = _open_uniform(generator, _START_SLOPE_HIGH, n_items)
    values[:, _INTERCEPT] = generator.standard_normal(n_items)
    values[:, _GUESSING] = logit(_open_uniform(generator, 1.0, n_items)) if self._estimated[_GUESSING] else -numpy.inf
    values[:, _UPPER] = numpy.inf  # d = 1
    theta = generator.standard_normal(n_examinees)
    terms = posterior.terms(theta, values)
    return _Chain(posterior, self._spreads, generator, theta, values, terms, item_accepted=numpy.zeros(n_items))

  def _estimated_columns(self) -> BoolArray:
    """Return which of each item's slope, intercept, guessing parameter and upper asymptote the model draws."""
    return numpy.array([self._fixed_slope is None, True, self._model is IrtModel.PL3, False])

  def _check_priors(self, priors: Priors) -> None:
    """Check that the priors put one prior on each parameter the model draws, and none on another.

    Raises
    ------
    ValueError
        If a parameter the model draws has no prior, or a parameter it does not draw has one.
    """
    if priors.slope is not None and self._fixed_slope is not None:
      msg = "a slope prior needs a drawn slope, not fixed_slope"
      raise ValueError(msg)
    if priors.guessing is not None and self._model is not IrtModel.PL3:
      msg = f"a guessing prior needs the 3PL, got {self._model}"
      raise ValueError(msg)
    if priors.upper is not None:
      msg = "an upper prior needs the 4PL, which MCMCCalibrator does not calibrate"
      raise ValueError(msg)
    given = [priors.slope is not None, priors.intercept is not None, priors.guessing is not None]
    names = ["slope", "intercept", "guessing"]
    missing = [name for name, drawn, has in zip(names, self._estimated, given, strict=False) if drawn and not has]
    if missing:
      msg = (
        f"Markov chain Monte Carlo needs a prior on every parameter it draws: give the {' and '.join(missing)} prior"
      )
      raise ValueError(msg)

  def _resolved(self, proposals: Proposals) -> tuple[float, float, float, float]:
    """Return the spreads of an ability, a log slope, an intercept and a logit of c, with the model's defaults."""
    item_spread = _THREE_PL_SPREAD if self._model is IrtModel.PL3 else _ITEM_SPREAD
    return (
      proposals.ability,
      proposals.slope if proposals.slope is not None else item_spread,
      proposals.intercept if proposals.intercept is not None else item_spread,
      proposals.guessing,
    )
