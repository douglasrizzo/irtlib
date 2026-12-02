"""Tests of Markov chain Monte Carlo calibration of the 1PL to 3PL.

Expected values come from the sources' closed forms and from brute force, as ADR-0003 asks of a method with no parity
cases: Gelman and Rubin's (1992) potential scale reduction worked by hand, the posterior ratio of each Metropolis step
written out with SciPy's densities, the posterior of one or two items integrated over a grid, the Bayes modal estimates
of marginal maximum likelihood under the same priors, and recovery of generating parameters.

The chains' Monte Carlo error is estimated by batch means, as Patz and Junker (1999a, p. 168) do: each chain's draws
are split into batches, and the standard error of a mean is the standard deviation of the batch means over the square
root of their number.
"""

from __future__ import annotations

import math
import warnings
from typing import TYPE_CHECKING

import numpy as np
import pytest
from numpy.polynomial.hermite_e import hermegauss
from scipy.special import expit, logit
from scipy.stats import lognorm, norm

from irtlib.calibration import ConvergenceWarning, Likelihood
from irtlib.drawing import draw_responses
from irtlib.mcmc import (
  MCMCCalibration,
  MCMCCalibrator,
  Proposals,
  _ability_log_ratio,  # noqa: PLC2701 - each step's acceptance ratio is checked against the posterior ratio
  _item_log_ratio,  # noqa: PLC2701
  _slope_log_ratio,  # noqa: PLC2701
  potential_scale_reduction,
)
from irtlib.mml import MMLCalibrator, Priors, marginal_log_likelihood

if TYPE_CHECKING:
  from irtlib.typing import FloatArray

_SLOPE_PRIOR = (0.0, 0.5)
_INTERCEPT_PRIOR = (0.0, 2.0)
_GUESSING_PRIOR = (float(logit(0.2)), 0.5)
# Patz and Junker's (1999a, p. 163) priors: a lognormal slope with log-scale standard deviation 1/2, and a normal
# intercept with standard deviation 2
_PRIORS = Priors(slope=_SLOPE_PRIOR, intercept=_INTERCEPT_PRIOR)


def _monte_carlo_error(draws: FloatArray, batches: int = 10) -> FloatArray:
  """Return the Monte Carlo standard error of the mean of draws shaped (chains, n, ...), by batch means."""
  chains, n = draws.shape[:2]
  size = n // batches
  means = draws[:, : size * batches].reshape(chains, batches, size, *draws.shape[2:]).mean(axis=2)
  return means.reshape(chains * batches, *draws.shape[2:]).std(axis=0, ddof=1) / math.sqrt(chains * batches)


def _two_pl_items(slopes: FloatArray, difficulties: FloatArray) -> FloatArray:
  """Return 2PL items [a, b, 0, 1]."""
  return np.column_stack([slopes, difficulties, np.zeros_like(slopes), np.ones_like(slopes)])


# ------------------------------------------------------------------ the potential scale reduction


def test_potential_scale_reduction_of_hand_made_chains() -> None:
  """Three chains of four draws give the corrected potential scale reduction, worked by hand.

  The chains (0, 1, 1, 2), (0, 2, 4, 2) and (3, 3, 3, 3) have means 1, 2, 3 and variances 2/3, 8/3, 0, so B = 4,
  W = 10/9, sigma^2 = 11/6 by Gelman and Rubin's (1992, p. 461) Equation 3 and V = 13/6. The variance of the chains'
  variances is 52/27, their covariance with the squared means -19/9 and with the means -1/3, so Equation 4 gives
  var(V) = 175/108 and the degrees of freedom are d = 1014/175. Brooks and Gelman's (1998, p. 438) corrected
  R = (V/W)(d + 3)/(d + 1) = (39/20)(1539/1189) = 60021/23780. The negated chains give the same value, since negating
  every draw negates both the grand mean and the covariance with the means. Fails if a term of Equation 4 has the wrong
  sign or factor, the correction is left out or is Gelman and Rubin's d/(d - 2), or the quantities after the first two
  axes are mixed.
  """
  chains = np.array([[0.0, 1.0, 1.0, 2.0], [0.0, 2.0, 4.0, 2.0], [3.0, 3.0, 3.0, 3.0]])
  reduction = potential_scale_reduction(np.stack([chains, -chains], axis=-1))
  np.testing.assert_allclose(reduction, math.sqrt(60021 / 23780), rtol=1e-12)


def test_potential_scale_reduction_is_infinite_where_no_chain_moves() -> None:
  """Chains that never move have W = 0, and an infinite potential scale reduction."""
  constant = np.array([[1.0, 1.0, 1.0], [2.0, 2.0, 2.0]])
  assert np.isposinf(potential_scale_reduction(constant))


def test_potential_scale_reduction_is_finite_at_two_degrees_of_freedom_or_fewer() -> None:
  """Chains whose pooled variance has at most 2 degrees of freedom get Brooks and Gelman's finite correction.

  The chains (0, 1, 2) and (2, 3, 4) have B = 6, W = 1, V = 11/3 and var(V) = 18, so d = 121/81 degrees of freedom.
  Brooks and Gelman (1998, p. 438) correct by (d + 3)/(d + 1) = 364/202, so R = (11/3)(364/202) = 2002/303. Fails with
  Gelman and Rubin's d/(d - 2), which is negative below 2 degrees of freedom (Brooks & Gelman, 1998, pp. 437-438).
  """
  short = np.array([[0.0, 1.0, 2.0], [2.0, 3.0, 4.0]])
  np.testing.assert_allclose(potential_scale_reduction(short), math.sqrt(2002 / 303), rtol=1e-12)


@pytest.mark.parametrize("shape", [(1, 10), (3, 1), (10,)], ids=["one chain", "one draw", "one axis"])
def test_potential_scale_reduction_needs_two_chains_of_two_draws(shape: tuple[int, ...]) -> None:
  """Fewer than two chains, or two draws per chain, have no between- or within-chain variance, and are refused."""
  with pytest.raises(ValueError, match="at least two chains of at least two draws"):
    potential_scale_reduction(np.zeros(shape))


# ------------------------------------------------------------------ each step's acceptance ratio

_RATIO_RESPONSES = np.array([
  [1.0, 0.0, 1.0],
  [0.0, np.nan, 1.0],
  [1.0, 1.0, 0.0],
  [np.nan, 1.0, 1.0],
  [0.0, 0.0, 0.0],
])
_RATIO_THETA = np.array([-1.2, 0.3, 0.8, -0.4, 1.9])


def _values(slopes: FloatArray, intercepts: FloatArray, guessing: FloatArray | None = None) -> FloatArray:
  """Return items in mirt's parameters: slope, intercept and the logits of c and d."""
  logit_c = guessing if guessing is not None else np.full(slopes.size, -np.inf)
  return np.column_stack([slopes, intercepts, logit_c, np.full(slopes.size, np.inf)])


def _response_log_likelihood(theta: FloatArray, values: FloatArray) -> FloatArray:
  """Return the log-likelihood of each of ``_RATIO_RESPONSES``, 0 where it is missing, written out with SciPy."""
  c = expit(values[:, 2])
  p = c + (1 - c) * expit(values[:, 0] * theta[:, np.newaxis] + values[:, 1])
  terms = np.where(_RATIO_RESPONSES == 1, np.log(p), np.log1p(-p))
  return np.where(np.isnan(_RATIO_RESPONSES), 0.0, terms)


def _log_prior(values: FloatArray, guessing: bool) -> FloatArray:
  """Return each item's log-prior with SciPy's densities: lognormal slope, normal intercept and logit of c."""
  log_prior = lognorm.logpdf(values[:, 0], s=_SLOPE_PRIOR[1], scale=math.exp(_SLOPE_PRIOR[0]))
  log_prior += norm.logpdf(values[:, 1], *_INTERCEPT_PRIOR)
  if guessing:
    log_prior += norm.logpdf(values[:, 2], *_GUESSING_PRIOR)
  return log_prior


@pytest.mark.parametrize("model", ["2PL", "3PL"])
def test_item_step_ratio_is_the_posterior_ratio_with_the_proposal_correction(model: str) -> None:
  """Each item's acceptance ratio is its posterior ratio times the reverse over the forward proposal density.

  Patz and Junker's (1999a, p. 156, Equation 8) ratio, with the likelihood of each item's answered responses, SciPy's
  densities of the priors, and the slope's lognormal proposal density (Patz & Junker, 1999b, p. 349, Equation 12) at
  the old slope from the new over the new from the old. Fails with the reciprocal correction, which their ratio on
  p. 161 of the 1999a paper prints, without the correction, with a prior left out or counted on another item, or with
  a missing response counted.
  """
  guessing = model == "3PL"
  priors = Priors(slope=_SLOPE_PRIOR, intercept=_INTERCEPT_PRIOR, guessing=_GUESSING_PRIOR if guessing else None)
  posterior = MCMCCalibrator(model, priors=priors)._posterior(_RATIO_RESPONSES)  # noqa: SLF001
  old = _values(
    np.array([0.8, 1.5, 2.2]), np.array([-0.5, 0.4, 1.1]), np.array([-1.0, -2.0, -0.5]) if guessing else None
  )
  new = _values(
    np.array([1.3, 0.9, 2.6]), np.array([-0.2, 0.9, 0.7]), np.array([-1.6, -1.1, -0.9]) if guessing else None
  )
  spread = 0.3
  # the proposal density of the slope's lognormal step from one slope to another; the normal steps' cancel
  forward = lognorm.logpdf(new[:, 0], s=spread, scale=old[:, 0])
  reverse = lognorm.logpdf(old[:, 0], s=spread, scale=new[:, 0])
  expected = (
    _response_log_likelihood(_RATIO_THETA, new).sum(axis=0)
    + _log_prior(new, guessing)
    + reverse
    - _response_log_likelihood(_RATIO_THETA, old).sum(axis=0)
    - _log_prior(old, guessing)
    - forward
  )
  new_terms, old_terms = posterior.terms(_RATIO_THETA, new), posterior.terms(_RATIO_THETA, old)
  np.testing.assert_allclose(_item_log_ratio(posterior, new_terms, old_terms, new, old), expected, rtol=1e-10)


def test_one_pl_steps_count_the_shared_slope_once() -> None:
  """The 1PL's shared slope step takes every response and one prior; its intercept steps take no slope prior.

  The slope's ratio sums the likelihood over every item, adds the lognormal prior once and the proposal correction
  once; the intercepts' ratios add only their own normal priors. Fails if the slope's prior is counted once per item,
  or if an intercept step adds it.
  """
  posterior = MCMCCalibrator("1PL", priors=_PRIORS)._posterior(_RATIO_RESPONSES)  # noqa: SLF001
  old = _values(np.full(3, 1.2), np.array([-0.5, 0.4, 1.1]))
  new = _values(np.full(3, 0.9), np.array([-0.5, 0.4, 1.1]))
  forward = lognorm.logpdf(0.9, s=0.2, scale=1.2)
  reverse = lognorm.logpdf(1.2, s=0.2, scale=0.9)
  prior = lognorm.logpdf([0.9, 1.2], s=_SLOPE_PRIOR[1], scale=math.exp(_SLOPE_PRIOR[0]))
  expected = (
    _response_log_likelihood(_RATIO_THETA, new).sum()
    - _response_log_likelihood(_RATIO_THETA, old).sum()
    + prior[0]
    - prior[1]
    + reverse
    - forward
  )
  new_terms, old_terms = posterior.terms(_RATIO_THETA, new), posterior.terms(_RATIO_THETA, old)
  assert _slope_log_ratio(posterior, new_terms, old_terms, new, old) == pytest.approx(expected, rel=1e-10)
  moved = _values(np.full(3, 1.2), np.array([0.1, -0.3, 1.5]))
  moved_terms = posterior.terms(_RATIO_THETA, moved)
  intercepts = (
    _response_log_likelihood(_RATIO_THETA, moved).sum(axis=0)
    - _response_log_likelihood(_RATIO_THETA, old).sum(axis=0)
    + norm.logpdf(moved[:, 1], *_INTERCEPT_PRIOR)
    - norm.logpdf(old[:, 1], *_INTERCEPT_PRIOR)
  )
  np.testing.assert_allclose(_item_log_ratio(posterior, moved_terms, old_terms, moved, old), intercepts, rtol=1e-10)


def test_ability_step_ratio_is_the_posterior_ratio() -> None:
  """Each examinee's acceptance ratio is the likelihood of its answered responses times the standard normal prior.

  The normal step is symmetric, so no proposal density enters (Patz & Junker, 1999a, p. 160). Fails if the prior is
  left out or not standard, or if a missing response is counted.
  """
  posterior = MCMCCalibrator(priors=_PRIORS)._posterior(_RATIO_RESPONSES)  # noqa: SLF001
  values = _values(np.array([0.8, 1.5, 2.2]), np.array([-0.5, 0.4, 1.1]))
  new_theta = _RATIO_THETA + np.array([0.7, -0.4, 1.1, 0.2, -1.5])
  expected = (
    _response_log_likelihood(new_theta, values).sum(axis=1)
    + norm.logpdf(new_theta)
    - _response_log_likelihood(_RATIO_THETA, values).sum(axis=1)
    - norm.logpdf(_RATIO_THETA)
  )
  new_terms, old_terms = posterior.terms(new_theta, values), posterior.terms(_RATIO_THETA, values)
  np.testing.assert_allclose(_ability_log_ratio(new_terms, old_terms, new_theta, _RATIO_THETA), expected, rtol=1e-10)


# ------------------------------------------------------------------ the posterior against brute force


def _grid_moments(log_posterior: FloatArray, *axes: FloatArray) -> list[tuple[float, float]]:
  """Return the mean and variance of each axis under a log-posterior on the grid the axes span."""
  weights = np.exp(log_posterior - log_posterior.max())
  weights /= weights.sum()
  moments = []
  for dimension, axis in enumerate(axes):
    shape = [1] * len(axes)
    shape[dimension] = axis.size
    values = axis.reshape(shape)
    mean = float(np.sum(weights * values))
    moments.append((mean, float(np.sum(weights * (values - mean) ** 2))))
  return moments


def _assert_moments(draws: FloatArray, mean: float, variance: float) -> None:
  """Assert that the draws' mean and variance are within four Monte Carlo standard errors of the exact ones."""
  assert abs(draws.mean() - mean) <= 4 * _monte_carlo_error(draws), (draws.mean(), mean)
  squared = (draws - mean) ** 2
  assert abs(squared.mean() - variance) <= 4 * _monte_carlo_error(squared), (squared.mean(), variance)


# Gauss-Hermite nodes and weights for the standard normal ability, independent of irtlib's grid
_NODES, _WEIGHTS = hermegauss(80)
_WEIGHTS /= math.sqrt(2 * math.pi)


def test_posterior_of_one_two_pl_item_matches_a_grid_integral() -> None:
  """The draws of one 2PL item have the mean and variance of its posterior integrated over a grid.

  With one item, the abilities integrate out to the marginal probability of a correct response, so the posterior of
  the log slope and the intercept is the binomial likelihood of the 70 correct and 25 incorrect responses times the
  priors, on a grid of 241 by 281 points with 80 Gauss-Hermite nodes; 5 missing responses count for nothing. Fails if
  the lognormal step's correction is reciprocal or missing, which moves the mean of the log slope by about 0.4, if the
  ability prior or step is wrong, or if missing responses are counted.
  """
  log_slope = np.linspace(-3.0, 3.0, 241)
  intercept = np.linspace(-1.5, 7.0, 281)
  logits = np.exp(log_slope)[:, None, None] * _NODES + intercept[None, :, None]
  marginal = expit(logits) @ _WEIGHTS
  log_posterior = (
    70 * np.log(marginal)
    + 25 * np.log1p(-marginal)
    + norm.logpdf(log_slope, *_SLOPE_PRIOR)[:, None]
    + norm.logpdf(intercept, *_INTERCEPT_PRIOR)[None, :]
  )
  (slope_mean, slope_variance), (intercept_mean, intercept_variance) = _grid_moments(
    log_posterior, log_slope, intercept
  )
  responses = np.concatenate([np.ones(70), np.zeros(25), np.full(5, np.nan)])[:, None]
  calibrator = MCMCCalibrator(
    priors=_PRIORS, chains=4, iterations=8000, proposals=Proposals(ability=2.0, slope=0.4, intercept=0.4)
  )
  calibration = calibrator.calibrate(responses, rng=20261128)
  slope, difficulty = calibration.draws[:, :, 0, 0], calibration.draws[:, :, 0, 1]
  _assert_moments(np.log(slope), slope_mean, slope_variance)
  _assert_moments(-slope * difficulty, intercept_mean, intercept_variance)


def test_posterior_of_two_one_pl_items_matches_a_grid_integral() -> None:
  """The draws of two 1PL items, sharing a slope, have the mean and variance of their posterior on a grid.

  The marginal probability of each response pattern, the two items answered or one, integrates the abilities with 80
  Gauss-Hermite nodes, and the posterior of the log slope and the two intercepts is the product of these over the
  examinees times the priors, the slope's counted once, on a grid of 61 points per axis. Fails if the shared slope's
  step counts its prior once per item, or keeps the responses' terms of a rejected step.
  """
  patterns = {(1.0, 1.0): 40, (1.0, 0.0): 20, (0.0, 1.0): 10, (0.0, 0.0): 25, (1.0, np.nan): 4, (np.nan, 0.0): 3}
  log_slope = np.linspace(-2.5, 2.0, 61)
  first = np.linspace(-1.0, 3.5, 61)
  second = np.linspace(-1.5, 2.0, 61)
  log_posterior = np.empty((log_slope.size, first.size, second.size))
  for row, slope in enumerate(np.exp(log_slope)):
    p_first = expit(slope * _NODES + first[:, None])[:, None, :]
    p_second = expit(slope * _NODES + second[:, None])[None, :, :]
    log_posterior[row] = 0.0
    for (one, two), count in patterns.items():
      # a missing response contributes the factor 1
      factor_first = 1.0 if np.isnan(one) else (p_first if one else 1 - p_first)
      factor_second = 1.0 if np.isnan(two) else (p_second if two else 1 - p_second)
      log_posterior[row] += count * np.log(np.broadcast_to(factor_first * factor_second, (61, 61, 80)) @ _WEIGHTS)
  log_posterior += norm.logpdf(log_slope, *_SLOPE_PRIOR)[:, None, None]
  log_posterior += (
    norm.logpdf(first, *_INTERCEPT_PRIOR)[None, :, None] + norm.logpdf(second, *_INTERCEPT_PRIOR)[None, None, :]
  )
  moments = _grid_moments(log_posterior, log_slope, first, second)
  responses = np.repeat(np.array(list(patterns)), list(patterns.values()), axis=0)
  calibrator = MCMCCalibrator(
    "1PL", priors=_PRIORS, chains=4, iterations=8000, proposals=Proposals(ability=1.6, slope=0.3, intercept=0.4)
  )
  calibration = calibrator.calibrate(responses, rng=20261128)
  slope = calibration.draws[:, :, 0, 0]
  np.testing.assert_array_equal(calibration.draws[:, :, 1, 0], slope)
  _assert_moments(np.log(slope), *moments[0])
  for item in range(2):
    _assert_moments(-slope * calibration.draws[:, :, item, 1], *moments[item + 1])


# ------------------------------------------------------------------ a simulated sample


@pytest.fixture(scope="module")
def simulated() -> tuple[FloatArray, FloatArray, MCMCCalibration]:
  """Return 10 generating items, the responses of 1,000 simulated examinees to them, and their calibration.

  The chains are short, and the tests below take their tolerances from the chains' own Monte Carlo error, so a
  calibration whose potential scale reduction is not below 1.1, which a short run can give, is kept.
  """
  rng = np.random.default_rng(20261128)
  items = _two_pl_items(rng.uniform(0.8, 2.0, 10), np.linspace(-1.5, 1.5, 10))
  responses = draw_responses(rng.normal(size=1000), items, rng=rng)
  responses[rng.random(responses.shape) < 0.05] = np.nan
  with warnings.catch_warnings():
    warnings.simplefilter("ignore", ConvergenceWarning)
    calibration = MCMCCalibrator(priors=_PRIORS, chains=4, iterations=3000).calibrate(responses, rng=rng)
  return items, responses, calibration


def test_posterior_means_agree_with_bayes_modal_estimates(
  simulated: tuple[FloatArray, FloatArray, MCMCCalibration],
) -> None:
  """The posterior means agree with marginal maximum likelihood's Bayes modal estimates under the same priors.

  Patz and Junker (1999a, p. 156) estimate the mode from a normal approximation to the draws, whose mode is their
  mean. Each mean is within four Monte Carlo standard errors of the mode, plus 0.3 posterior standard deviations for
  the mean's departure from the mode, which on this sample a run of 50,000 draws put at most 0.19 for the slopes
  and 0.07 for the difficulties (measured 2026-11-28). Fails if a prior, the ability prior or the likelihood differs
  between the two methods, or if the burn-in is kept.
  """
  _, responses, calibration = simulated
  mode = MMLCalibrator(priors=_PRIORS, tolerance=1e-10).calibrate(responses).estimates
  assert calibration.standard_errors is not None
  tolerance = 4 * _monte_carlo_error(calibration.draws) + 0.3 * calibration.standard_errors
  difference = np.abs(calibration.estimates - mode)[:, :2]
  assert np.all(difference <= tolerance[:, :2]), difference / calibration.standard_errors[:, :2]


def test_recovery_of_two_pl_parameters(simulated: tuple[FloatArray, FloatArray, MCMCCalibration]) -> None:
  """The posterior means of 1,000 simulated examinees with 5% of responses missing recover the generating items.

  Each estimate is within 3.5 of its posterior standard deviations, the standard error of Kim and Bolt (2007, p. 46),
  of the generating value, which a normal estimate misses once in 2,000. A sign error, or the abilities drawn on
  another scale, would put the slopes several standard deviations away.
  """
  items, _, calibration = simulated
  assert calibration.standard_errors is not None
  distance = np.abs(calibration.estimates - items)[:, :2] / calibration.standard_errors[:, :2]
  assert np.all(distance <= 3.5), distance


def test_result_summarizes_the_draws_kept(simulated: tuple[FloatArray, FloatArray, MCMCCalibration]) -> None:
  """The estimates, covariances and potential scale reductions summarize the draws kept, of every chain.

  The draws hold the 1,500 iterations after the burn-in of each of 4 chains; the estimates are their means, each
  item's covariance NumPy's covariance of its a and b over them, and the potential scale reductions theirs, NaN for c
  and d, which keep their values; the log-likelihood is the marginal one at the estimates, and after each iteration
  at the mean of the chains' items. Fails if the burn-in enters a summary, a summary is taken over one chain, a
  parameter not drawn gets a variance, or an iteration's log-likelihood is recorded at another iteration's items.
  """
  _, responses, calibration = simulated
  draws = calibration.draws
  assert draws.shape == (4, 1500, 10, 4)
  assert calibration.burn_in == 1500
  assert calibration.cycles == 3000
  np.testing.assert_allclose(calibration.estimates[:, :2], draws.mean(axis=(0, 1))[:, :2], rtol=1e-12)
  np.testing.assert_array_equal(calibration.estimates[:, 2:], [[0.0, 1.0]] * 10)
  assert calibration.covariances is not None
  pooled = draws.reshape(-1, 10, 4)
  for item in range(10):
    np.testing.assert_allclose(calibration.covariances[item, :2, :2], np.cov(pooled[:, item, :2].T), rtol=1e-10)
  assert np.all(np.isnan(calibration.covariances[:, 2:, :]))
  assert np.all(np.isnan(calibration.covariances[:, :, 2:]))
  reduction = calibration.potential_scale_reduction
  np.testing.assert_allclose(reduction[:, :2], potential_scale_reduction(draws[..., :2]), rtol=1e-12)
  assert np.all(np.isnan(reduction[:, 2:]))
  assert calibration.change == pytest.approx(np.nanmax(reduction))
  assert calibration.likelihood is Likelihood.MARGINAL
  assert calibration.log_likelihood == pytest.approx(marginal_log_likelihood(responses, calibration.estimates))
  # one log-likelihood per iteration, after the burn-in at the mean of the items the chains drew in it
  assert calibration.log_likelihoods.shape == (3000,)
  for kept in (0, 777, 1499):
    expected = marginal_log_likelihood(responses, draws[:, kept].mean(axis=0))
    assert calibration.log_likelihoods[1500 + kept] == pytest.approx(expected, rel=1e-12)
  assert calibration.n_parameters == 20
  assert calibration.ability_acceptance.shape == (4,)
  assert calibration.item_acceptance.shape == (4, 10)
  assert calibration.slope_acceptance is None


# ------------------------------------------------------------------ the contract


def _short_run(rng: int, priors: Priors = _PRIORS, **settings: object) -> MCMCCalibration:
  """Return a short calibration of a small sample, whose chains need not converge."""
  responses = draw_responses(np.linspace(-2, 2, 40), _two_pl_items(np.ones(3), np.array([-1.0, 0.0, 1.0])), rng=0)
  calibrator = MCMCCalibrator(priors=priors, chains=2, iterations=40, **settings)  # ty: ignore[invalid-argument-type]
  with warnings.catch_warnings():
    warnings.simplefilter("ignore", ConvergenceWarning)
    return calibrator.calibrate(responses, rng=rng)


def test_the_same_rng_gives_the_same_draws() -> None:
  """The same seed gives the same draws, and another seed others (ADR-0005)."""
  np.testing.assert_array_equal(_short_run(3).draws, _short_run(3).draws)
  assert not np.array_equal(_short_run(3).draws, _short_run(4).draws)


def test_chains_that_disagree_are_flagged() -> None:
  """Chains too short to agree say so in the result and warn with a ConvergenceWarning."""
  responses = draw_responses(np.linspace(-2, 2, 40), _two_pl_items(np.ones(3), np.array([-1.0, 0.0, 1.0])), rng=0)
  with pytest.warns(ConvergenceWarning, match="potential scale reduction"):
    calibration = MCMCCalibrator(priors=_PRIORS, chains=2, iterations=20).calibrate(responses, rng=1)
  assert not calibration.converged
  assert calibration.change >= 1.1


def test_one_pl_shares_its_slope_and_fixed_slope_keeps_it() -> None:
  """The 1PL draws one slope for every item and counts it once; a fixed slope is kept and counted as no parameter."""
  shared = _short_run(5, model="1PL")
  np.testing.assert_array_equal(shared.draws[..., 0], shared.draws[..., :1, 0].repeat(3, axis=-1))
  assert shared.n_parameters == 4
  assert shared.slope_acceptance is not None
  fixed = _short_run(5, fixed_slope=1.3, priors=Priors(intercept=_INTERCEPT_PRIOR))
  assert np.all(fixed.draws[..., 0] == 1.3)
  assert np.all(fixed.estimates[:, 0] == 1.3)
  assert fixed.n_parameters == 3


def test_three_pl_draws_its_guessing_parameters() -> None:
  """The 3PL draws every guessing parameter, inside (0, 1), and counts it with its potential scale reduction.

  Fails if the item step leaves the guessing parameters at their starting values, or the result treats them as fixed.
  """
  priors = Priors(slope=_SLOPE_PRIOR, intercept=_INTERCEPT_PRIOR, guessing=_GUESSING_PRIOR)
  calibration = _short_run(6, priors, model="3PL")
  guessing = calibration.draws[..., 2]
  assert np.all((guessing > 0) & (guessing < 1))
  assert np.all(np.ptp(guessing, axis=1) > 0)
  assert calibration.n_parameters == 9
  assert calibration.standard_errors is not None
  assert np.all(calibration.standard_errors[:, 2] > 0)
  # a parameter not drawn has NaN; these short chains may give an infinite one
  assert not np.any(np.isnan(calibration.potential_scale_reduction[:, 2]))


@pytest.mark.parametrize(
  ("arguments", "message"),
  [
    ({"model": "4PL", "priors": _PRIORS}, "1PL to the 3PL"),
    ({"priors": Priors(intercept=_INTERCEPT_PRIOR)}, "give the slope prior"),
    ({"model": "3PL", "priors": _PRIORS}, "give the guessing prior"),
    ({"priors": Priors(slope=_SLOPE_PRIOR)}, "give the intercept prior"),
    ({"priors": _PRIORS, "fixed_slope": 1.0}, "slope prior needs a drawn slope"),
    ({"priors": Priors(slope=_SLOPE_PRIOR, intercept=_INTERCEPT_PRIOR, guessing=_GUESSING_PRIOR)}, "needs the 3PL"),
    ({"priors": Priors(slope=_SLOPE_PRIOR, intercept=_INTERCEPT_PRIOR, upper=(2.0, 0.5))}, "needs the 4PL"),
    ({"priors": Priors(intercept=_INTERCEPT_PRIOR), "fixed_slope": 0.0}, "fixed_slope must be finite and positive"),
    ({"priors": _PRIORS, "chains": 1}, "chains must be at least 2"),
    ({"priors": _PRIORS, "iterations": 10, "burn_in": 9}, "leave at least two"),
    ({"priors": _PRIORS, "burn_in": -1}, "burn_in must be at least 0"),
    ({"priors": _PRIORS, "max_scale_reduction": 1.0}, "must be above 1"),
  ],
)
def test_invalid_settings(arguments: dict[str, object], message: str) -> None:
  """Settings outside the calibrator's contract are refused at construction, with a message naming the problem."""
  with pytest.raises(ValueError, match=message):
    MCMCCalibrator(**arguments)  # ty: ignore[invalid-argument-type]


@pytest.mark.parametrize("field", ["ability", "slope", "intercept", "guessing"])
@pytest.mark.parametrize("spread", [0.0, -0.1, math.inf, math.nan])
def test_proposals_must_be_finite_and_positive(field: str, spread: float) -> None:
  """A proposal spread that is not finite and positive is refused, naming the step."""
  with pytest.raises(ValueError, match=f"the {field} proposal must be finite and positive"):
    Proposals(**{field: spread})
