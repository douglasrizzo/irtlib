"""Plots of item response quantities, drawn with matplotlib.

The module needs matplotlib, which the plot extra installs: ``pip install 'irtlib[plot]'``. Each function takes its
data first, as irtlib's own objects and arrays, and its options as keyword-only arguments, draws on the ``ax`` it is
given or on the axes of a new figure, and returns the axes it drew on. Each draws on one axes with one y scale: views
of two quantities, such as an item's characteristic and information curves, are two calls on axes the caller lays
out. A plot of one series takes a ``label``, so that several drawn on one axes compare. Plots follow the caller's
matplotlib style, set with ``plt.style.use`` or ``plt.style.context``. :doc:`/adr/0011-plotting` gives the reasons.

Items are labelled by their names in an :py:class:`irtlib.ItemBank`; an item matrix names them by position, as a bank
built from it does.
"""

# The guard runs before the private modules import matplotlib, so it must sit here.
try:  # noqa: RUF067
  import matplotlib as _matplotlib  # noqa: F401 - the import that tells a user without the extra what to install
except ImportError as error:
  _missing = "irtlib.plot needs matplotlib; install it with: pip install 'irtlib[plot]'"
  raise ImportError(_missing) from error

from ._calibration import Parameter, convergence, estimator_bias, item_estimates_ci, mcmc_trace, parameter_recovery
from ._examinees import (
  ability_histogram,
  item_person_map,
  likelihood,
  number_correct_conversion,
  population_posterior,
  precision,
  prior_posterior,
)
from ._fit import empirical_icc, invariance, pathway_map, person_fit_map, person_profile, sx2_item
from ._items import Curve, item_curve, item_envelope
from ._screening import item_statistics, number_correct_histogram, rest_score_curve
from ._test_functions import bank_information, expected_score, relative_efficiency, reliability, standard_error

__all__ = [
  "Curve",
  "Parameter",
  "ability_histogram",
  "bank_information",
  "convergence",
  "empirical_icc",
  "estimator_bias",
  "expected_score",
  "invariance",
  "item_curve",
  "item_envelope",
  "item_estimates_ci",
  "item_person_map",
  "item_statistics",
  "likelihood",
  "mcmc_trace",
  "number_correct_conversion",
  "number_correct_histogram",
  "parameter_recovery",
  "pathway_map",
  "person_fit_map",
  "person_profile",
  "population_posterior",
  "precision",
  "prior_posterior",
  "relative_efficiency",
  "reliability",
  "rest_score_curve",
  "standard_error",
  "sx2_item",
]
