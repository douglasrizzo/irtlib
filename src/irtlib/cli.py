r"""The ``irtlib`` command: calibrate, score and check fit on files, from a shell (ADR-0019).

Each command of a calibrator, estimator or fit statistic calls it, and its options other than its files are the
call's keyword arguments, with hyphens for underscores and the API's own default when left out:
``irtlib calibrate mml --max-cycles 100`` calls :py:class:`~irtlib.mml.MMLCalibrator` with ``max_cycles=100``. A
settings object takes one option per field, such as ``--slope-prior MEAN SD`` for :py:class:`~irtlib.mml.Priors`'
``slope``; ``--seed`` is ``rng``, and ``--prior`` a normal or uniform ability prior. Arguments that take Python
objects, the grids and :py:func:`~irtlib.ability.maximum_likelihood`'s ``fallback``, have no option.
``irtlib <command> --help`` lists a command's options.

The files are those of :py:mod:`irtlib.files` and :py:meth:`ItemBank.to_csv <irtlib.ItemBank.to_csv>`, and ``-D``
gives a bank file's scaling constant. A command prints its result as ``print()`` shows it, or, for ``compare``,
``classical`` and ``draw``, a table or a line of its own; writes a file only for an option that names one; and prints
each warning as one line on standard error. It exits with status 0 when it ran, a calibration that did not converge
included; 1 for an error, printed without a traceback; and 2 for a mistake in the command line.

.. code-block:: text

   irtlib calibrate {mml,cml,jml,mcmc} RESPONSES [options] [--out CALIBRATION] [--bank-out BANK]
   irtlib score {eap,map,ml,wle} RESPONSES --bank BANK [options] [--out ABILITIES]
   irtlib score number-correct --bank BANK [--prior KIND A B] [-D D]
   irtlib fit {s-x2,mean-squares} RESPONSES --calibration CALIBRATION [options]
   irtlib fit persons RESPONSES --bank BANK --abilities ABILITIES [-D D]
   irtlib compare CALIBRATION [CALIBRATION ...] --responses RESPONSES [--g2]
   irtlib classical RESPONSES
   irtlib generate N_ITEMS --out BANK [--model MODEL] [--corr CORR] [--seed SEED] [-D D]
   irtlib draw --bank BANK (--examinees N | --abilities ABILITIES) --out RESPONSES [--seed SEED] [-D D]
"""

import argparse
import csv
import itertools
import sys
import warnings
from collections.abc import Callable, Sequence
from importlib.metadata import version
from typing import Any

import numpy

from ._text import Column, counted, summary, table
from .ability import (
  AbilityEstimates,
  Information,
  WleStandardError,
  expected_a_posteriori,
  maximum_a_posteriori,
  maximum_likelihood,
  number_correct_eap,
  weighted_likelihood,
)
from .bank import ItemBank, _generated_names
from .calibration import Calibration
from .classical import item_rest_correlation, proportion_correct
from .cml import CMLCalibrator
from .comparison import ChiSquareTest, aic, bic, g2, likelihood_ratio
from .drawing import draw_responses
from .files import (
  read_abilities,
  read_calibration,
  read_responses,
  write_abilities,
  write_calibration,
  write_responses,
)
from .fit import mean_squares, person_mean_squares, s_x2
from .jml import JMLCalibrator
from .mcmc import MCMCCalibrator, Proposals
from .mml import MMLCalibrator, Priors
from .quadrature import LogPrior, normal_log_prior, uniform_log_prior

_MODELS = ("1PL", "2PL", "3PL", "4PL")
_PRIORS = {
  "slope": "the log of each slope",
  "intercept": "each intercept, -a * b",
  "guessing": "the logit of each guessing parameter",
  "upper": "the logit of each upper asymptote",
}
"""The fields of the priors, and the scale each puts its normal prior on."""
_PROPOSALS = ("ability", "slope", "intercept", "guessing")

# an option left out is absent from the namespace, so the API's default applies
_SUPPRESS: dict[str, Any] = {"argument_default": argparse.SUPPRESS}


def main(argv: Sequence[str] | None = None) -> int:
  """Run the ``irtlib`` command and return its exit status.

  Parameters
  ----------
  argv : sequence of str, optional
      The command line's arguments, after the program's name. Default is None, which reads the process's.

  Returns
  -------
  int
      0 when the command ran, and 1 when it failed with an error, which it prints on standard error. A mistake in
      the command line exits with status 2 before the command runs.
  """
  arguments = _parser().parse_args(argv)
  failure = ""
  with warnings.catch_warnings(record=True) as caught:
    # a command shows each warning once, whatever the filters of the process that runs it
    warnings.simplefilter("default")
    try:
      arguments.run(arguments)
    # what bad input raises: irtlib's checks, and a file missing, unreadable, truncated or not of its format
    except (OSError, EOFError, TypeError, ValueError, csv.Error) as error:
      failure = f"irtlib: error: {error}"
    finally:
      for warning in caught:
        message = str(warning.message).replace("\n", " ")
        print(f"irtlib: warning: {warning.category.__name__}: {message}", file=sys.stderr)
  if failure:
    print(failure, file=sys.stderr)
    return 1
  return 0


def _parser() -> argparse.ArgumentParser:
  """Return the parser of the command line, each command's function its ``run`` default."""
  parser = argparse.ArgumentParser(
    prog="irtlib", description="Item response theory on files: calibrate, score and check fit (irtlib.cli)."
  )
  parser.add_argument("--version", action="version", version=f"irtlib {version('irtlib')}")
  commands = parser.add_subparsers(title="commands", required=True, metavar="COMMAND")
  _add_calibrate(commands.add_parser("calibrate", help="calibrate items from a response file"))
  _add_score(commands.add_parser("score", help="estimate each examinee's ability on a bank"))
  _add_fit(commands.add_parser("fit", help="check the fit of items or examinees"))
  _add_compare(
    commands.add_parser(
      "compare",
      help="compare calibrations of the same responses",
      description="AIC and BIC of each calibration, and the likelihood-ratio test of each against the next.",
      **_SUPPRESS,
    )
  )
  _add_classical(commands.add_parser("classical", help="the classical item statistics of a response file"))
  _add_generate(commands.add_parser("generate", help="draw a random bank (ItemBank.generate)", **_SUPPRESS))
  _add_draw(commands.add_parser("draw", help="draw responses to a bank (irtlib.drawing.draw_responses)", **_SUPPRESS))
  return parser


def _method(
  commands: Any,  # noqa: ANN401 - argparse's subparsers action is a private type
  name: str,
  target: str,
  run: Callable[[argparse.Namespace], None],
) -> argparse.ArgumentParser:
  """Return the parser of one method's command, calling ``run``, whose options are ``target``'s keyword arguments."""
  description = f"Calls {target}; the options other than the files are its keyword arguments."
  parser = commands.add_parser(name, help=f"by {target}", description=description, **_SUPPRESS)
  parser.set_defaults(run=run)
  return parser


def _add_calibrate(parser: argparse.ArgumentParser) -> None:
  """Add the commands that calibrate, one per calibrator."""
  methods = parser.add_subparsers(title="methods", required=True, metavar="METHOD")
  mml = _method(methods, "mml", "irtlib.mml.MMLCalibrator", _calibrate(MMLCalibrator))
  _model(mml)
  mml.add_argument("--fixed-slope", type=float, help="a slope every item keeps")
  _priors(mml)
  _stopping(mml)
  mml.add_argument("--acceleration", choices=("squarem", "none"), help="the extrapolation between EM cycles")
  mml.add_argument("--start", metavar="BANK", help="a bank whose parameters start the calibration")
  cml = _method(methods, "cml", "irtlib.cml.CMLCalibrator", _calibrate(CMLCalibrator))
  _stopping(cml)
  jml = _method(methods, "jml", "irtlib.jml.JMLCalibrator", _calibrate(JMLCalibrator))
  _model(jml, ("1PL", "2PL"))
  jml.add_argument("--correct", action=argparse.BooleanOptionalAction, help="correct the estimates' bias")
  jml.add_argument("--correct-errors", action="store_true", help="scale the standard errors by the correction")
  _stopping(jml)
  jml.add_argument("--abilities-out", metavar="ABILITIES", help="write the abilities estimated with the items")
  mcmc = _method(methods, "mcmc", "irtlib.mcmc.MCMCCalibrator", _calibrate(MCMCCalibrator))
  _model(mcmc, ("1PL", "2PL", "3PL"))
  _priors(mcmc)
  mcmc.add_argument("--fixed-slope", type=float, help="a slope every item keeps")
  mcmc.add_argument("--chains", type=int, help="the number of chains")
  mcmc.add_argument("--iterations", type=int, help="the iterations of each chain, burn-in included")
  mcmc.add_argument("--burn-in", type=int, help="the iterations of each chain before the first draw kept")
  for field in _PROPOSALS:
    mcmc.add_argument(f"--{field}-proposal", type=float, metavar="SPREAD", help=f"the spread of {field} steps")
  mcmc.add_argument("--max-scale-reduction", type=float, help="the potential scale reduction convergence needs")
  _seed(mcmc)
  for method in (mml, cml, jml, mcmc):
    method.add_argument("responses", metavar="RESPONSES", help="the response file (irtlib.files.read_responses)")
    method.add_argument("--out", metavar="CALIBRATION", help="write the calibration (irtlib.files.write_calibration)")
    method.add_argument("--bank-out", metavar="BANK", help="write the calibrated bank, under the file's item names")
    _scaling(method)


def _add_score(parser: argparse.ArgumentParser) -> None:
  """Add the commands that estimate abilities, one per estimator."""
  estimators = parser.add_subparsers(title="estimators", required=True, metavar="ESTIMATOR")
  eap = _method(estimators, "eap", "irtlib.ability.expected_a_posteriori", _score(expected_a_posteriori))
  _prior(eap)
  map_ = _method(estimators, "map", "irtlib.ability.maximum_a_posteriori", _score(maximum_a_posteriori))
  _prior(map_)
  _bounds(map_)
  map_.add_argument("--se", choices=tuple(Information), help="the information the standard errors come from")
  ml = _method(estimators, "ml", "irtlib.ability.maximum_likelihood", _score(maximum_likelihood))
  _bounds(ml)
  ml.add_argument("--se", choices=tuple(Information), help="the information the standard errors come from")
  wle = _method(estimators, "wle", "irtlib.ability.weighted_likelihood", _score(weighted_likelihood))
  _bounds(wle)
  wle.add_argument("--se", choices=tuple(WleStandardError), help="the standard errors' formula")
  for estimator in (eap, map_, ml, wle):
    estimator.add_argument("responses", metavar="RESPONSES", help="the response file")
    estimator.add_argument("--out", metavar="ABILITIES", help="write the estimates (irtlib.files.write_abilities)")
  number_correct = _method(estimators, "number-correct", "irtlib.ability.number_correct_eap", _score_number_correct)
  _prior(number_correct)
  for estimator in (eap, map_, ml, wle, number_correct):
    estimator.add_argument("--bank", required=True, help="the bank's file (ItemBank.from_csv)")
    _scaling(estimator)


def _add_fit(parser: argparse.ArgumentParser) -> None:
  """Add the commands that check fit, one per statistic."""
  statistics = parser.add_subparsers(title="statistics", required=True, metavar="STATISTIC")
  sx2 = _method(statistics, "s-x2", "irtlib.fit.s_x2", _fit_items)
  sx2.add_argument("--min-expected", type=float, help="the expected count below which score groups are collapsed")
  squares = _method(statistics, "mean-squares", "irtlib.fit.mean_squares", _fit_items)
  squares.add_argument("--abilities", help="an abilities file whose estimates the mean squares are evaluated at")
  for statistic, name in ((sx2, "s_x2"), (squares, "mean_squares")):
    statistic.set_defaults(statistic=name)
    statistic.add_argument("--calibration", required=True, help="the calibration's file")
  persons = _method(statistics, "persons", "irtlib.fit.person_mean_squares", _fit_persons)
  persons.add_argument("--bank", required=True, help="the bank's file")
  persons.add_argument("--abilities", required=True, help="the abilities file of the same examinees")
  _scaling(persons)
  for statistic in (sx2, squares, persons):
    statistic.add_argument("responses", metavar="RESPONSES", help="the response file")


def _add_compare(parser: argparse.ArgumentParser) -> None:
  """Add the command that compares calibrations."""
  parser.set_defaults(run=_compare)
  parser.add_argument("calibrations", nargs="+", metavar="CALIBRATION", help="the calibrations' files, simplest first")
  parser.add_argument("--responses", required=True, help="the response file the calibrations were made from")
  parser.add_argument("--g2", action="store_true", help="also each calibration's G-squared test")


def _add_classical(parser: argparse.ArgumentParser) -> None:
  """Add the command that computes the classical item statistics."""
  parser.set_defaults(run=_classical)
  parser.add_argument("responses", metavar="RESPONSES", help="the response file")


def _add_generate(parser: argparse.ArgumentParser) -> None:
  """Add the command that draws a random bank."""
  parser.set_defaults(run=_generate)
  parser.add_argument("n_items", type=int, metavar="N_ITEMS", help="the number of items")
  _model(parser)
  parser.add_argument("--corr", type=float, help="the correlation of the discriminations and the difficulties")
  _seed(parser)
  parser.add_argument("--out", required=True, metavar="BANK", help="the bank's file to write")
  _scaling(parser)


def _add_draw(parser: argparse.ArgumentParser) -> None:
  """Add the command that draws responses to a bank."""
  parser.set_defaults(run=_draw)
  parser.add_argument("--bank", required=True, help="the bank's file")
  abilities = parser.add_mutually_exclusive_group(required=True)
  abilities.add_argument("--examinees", type=int, help="the number of examinees, their abilities standard normal")
  abilities.add_argument("--abilities", help="an abilities file whose estimates are the examinees' abilities")
  _seed(parser)
  parser.add_argument("--out", required=True, metavar="RESPONSES", help="the response file to write")
  _scaling(parser)


def _model(parser: argparse.ArgumentParser, models: Sequence[str] = _MODELS) -> None:
  """Add the ``--model`` option."""
  parser.add_argument("--model", choices=models, help="the logistic model")


def _priors(parser: argparse.ArgumentParser) -> None:
  """Add one option per field of :py:class:`~irtlib.mml.Priors`."""
  for field, scale in _PRIORS.items():
    parser.add_argument(
      f"--{field}-prior", type=float, nargs=2, metavar=("MEAN", "SD"), help=f"a normal prior on {scale}"
    )


def _stopping(parser: argparse.ArgumentParser) -> None:
  """Add the options of a calibrator's stopping rule."""
  parser.add_argument("--tolerance", type=float, help="the largest change of a parameter that stops the cycles")
  parser.add_argument("--max-cycles", type=int, help="the most cycles before stopping unconverged")


def _prior(parser: argparse.ArgumentParser) -> None:
  """Add the ``--prior`` option of an estimator's ability prior."""
  parser.add_argument(
    "--prior", nargs=3, metavar=("KIND", "A", "B"), help="normal MEAN SD, or uniform LOW HIGH: the ability prior"
  )


def _bounds(parser: argparse.ArgumentParser) -> None:
  """Add the options of an estimator's search."""
  parser.add_argument("--bounds", type=float, nargs=2, metavar=("LOW", "HIGH"), help="the range of the search")
  parser.add_argument("--tol", type=float, help="the tolerance of the search")


def _seed(parser: argparse.ArgumentParser) -> None:
  """Add the ``--seed`` option of the random draws."""
  parser.add_argument("--seed", type=int, help="the seed of the random draws; fresh entropy without one")


def _scaling(parser: argparse.ArgumentParser) -> None:
  """Add the ``-D`` option of a bank's file."""
  parser.add_argument("-D", type=float, help="the scaling constant of the model the bank's file is written for")


def _given(arguments: argparse.Namespace, *names: str) -> dict[str, Any]:
  """Return the options among ``names`` that the command line gives, by their keyword argument's name."""
  return {name: getattr(arguments, name) for name in names if hasattr(arguments, name)}


def _scale(arguments: argparse.Namespace) -> dict[str, float]:
  """Return the scaling constant of the command's bank files, when given, as the keyword ``D``."""
  return _given(arguments, "D")


def _calibrate(calibrator: type[Any]) -> Callable[[argparse.Namespace], None]:
  """Return the command that calibrates with ``calibrator``, built from the options given."""

  def run(arguments: argparse.Namespace) -> None:
    """Calibrate the response file, print the calibration, and write the files asked for."""
    responses, names, examinees = read_responses(arguments.responses)
    settings = _given(
      arguments,
      "model",
      "fixed_slope",
      "tolerance",
      "max_cycles",
      "acceleration",
      "correct",
      "correct_errors",
      "chains",
      "iterations",
      "burn_in",
      "max_scale_reduction",
    )
    priors = {field: tuple(value) for field, value in _given(arguments, *(f"{f}_prior" for f in _PRIORS)).items()}
    if priors or calibrator is MCMCCalibrator:
      settings["priors"] = Priors(**{field.removesuffix("_prior"): value for field, value in priors.items()})
    proposals = _given(arguments, *(f"{field}_proposal" for field in _PROPOSALS))
    if proposals:
      settings["proposals"] = Proposals(**{
        field.removesuffix("_proposal"): value for field, value in proposals.items()
      })
    extra: dict[str, Any] = {"rng": arguments.seed} if "seed" in arguments else {}
    if "start" in arguments:
      extra["start"] = ItemBank.from_csv(arguments.start, **_scale(arguments))
    calibration = calibrator(**settings).calibrate(responses, **extra)
    print(calibration)
    if "out" in arguments:
      write_calibration(arguments.out, calibration)
    if "bank_out" in arguments:
      _named_bank(calibration, names).to_csv(arguments.bank_out, **_scale(arguments))
    if "abilities_out" in arguments and calibration.abilities is not None:
      write_abilities(arguments.abilities_out, calibration.abilities, examinees)

  return run


def _named_bank(calibration: Calibration, names: tuple[str, ...]) -> ItemBank:
  """Return a calibration's bank under the response file's item names, each found through its generated name."""
  if calibration.items is None:
    msg = "no item's estimates are valid in a bank, so there is no bank to write"
    raise ValueError(msg)
  column = {name: position for position, name in enumerate(_generated_names(len(names)))}
  return ItemBank(calibration.items.items, names=[names[column[name]] for name in calibration.items.names])


def _log_prior(arguments: argparse.Namespace) -> LogPrior | None:
  """Return the ability prior the ``--prior`` option gives, or None, the estimators' default, without it."""
  if "prior" not in arguments:
    return None
  kind, first, second = arguments.prior
  match kind:
    case "normal":
      return normal_log_prior(float(first), float(second))
    case "uniform":
      return uniform_log_prior(float(first), float(second))
    case _:
      msg = f"the prior is normal MEAN SD or uniform LOW HIGH, not {kind!r}"
      raise ValueError(msg)


def _score(estimator: Callable[..., AbilityEstimates]) -> Callable[[argparse.Namespace], None]:
  """Return the command that estimates abilities with ``estimator``, built from the options given."""

  def run(arguments: argparse.Namespace) -> None:
    """Estimate each examinee's ability, print the estimates, and write them when asked."""
    responses, _, examinees = read_responses(arguments.responses)
    bank = ItemBank.from_csv(arguments.bank, **_scale(arguments))
    settings = _given(arguments, "tol", "se")
    if "prior" in arguments:
      settings["log_prior"] = _log_prior(arguments)
    if "bounds" in arguments:
      settings["bounds"] = tuple(arguments.bounds)
    abilities = estimator(responses, bank.items, **settings)
    print(abilities)
    if "out" in arguments:
      write_abilities(arguments.out, abilities, examinees)

  return run


def _score_number_correct(arguments: argparse.Namespace) -> None:
  """Print the estimate of each number correct on a bank."""
  bank = ItemBank.from_csv(arguments.bank, **_scale(arguments))
  print(number_correct_eap(bank.items, log_prior=_log_prior(arguments)))


def _fit_items(arguments: argparse.Namespace) -> None:
  """Print S-X² or the mean squares of each item of a calibration."""
  responses, _, examinees = read_responses(arguments.responses)
  calibration = read_calibration(arguments.calibration)
  if arguments.statistic == "s_x2":
    print(s_x2(calibration, responses, **_given(arguments, "min_expected")))
    return
  settings = {}
  if "abilities" in arguments:
    abilities, names = read_abilities(arguments.abilities)
    _check_examinees(examinees, names)
    settings["theta"] = abilities.theta
  print(mean_squares(calibration, responses, **settings))


def _fit_persons(arguments: argparse.Namespace) -> None:
  """Print the mean squares of each examinee, after checking that both files list the examinees alike."""
  responses, _, examinees = read_responses(arguments.responses)
  abilities, names = read_abilities(arguments.abilities)
  _check_examinees(examinees, names)
  bank = ItemBank.from_csv(arguments.bank, **_scale(arguments))
  print(person_mean_squares(responses, bank.items, abilities.theta))


def _check_examinees(examinees: tuple[str, ...] | None, names: tuple[str, ...] | None) -> None:
  """Check that a response file and an abilities file that both name their examinees list the same ones in order.

  Raises
  ------
  ValueError
      If they list different numbers of examinees, or a row names another examinee in each.
  """
  if examinees is None or names is None or examinees == names:
    return
  if len(examinees) != len(names):
    msg = f"the response file lists {len(examinees)} examinees, and the abilities file {len(names)}"
    raise ValueError(msg)
  row = next(row for row, (first, second) in enumerate(zip(examinees, names, strict=True)) if first != second)
  msg = (
    f"the response file and the abilities file list different examinees: row {row} is {examinees[row]!r} in one "
    f"and {names[row]!r} in the other"
  )
  raise ValueError(msg)


def _compare(arguments: argparse.Namespace) -> None:
  """Print each calibration's AIC and BIC, and the likelihood-ratio test of each against the next."""
  responses, _, _ = read_responses(arguments.responses)
  calibrations = [read_calibration(path) for path in arguments.calibrations]
  columns = [
    Column("calibration", list(arguments.calibrations)),
    Column("n_parameters", numpy.array([calibration.n_parameters for calibration in calibrations])),
    Column("log_likelihood", numpy.array([calibration.log_likelihood for calibration in calibrations]), ".2f"),
    Column("aic", numpy.array([aic(calibration) for calibration in calibrations]), ".2f"),
    Column("bic", numpy.array([bic(calibration, responses.shape[0]) for calibration in calibrations]), ".2f"),
  ]
  if "g2" in arguments:
    tests = [g2(calibration, responses) for calibration in calibrations]
    columns += _test_columns(tests, "g2")
  lines = table(columns, len(calibrations))
  tested: list[tuple[int, ChiSquareTest]] = []
  untested: list[str] = []
  for row, (restricted, general) in enumerate(itertools.pairwise(calibrations)):
    try:
      tested.append((row, likelihood_ratio(restricted, general)))
    except ValueError as error:
      untested.append(f"  {row} against {row + 1} not tested: {error}")
  if tested:
    pairs = [
      Column("restricted", numpy.array([row for row, _ in tested])),
      Column("general", numpy.array([row + 1 for row, _ in tested])),
      *_test_columns([test for _, test in tested], ""),
    ]
    lines += ["", "  likelihood_ratio of each calibration against the next", *table(pairs, len(tested))]
  if untested:
    lines += ["", *untested]
  title = f"Comparison of {counted(len(calibrations), 'calibration')} of {counted(responses.shape[0], 'examinee')}"
  print(summary(title, rows=lines))


def _test_columns(tests: Sequence[Any], prefix: str) -> list[Column]:
  """Return the columns of chi-square tests: their statistics, degrees of freedom and p-values."""
  label = f"{prefix}_" if prefix else ""
  return [
    Column(f"{label}statistic", numpy.array([test.statistic for test in tests]), ".2f"),
    Column(f"{label}df", numpy.array([test.df for test in tests])),
    Column(f"{label}p_value", numpy.array([test.p_value for test in tests])),
  ]


def _classical(arguments: argparse.Namespace) -> None:
  """Print each item's proportion correct and item-rest correlation."""
  responses, names, _ = read_responses(arguments.responses)
  columns = [
    Column("name", names),
    Column("proportion_correct", proportion_correct(responses)),
    Column("item_rest_correlation", item_rest_correlation(responses)),
  ]
  print(summary(f"Classical item statistics of {counted(len(names), 'item')}", rows=table(columns, len(names))))


def _generate(arguments: argparse.Namespace) -> None:
  """Draw a random bank, write it, and print it."""
  settings = _given(arguments, "model", "corr") | ({"rng": arguments.seed} if "seed" in arguments else {})
  bank = ItemBank.generate(arguments.n_items, **settings)
  bank.to_csv(arguments.out, **_scale(arguments))
  print(bank)


def _draw(arguments: argparse.Namespace) -> None:
  """Draw responses to a bank, from abilities read or drawn from the standard normal, and write them."""
  bank = ItemBank.from_csv(arguments.bank, **_scale(arguments))
  rng = numpy.random.default_rng(arguments.seed if "seed" in arguments else None)
  examinees = None
  if "abilities" in arguments:
    abilities, examinees = read_abilities(arguments.abilities)
    theta = abilities.theta
  else:
    theta = rng.normal(size=arguments.examinees)
  write_responses(arguments.out, draw_responses(theta, bank.items, rng=rng), bank.names, examinees)
  print(f"responses of {counted(theta.size, 'examinee')} to {counted(bank.n_items, 'item')}: {arguments.out}")
