"""Tests of the irtlib command: each command against the API call it mirrors, its files, its output and exit status.

The reference for each command is the API call it mirrors, with the same arguments, which the API's own tests check
against mirt, published values and closed forms; the command's part is passing the arguments and the files through.
"""

from __future__ import annotations

import dataclasses
import inspect
import subprocess
import sys
import warnings
from typing import TYPE_CHECKING

import numpy as np
import pytest

from irtlib import ItemBank
from irtlib.ability import (
  expected_a_posteriori,
  maximum_a_posteriori,
  maximum_likelihood,
  number_correct_eap,
  weighted_likelihood,
)
from irtlib.classical import item_rest_correlation, proportion_correct
from irtlib.cli import main
from irtlib.cml import CMLCalibrator
from irtlib.comparison import aic, bic, g2, likelihood_ratio
from irtlib.drawing import draw_responses
from irtlib.files import read_abilities, read_calibration, read_responses, write_abilities, write_responses
from irtlib.fit import mean_squares, person_mean_squares, s_x2
from irtlib.jml import JMLCalibrator
from irtlib.mcmc import MCMCCalibrator, Proposals
from irtlib.mml import MMLCalibrator, Priors
from irtlib.quadrature import normal_log_prior, uniform_log_prior

if TYPE_CHECKING:
  from collections.abc import Callable
  from pathlib import Path

  from irtlib.ability import AbilityEstimates
  from irtlib.calibration import Calibration

_BANK = ItemBank.generate(6, model="2PL", rng=11)
_RESPONSES = draw_responses(np.random.default_rng(12).normal(size=400), _BANK.items, rng=13)
_ITEMS = [f"Q{item}" for item in range(1, 7)]
_EXAMINEES = [f"S{examinee:03d}" for examinee in range(400)]


def _files(tmp_path: Path) -> Path:
  """Write the test's responses, with item and examinee names, and its bank; return their folder."""
  write_responses(tmp_path / "responses.csv", _RESPONSES, _ITEMS, _EXAMINEES)
  _BANK.to_csv(tmp_path / "bank.csv")
  return tmp_path


def _run(capsys: pytest.CaptureFixture[str], *argv: str | Path) -> str:
  """Run the command, check that it exits with status 0, and return what it printed on standard output."""
  return _both(capsys, *argv)[0]


def _both(capsys: pytest.CaptureFixture[str], *argv: str | Path) -> tuple[str, str]:
  """Run the command, check that it exits with status 0, and return what it printed on standard output and error."""
  assert main([str(argument) for argument in argv]) == 0
  captured = capsys.readouterr()
  return captured.out, captured.err


def _quiet[T](call: Callable[[], T]) -> T:
  """Return a call's result with its warnings silenced, as the command prints them instead."""
  with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    return call()


_CALIBRATIONS = [
  pytest.param(
    ["mml", "--model", "3PL", "--guessing-prior", "-1.4", "0.5", "--max-cycles", "300", "--acceleration", "none"],
    lambda responses: MMLCalibrator(
      "3PL", priors=Priors(guessing=(-1.4, 0.5)), max_cycles=300, acceleration="none"
    ).calibrate(responses),
    id="mml",
  ),
  pytest.param(
    ["cml", "--tolerance", "1e-4"], lambda responses: CMLCalibrator(tolerance=1e-4).calibrate(responses), id="cml"
  ),
  pytest.param(
    ["jml", "--model", "1PL", "--no-correct"],
    lambda responses: JMLCalibrator("1PL", correct=False).calibrate(responses),
    id="jml",
  ),
  pytest.param(
    [
      "mcmc",
      "--slope-prior",
      "0",
      "0.5",
      "--intercept-prior",
      "0",
      "2",
      "--chains",
      "2",
      "--iterations",
      "40",
      "--ability-proposal",
      "0.5",
      "--seed",
      "3",
    ],
    lambda responses: MCMCCalibrator(
      "2PL",
      priors=Priors(slope=(0.0, 0.5), intercept=(0.0, 2.0)),
      chains=2,
      iterations=40,
      proposals=Proposals(ability=0.5),
    ).calibrate(responses, rng=3),
    id="mcmc",
  ),
]


@pytest.mark.parametrize(("argv", "call"), _CALIBRATIONS)
def test_each_calibration_command_gives_the_calibration_of_the_call_it_mirrors(
  tmp_path: Path, capsys: pytest.CaptureFixture[str], argv: list[str], call: Callable[[np.ndarray], Calibration]
) -> None:
  """Each calibration command prints and writes the calibration of its calibrator, built from the options given.

  An option dropped, misnamed or given another default would give another calibration.
  """
  folder = _files(tmp_path)
  printed = _run(capsys, "calibrate", *argv, folder / "responses.csv", "--out", folder / "out.npz")
  expected = _quiet(lambda: call(_RESPONSES))
  assert printed == f"{expected}\n"
  np.testing.assert_array_equal(read_calibration(folder / "out.npz").estimates, expected.estimates)


_SCORES = [
  pytest.param(
    ["eap", "--prior", "normal", "0.5", "2"],
    lambda: expected_a_posteriori(_RESPONSES, _BANK.items, log_prior=normal_log_prior(0.5, 2.0)),
    id="eap",
  ),
  pytest.param(
    ["map", "--prior", "uniform", "-3", "3", "--bounds", "-3", "3", "--tol", "1e-8"],
    lambda: maximum_a_posteriori(
      _RESPONSES, _BANK.items, log_prior=uniform_log_prior(-3.0, 3.0), bounds=(-3.0, 3.0), tol=1e-8
    ),
    id="map",
  ),
  pytest.param(
    ["ml", "--bounds", "-4", "4"], lambda: maximum_likelihood(_RESPONSES, _BANK.items, bounds=(-4.0, 4.0)), id="ml"
  ),
  pytest.param(
    ["wle", "--se", "sandwich"], lambda: weighted_likelihood(_RESPONSES, _BANK.items, se="sandwich"), id="wle"
  ),
]


@pytest.mark.parametrize(("argv", "call"), _SCORES)
def test_each_score_command_gives_the_estimates_of_the_call_it_mirrors(
  tmp_path: Path, capsys: pytest.CaptureFixture[str], argv: list[str], call: Callable[[], AbilityEstimates]
) -> None:
  """Each score command prints the estimates of its estimator, and writes them under the examinees' names.

  An option dropped, a prior misread, or the bank's items misread would give other estimates.
  """
  folder = _files(tmp_path)
  printed = _run(
    capsys, "score", *argv, folder / "responses.csv", "--bank", folder / "bank.csv", "--out", folder / "a.csv"
  )
  expected = _quiet(call)
  assert printed == f"{expected}\n"
  abilities, names = read_abilities(folder / "a.csv")
  np.testing.assert_array_equal(abilities.theta, expected.theta)
  assert names == tuple(_EXAMINEES)


def test_the_number_correct_command_gives_the_estimates_of_number_correct_eap(
  tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
  """The number-correct command prints number_correct_eap's estimates on the bank, with the prior given.

  This catches the prior dropped, as it is the only option the command passes on.
  """
  folder = _files(tmp_path)
  printed = _run(capsys, "score", "number-correct", "--bank", folder / "bank.csv", "--prior", "normal", "0", "2")
  assert printed == f"{number_correct_eap(_BANK.items, log_prior=normal_log_prior(0.0, 2.0))}\n"


def test_the_fit_commands_give_the_statistics_of_the_calls_they_mirror(
  tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
  """The fit commands print S-X² and the item and person mean squares of the calls they mirror, with their options.

  A calibration, abilities file or option read wrongly would give other statistics.
  """
  folder = _files(tmp_path)
  rasch = MMLCalibrator("1PL").calibrate(_RESPONSES)
  _run(capsys, "calibrate", "mml", folder / "responses.csv", "--model", "1PL", "--out", folder / "rasch.npz")
  _run(capsys, "score", "eap", folder / "responses.csv", "--bank", folder / "bank.csv", "--out", folder / "a.csv")
  abilities = expected_a_posteriori(_RESPONSES, _BANK.items)
  sx2 = _run(
    capsys, "fit", "s-x2", folder / "responses.csv", "--calibration", folder / "rasch.npz", "--min-expected", "2"
  )
  assert sx2 == f"{s_x2(rasch, _RESPONSES, min_expected=2.0)}\n"
  items = _run(
    capsys,
    "fit",
    "mean-squares",
    folder / "responses.csv",
    "--calibration",
    folder / "rasch.npz",
    "--abilities",
    folder / "a.csv",
  )
  assert items == f"{mean_squares(rasch, _RESPONSES, theta=abilities.theta)}\n"
  persons = _run(
    capsys, "fit", "persons", folder / "responses.csv", "--bank", folder / "bank.csv", "--abilities", folder / "a.csv"
  )
  assert persons == f"{person_mean_squares(_RESPONSES, _BANK.items, abilities.theta)}\n"


def test_the_compare_command_prints_each_calibrations_criteria_and_the_likelihood_ratio(
  tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
  """Compare prints each calibration's parameters, log-likelihood, AIC and BIC, and the likelihood-ratio test.

  BIC takes the number of examinees from the response file, so a wrong count would show in it.
  """
  folder = _files(tmp_path)
  _run(capsys, "calibrate", "mml", folder / "responses.csv", "--model", "1PL", "--out", folder / "1pl.npz")
  _run(capsys, "calibrate", "mml", folder / "responses.csv", "--out", folder / "2pl.npz")
  lines = _run(capsys, "compare", folder / "1pl.npz", folder / "2pl.npz", "--responses", folder / "responses.csv")
  restricted, general = MMLCalibrator("1PL").calibrate(_RESPONSES), MMLCalibrator().calibrate(_RESPONSES)
  rows = [line.split() for line in lines.splitlines()]
  for row, (name, calibration) in enumerate((("1pl.npz", restricted), ("2pl.npz", general)), start=2):
    assert rows[row] == [
      str(row - 2),
      str(folder / name),
      str(calibration.n_parameters),
      f"{calibration.log_likelihood:.2f}",
      f"{aic(calibration):.2f}",
      f"{bic(calibration, 400):.2f}",
    ]
  test = likelihood_ratio(restricted, general)
  assert rows[-1] == ["0", "0", "1", f"{test.statistic:.2f}", str(test.df), f"{test.p_value:.3f}"]


def test_the_classical_command_prints_each_items_statistics_by_name(
  tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
  """The classical command prints each item's proportion correct and item-rest correlation, under its name.

  This catches the two statistics swapped, or an item's row printed under another's name.
  """
  folder = _files(tmp_path)
  rows = [line.split() for line in _run(capsys, "classical", folder / "responses.csv").splitlines()[2:]]
  proportions, correlations = proportion_correct(_RESPONSES), item_rest_correlation(_RESPONSES)
  assert rows == [
    [str(item), name, f"{proportions[item]:.3f}", f"{correlations[item]:.3f}"] for item, name in enumerate(_ITEMS)
  ]


def test_generate_and_draw_give_the_bank_and_responses_of_the_api_with_the_same_seeds(
  tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
  """Generate writes ItemBank.generate's bank, and draw writes draw_responses' responses, at the same seeds and D.

  Draw draws the abilities from the standard normal with the generator it then draws the responses with, so a
  generator seeded twice, or a scaling constant applied once only, would give other files.
  """
  _run(
    capsys,
    "generate",
    "8",
    "--model",
    "3PL",
    "--corr",
    "0.3",
    "--seed",
    "4",
    "--out",
    tmp_path / "bank.csv",
    "-D",
    "1.7",
  )
  bank = ItemBank.generate(8, model="3PL", corr=0.3, rng=4)
  assert ItemBank.from_csv(tmp_path / "bank.csv", D=1.7) == bank
  _run(
    capsys,
    "draw",
    "--bank",
    tmp_path / "bank.csv",
    "-D",
    "1.7",
    "--examinees",
    "50",
    "--seed",
    "5",
    "--out",
    tmp_path / "r.csv",
  )
  rng = np.random.default_rng(5)
  expected = draw_responses(rng.normal(size=50), bank.items, rng=rng)
  responses, names, examinees = read_responses(tmp_path / "r.csv")
  np.testing.assert_array_equal(responses, expected)
  assert (names, examinees) == (bank.names, None)


def test_draw_takes_the_abilities_and_names_of_an_abilities_file(
  tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
  """Draw from an abilities file uses its estimates as the abilities, and its names as the examinees'.

  A response file whose examinees lost their names could not be matched with the abilities that drew them.
  """
  folder = _files(tmp_path)
  abilities = expected_a_posteriori(_RESPONSES[:5], _BANK.items)
  write_abilities(folder / "a.csv", abilities, _EXAMINEES[:5])
  _run(
    capsys,
    "draw",
    "--bank",
    folder / "bank.csv",
    "--abilities",
    folder / "a.csv",
    "--seed",
    "6",
    "--out",
    folder / "r.csv",
  )
  responses, _, examinees = read_responses(folder / "r.csv")
  np.testing.assert_array_equal(responses, draw_responses(abilities.theta, _BANK.items, rng=6))
  assert examinees == tuple(_EXAMINEES[:5])


# How a call's keyword argument becomes options: a settings object one per field, and three renamed
_OPTIONS_OF = {
  "priors": [f"--{field.name}-prior" for field in dataclasses.fields(Priors)],
  "proposals": [f"--{field.name}-proposal" for field in dataclasses.fields(Proposals)],
  "rng": ["--seed"],
  "log_prior": ["--prior"],
  "theta": ["--abilities"],
}
# The keyword arguments that take Python objects, which no option expresses (ADR-0019)
_LEFT_OUT = {"grid", "grid_prior", "fallback"}


def _expected_options(*calls: Callable[..., object]) -> list[str]:
  """Return the options of every keyword argument with a default of the calls, by the rules above."""
  names = [
    parameter.name
    for call in calls
    for parameter in inspect.signature(call).parameters.values()
    if parameter.default is not inspect.Parameter.empty and parameter.name not in _LEFT_OUT
  ]
  return [option for name in names for option in _OPTIONS_OF.get(name, [f"--{name.replace('_', '-')}"])]


@pytest.mark.parametrize(
  ("command", "calls"),
  [
    pytest.param(["calibrate", "mml"], [MMLCalibrator, MMLCalibrator.calibrate], id="mml"),
    pytest.param(["calibrate", "cml"], [CMLCalibrator, CMLCalibrator.calibrate], id="cml"),
    pytest.param(["calibrate", "jml"], [JMLCalibrator, JMLCalibrator.calibrate], id="jml"),
    pytest.param(["calibrate", "mcmc"], [MCMCCalibrator, MCMCCalibrator.calibrate], id="mcmc"),
    pytest.param(["score", "eap"], [expected_a_posteriori], id="eap"),
    pytest.param(["score", "map"], [maximum_a_posteriori], id="map"),
    pytest.param(["score", "ml"], [maximum_likelihood], id="ml"),
    pytest.param(["score", "wle"], [weighted_likelihood], id="wle"),
    pytest.param(["score", "number-correct"], [number_correct_eap], id="number-correct"),
    pytest.param(["fit", "s-x2"], [s_x2], id="s-x2"),
    pytest.param(["fit", "mean-squares"], [mean_squares], id="mean-squares"),
    pytest.param(["generate"], [ItemBank.generate], id="generate"),
  ],
)
def test_each_keyword_argument_of_a_mirrored_call_has_an_option(
  capsys: pytest.CaptureFixture[str], command: list[str], calls: list[Callable[..., object]]
) -> None:
  """Each command's help lists an option for every keyword argument of its call, read from the call's signature.

  The options follow the rules of ADR-0019: a settings object's fields for the priors and proposals, rng as --seed, a
  log prior as --prior, theta as --abilities, and the grids and maximum_likelihood's fallback left out. A keyword
  argument added to a call without its option, or an option renamed, would be missing from the help.
  """
  options = _expected_options(*calls)
  assert options
  with pytest.raises(SystemExit) as exit_:
    main([*command, "--help"])
  assert exit_.value.code == 0
  listed = capsys.readouterr().out
  assert [option for option in options if f"{option} " not in listed] == []


def test_a_calibration_that_did_not_converge_exits_with_status_0(
  tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
  """A calibration stopped after one cycle exits with status 0, and says first that it did not converge.

  It is a result, and a status of 1 would stop a pipeline that could still read it.
  """
  folder = _files(tmp_path)
  printed, error = _both(capsys, "calibrate", "mml", folder / "responses.csv", "--max-cycles", "1")
  assert printed.splitlines()[1] == "  converged       False"
  assert error.startswith("irtlib: warning: ConvergenceWarning: ")


def test_an_error_exits_with_status_1_and_its_message_without_a_traceback(
  tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
  """A response file holding a 2 exits with status 1, and prints irtlib's message on one line, without a traceback.

  A traceback would bury the message, and a status of 0 would let a pipeline go on.
  """
  (tmp_path / "responses.csv").write_text("q1,q2\n1,2\n", encoding="utf-8")
  assert main(["classical", str(tmp_path / "responses.csv")]) == 1
  error = capsys.readouterr().err
  assert error.startswith("irtlib: error: ")
  assert "line 2, column 'q2': '2' is not 0, 1" in error
  assert "Traceback" not in error


def test_a_mistake_in_the_command_line_exits_with_status_2(capsys: pytest.CaptureFixture[str]) -> None:
  """An unknown option exits with status 2 before the command runs.

  That is argparse's status for a usage error, which tells a caller to fix the command, not the data.
  """
  with pytest.raises(SystemExit) as exit_:
    main(["classical", "responses.csv", "--unknown"])
  assert exit_.value.code == 2
  assert "unrecognized arguments: --unknown" in capsys.readouterr().err


def test_the_written_bank_keeps_the_response_files_item_names_without_the_items_left_out(
  tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
  """A calibration that leaves out a miskeyed item writes the bank of the other items, each under its file's name.

  The calibration names its items by column, so a bank written under those names, or with the names in another order,
  would lose the file's names; a bank written without -D would read back with other discriminations; and the warning
  prints on one line.
  """
  responses = _RESPONSES.copy()
  responses[:, 1] = 1 - responses[:, 1]
  write_responses(tmp_path / "responses.csv", responses, _ITEMS)
  _, error = _both(
    capsys, "calibrate", "mml", tmp_path / "responses.csv", "--bank-out", tmp_path / "bank.csv", "-D", "1.7"
  )
  bank = ItemBank.from_csv(tmp_path / "bank.csv", D=1.7)
  assert bank.names == ("Q1", "Q3", "Q4", "Q5", "Q6")
  expected = _quiet(lambda: MMLCalibrator().calibrate(responses)).items
  assert expected is not None
  # written for D = 1.7 and read back with it, a discrimination comes back within two units in the last place
  np.testing.assert_allclose(bank.items, expected.items, rtol=1e-15)
  assert error.startswith("irtlib: warning: RuntimeWarning: the calibration's bank leaves out")
  assert error.count("\n") == 1


def test_person_fit_refuses_files_that_list_the_examinees_differently(
  tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
  """Person fit with a response file and an abilities file whose examinees are in another order exits with status 1.

  Matched by position, each examinee's responses would be checked against another examinee's ability.
  """
  folder = _files(tmp_path)
  abilities = expected_a_posteriori(_RESPONSES, _BANK.items)
  write_abilities(folder / "a.csv", abilities, [*_EXAMINEES[1:], _EXAMINEES[0]])
  argv = ["fit", "persons", folder / "responses.csv", "--bank", folder / "bank.csv", "--abilities", folder / "a.csv"]
  assert main([str(argument) for argument in argv]) == 1
  assert "row 0 is 'S000' in one and 'S001' in the other" in capsys.readouterr().err


def test_python_m_irtlib_runs_the_command() -> None:
  """python -m irtlib runs the command, as the irtlib script does.

  Without irtlib/__main__.py, python -m irtlib would fail.
  """
  run = subprocess.run([sys.executable, "-m", "irtlib", "--version"], capture_output=True, text=True, check=True)
  assert run.stdout.startswith("irtlib ")


def test_mml_starts_from_the_bank_given(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
  """calibrate mml --start begins the EM cycles at the bank's parameters, as the start argument of calibrate does.

  Ignored, the cycles would begin at the default starting values and record other log-likelihoods.
  """
  folder = _files(tmp_path)
  _run(capsys, "calibrate", "mml", folder / "responses.csv", "--start", folder / "bank.csv", "--out", folder / "c.npz")
  expected = MMLCalibrator().calibrate(_RESPONSES, start=_BANK)
  np.testing.assert_array_equal(read_calibration(folder / "c.npz").log_likelihoods, expected.log_likelihoods)


def test_jml_writes_the_abilities_it_estimates_under_the_examinees_names(
  tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
  """calibrate jml --abilities-out writes the abilities joint maximum likelihood estimates, under the file's names.

  They are the calibration's own, so a file of other abilities, or without names, would not match its examinees.
  """
  folder = _files(tmp_path)
  _run(capsys, "calibrate", "jml", folder / "responses.csv", "--model", "1PL", "--abilities-out", folder / "a.csv")
  expected = _quiet(lambda: JMLCalibrator("1PL").calibrate(_RESPONSES)).abilities
  assert expected is not None
  abilities, names = read_abilities(folder / "a.csv")
  np.testing.assert_array_equal(abilities.theta, expected.theta)
  assert names == tuple(_EXAMINEES)


def test_compare_with_g2_prints_each_calibrations_g2_test(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
  """compare --g2 adds each calibration's G-squared statistic, degrees of freedom and p-value to its row.

  This catches the test of one calibration printed on another's row.
  """
  folder = _files(tmp_path)
  _run(capsys, "calibrate", "mml", folder / "responses.csv", "--model", "1PL", "--out", folder / "1pl.npz")
  _run(capsys, "calibrate", "mml", folder / "responses.csv", "--out", folder / "2pl.npz")
  lines = _run(
    capsys, "compare", folder / "1pl.npz", folder / "2pl.npz", "--responses", folder / "responses.csv", "--g2"
  )
  rows = [line.split() for line in lines.splitlines()]
  for row, model in ((2, "1PL"), (3, "2PL")):
    test = g2(MMLCalibrator(model).calibrate(_RESPONSES), _RESPONSES)
    assert rows[row][-3:] == [f"{test.statistic:.2f}", str(test.df), f"{test.p_value:.3f}"]


def test_a_prior_of_another_kind_is_refused(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
  """An ability prior that is neither normal nor uniform exits with status 1, naming the kinds it takes.

  Read as one of them, a misspelled kind would score every examinee under a prior the user did not ask for.
  """
  folder = _files(tmp_path)
  argv = ["score", "eap", folder / "responses.csv", "--bank", folder / "bank.csv", "--prior", "beta", "1", "2"]
  assert main([str(argument) for argument in argv]) == 1
  assert "the prior is normal MEAN SD or uniform LOW HIGH, not 'beta'" in capsys.readouterr().err


def test_files_that_list_different_numbers_of_examinees_are_refused(
  tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
  """Person fit with an abilities file of fewer named examinees than the response file exits with status 1, saying so.

  Their names agree as far as the shorter list goes, so a check of the first row that differs finds none.
  """
  folder = _files(tmp_path)
  write_abilities(folder / "a.csv", expected_a_posteriori(_RESPONSES[:399], _BANK.items), _EXAMINEES[:399])
  argv = ["fit", "persons", folder / "responses.csv", "--bank", folder / "bank.csv", "--abilities", folder / "a.csv"]
  assert main([str(argument) for argument in argv]) == 1
  assert "the response file lists 400 examinees, and the abilities file 399" in capsys.readouterr().err


def test_item_mean_squares_refuse_abilities_of_examinees_in_another_order(
  tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
  """Item mean squares at an abilities file whose examinees are in another order exit with status 1.

  Matched by position, each examinee's responses would be weighed at another examinee's ability.
  """
  folder = _files(tmp_path)
  _run(capsys, "calibrate", "mml", folder / "responses.csv", "--model", "1PL", "--out", folder / "rasch.npz")
  write_abilities(folder / "a.csv", expected_a_posteriori(_RESPONSES, _BANK.items), [*_EXAMINEES[1:], _EXAMINEES[0]])
  argv = [
    "fit",
    "mean-squares",
    folder / "responses.csv",
    "--calibration",
    folder / "rasch.npz",
    "--abilities",
    folder / "a.csv",
  ]
  assert main([str(argument) for argument in argv]) == 1
  assert "row 0 is 'S000' in one and 'S001' in the other" in capsys.readouterr().err


@pytest.mark.parametrize("name", ["responses.csv.gz", "calibration.npz"])
def test_a_truncated_file_exits_with_status_1_without_a_traceback(
  tmp_path: Path, capsys: pytest.CaptureFixture[str], name: str
) -> None:
  """A truncated gzip-compressed response file or calibration file exits with status 1 and a message.

  gzip and NumPy raise their own errors for a truncated file, which would otherwise print a traceback.
  """
  folder = _files(tmp_path)
  write_responses(folder / "responses.csv.gz", _RESPONSES, _ITEMS)
  _run(capsys, "calibrate", "cml", folder / "responses.csv", "--out", folder / "calibration.npz")
  (folder / name).write_bytes((folder / name).read_bytes()[:100])
  argv = ["fit", "s-x2", folder / "responses.csv.gz", "--calibration", folder / "calibration.npz"]
  assert main([str(argument) for argument in argv]) == 1
  error = capsys.readouterr().err
  assert error.startswith("irtlib: error: ")
  assert "Traceback" not in error


def test_compare_prints_the_criteria_when_a_pair_is_not_nested(
  tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
  """Compare of calibrations with equal numbers of parameters prints their AIC and BIC, and says the pair is untested.

  A likelihood-ratio test needs nested models; failing the whole command for it would hide the criteria, which do not.
  """
  folder = _files(tmp_path)
  _run(capsys, "calibrate", "mml", folder / "responses.csv", "--out", folder / "a.npz")
  lines = _run(
    capsys, "compare", folder / "a.npz", folder / "a.npz", "--responses", folder / "responses.csv"
  ).splitlines()
  assert lines[-1].startswith("  0 against 1 not tested: the general model must have more parameters")
  assert len([line for line in lines if str(folder / "a.npz") in line]) == 2
