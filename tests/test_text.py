"""Tests of what every printed form shares: the one-line reprs, the table and its cut, and the attributes it names.

Expected texts are written by hand from the layout of ADR-0017: a table's columns are right-aligned to their widest
cell, two spaces apart, after an indent of two spaces.
"""

import dataclasses
import re
from dataclasses import fields

import numpy as np
import pytest

from irtlib import ItemBank
from irtlib._text import Column, table  # noqa: PLC2701 - the table every printed form shares
from irtlib.ability import AbilityEstimates, NumberCorrectEstimates
from irtlib.calibration import Calibration
from irtlib.fit import ItemFit, MeanSquares
from irtlib.mcmc import MCMCCalibration
from irtlib.quadrature import GridPrior, QuadratureGrid, normal_log_prior

_GRID = QuadratureGrid.uniform(5, -2.0, 2.0)
_ESTIMATES = np.array([[1.2, -0.5, 0.0, 1.0], [0.8, 0.25, 0.0, 1.0]])
_ABILITIES = AbilityEstimates(np.zeros(1), np.ones(1), np.zeros(1, dtype=int), np.zeros(1, dtype=bool), ((),))


def _calibration(likelihood: str = "marginal") -> Calibration:
  """Return a calibration of two 2PL items, with a grid when marginal and abilities when joint."""
  return Calibration(
    estimates=_ESTIMATES,
    items=ItemBank(_ESTIMATES),
    covariances=None,
    log_likelihood=-1.0,
    log_likelihoods=np.array([-2.0, -1.0]),
    likelihood=likelihood,  # ty: ignore[invalid-argument-type]
    n_parameters=4,
    item_parameters=np.full(2, 2),
    converged=True,
    change=0.0,
    grid=_GRID if likelihood == "marginal" else None,
    abilities=_ABILITIES if likelihood == "joint" else None,
  )


def _mcmc_calibration() -> MCMCCalibration:
  """Return a calibration of two 2PL items by two chains of three draws kept."""
  calibration = _calibration()
  return MCMCCalibration(
    **{field.name: getattr(calibration, field.name) for field in fields(Calibration)},
    draws=np.tile(_ESTIMATES, (2, 3, 1, 1)),
    burn_in=3,
    potential_scale_reduction=np.ones((2, 4)),
    ability_acceptance=np.full(2, 0.4),
    item_acceptance=np.full((2, 2), 0.3),
    slope_acceptance=None,
  )


_ITEM_FIT = ItemFit(
  statistic=np.array([3.5, np.nan]),
  df=np.array([2, 0]),
  p_value=np.array([0.1738, np.nan]),
  group_sizes=np.array([10]),
  observed=np.full((2, 1), 0.5),
  expected=np.full((2, 1), 0.5),
)
_MEAN_SQUARES = MeanSquares(np.ones(3), np.zeros(3), np.ones(3), np.zeros(3))
_NUMBER_CORRECT = NumberCorrectEstimates(np.array([-1.0, 0.0, 1.0]), np.full(3, 0.5), np.full(3, 1 / 3))

_REPRS = [
  (ItemBank(_ESTIMATES), "ItemBank(n_items=2, model=2PL)"),
  (
    _calibration(),
    "Calibration(likelihood=marginal, items=ItemBank(n_items=2, model=2PL), converged=True, cycles=2)",
  ),
  (
    _calibration("joint"),
    "Calibration(likelihood=joint, items=ItemBank(n_items=2, model=2PL), converged=True, cycles=2)",
  ),
  (
    _mcmc_calibration(),
    "MCMCCalibration(likelihood=marginal, items=ItemBank(n_items=2, model=2PL), converged=True, cycles=2)",
  ),
  (_ABILITIES, "AbilityEstimates(n_examinees=1)"),
  (_NUMBER_CORRECT, "NumberCorrectEstimates(n_items=2)"),
  (_ITEM_FIT, "ItemFit(n_items=2)"),
  (_MEAN_SQUARES, "MeanSquares(size=3)"),
  (_GRID, "QuadratureGrid(n_nodes=5, low=-2.0, high=2.0)"),
  (
    GridPrior(_GRID, normal_log_prior()),
    "GridPrior(grid=QuadratureGrid(n_nodes=5, low=-2.0, high=2.0), log_prior=normal_log_prior(mean=0.0, sd=1.0))",
  ),
]


@pytest.mark.parametrize(("result", "expected"), _REPRS, ids=lambda value: type(value).__name__)
def test_each_repr_is_one_line_of_identifying_values(result: object, expected: str) -> None:
  """Each type's repr is one line with its class and the values that identify it, a nested object's repr included.

  A repr that printed the arrays, as a dataclass's generated one does, would span many lines wherever the object is
  nested, listed or logged.
  """
  assert repr(result) == expected


@pytest.mark.parametrize(
  "result",
  [
    _calibration(),
    _calibration("joint"),
    dataclasses.replace(_calibration(), covariances=np.zeros((2, 4, 4))),
    _mcmc_calibration(),
    dataclasses.replace(_mcmc_calibration(), slope_acceptance=np.full(2, 0.5)),
    _ABILITIES,
    _NUMBER_CORRECT,
    _ITEM_FIT,
    _MEAN_SQUARES,
  ],
  ids=lambda value: type(value).__name__,
)
def test_each_printed_form_names_every_field(result: object) -> None:
  """Each field of a result appears in its printed form: as an attribute, a column, the caption or a field not shown.

  A field added to a result type and forgotten by its printed form would leave its readers unaware it exists.
  """
  text = str(result)
  missing = [field.name for field in fields(result) if not re.search(rf"\b{field.name}\b", text)]  # ty: ignore[invalid-argument-type]
  assert missing == []


def test_a_table_aligns_each_column_to_its_widest_cell() -> None:
  """Each column of a table is right-aligned to its widest cell, the header included, after the row's index.

  A cell padded to its header's width alone would push the columns of a wider row out of line.
  """
  columns = [Column("x", np.array([1.5, -0.25])), Column("n", np.array([3, 12]))]
  assert table(columns, 2) == ["          x   n", "  0   1.500   3", "  1  -0.250  12"]


def test_a_value_that_rounds_to_zero_prints_without_a_sign() -> None:
  """A negative value that rounds to zero prints as 0.000.

  Python's format keeps the sign, and -0.000 shows a sign that the printed digits do not carry.
  """
  assert table([Column("x", np.array([-0.0001]))], 1)[1] == "  0  0.000"


def test_a_table_at_its_limit_prints_every_row() -> None:
  """A table of 30 rows prints all 30.

  A cut one row early would hide a row of a table short enough to print whole.
  """
  lines = table([Column("x", np.arange(30))], 30)
  assert [line.split()[0] for line in lines[1:]] == [str(row) for row in range(30)]


def test_a_table_over_its_limit_prints_its_first_and_last_rows_and_counts_the_rest() -> None:
  """A table of 31 rows prints rows 0 to 4 and 26 to 30, and counts the 21 between them.

  A cut off by one would print a row twice or leave one out of the count.
  """
  lines = table([Column("x", np.arange(31))], 31)
  assert [line.split()[0] for line in lines[1:]] == ["0", "1", "2", "3", "4", "...", "26", "27", "28", "29", "30"]
  assert lines[6] == "      ... 21 more rows"


def test_a_bank_prints_its_model_and_the_parameters_not_at_their_defaults() -> None:
  """A 3PL bank prints its model, and its items by row and name without the upper asymptote, which is 1 for each.

  A column of a parameter at its default for every item adds nothing a reader needs, and one left out silently would
  read as a missing parameter.
  """
  bank = ItemBank(np.array([[1.0, 0.0, 0.2, 1.0], [1.5, -1.0, 0.0, 1.0]]), names=["q1", "q2"])
  assert str(bank).splitlines() == [
    "ItemBank of 2 items",
    "  model  3PL",
    "",
    "  names and items (d = 1 for every item)",
    "     name      a       b      c",
    "  0    q1  1.000   0.000  0.200",
    "  1    q2  1.500  -1.000  0.000",
    "",
    "  not shown: max_info_thetas (2,), max_info_values (2,)",
  ]


def test_a_calibration_prints_its_attributes_and_each_items_estimates_and_standard_errors() -> None:
  """A calibration prints its attributes, a table of each item's estimates and standard errors, and its other arrays.

  This catches a mislabelled column, a column shown for a parameter not estimated, and an array left unnamed.
  """
  covariances = np.full((2, 4, 4), np.nan)
  covariances[0, :2, :2] = [[0.01, 0.0], [0.0, 0.0004]]
  covariances[1, :2, :2] = [[0.0025, 0.0], [0.0, 0.0009]]
  calibration = dataclasses.replace(_calibration(), covariances=covariances, log_likelihood=-123.456, change=3.2e-7)
  assert str(calibration).splitlines() == [
    "Calibration of 2 items",
    "  converged       True",
    "  change          3.2e-07",
    "  cycles          2",
    "  likelihood      marginal",
    "  log_likelihood  -123.46",
    "  n_parameters    4",
    "  items           ItemBank(n_items=2, model=2PL)",
    "  grid            QuadratureGrid(n_nodes=5, low=-2.0, high=2.0)",
    "  abilities       None",
    "",
    "  estimates and standard_errors (c = 0 and d = 1 for every item)",
    "       name      a       b  se(a)  se(b)",
    "  0  item_0  1.200  -0.500  0.100  0.020",
    "  1  item_1  0.800   0.250  0.050  0.030",
    "",
    "  not shown: covariances (2, 4, 4), log_likelihoods (2,), item_parameters (2,)",
  ]


def test_a_calibration_says_first_that_it_did_not_converge_and_names_the_items_its_bank_leaves_out() -> None:
  """A calibration that did not converge says so in its first attribute, and names the items its bank leaves out.

  A reader who saw only the table would take every estimate for a converged one, and every row for an item of the
  bank.
  """
  estimates = np.array([[1.0, 0.0, 0.0, 1.0], [-0.5, 1.0, 0.0, 1.0]])
  calibration = dataclasses.replace(
    _calibration(), estimates=estimates, items=ItemBank(estimates[[0]], names=["item_0"]), converged=False
  )
  lines = str(calibration).splitlines()
  assert lines[1] == "  converged       False"
  assert "  items           ItemBank(n_items=1, model=1PL), leaving out 1 ('item_1')" in lines
  assert "  covariances     None" in lines
  assert "  estimates (c = 0 and d = 1 for every item)" in lines


def test_a_calibration_without_a_bank_says_that_no_items_estimates_are_valid() -> None:
  """A calibration whose bank is None says that no item's estimates are valid in a bank.

  A bare None would not tell the reader why the calibration has no bank.
  """
  estimates = np.array([[-1.0, 0.0, 0.0, 1.0], [-0.5, 1.0, 0.0, 1.0]])
  lines = str(dataclasses.replace(_calibration(), estimates=estimates, items=None)).splitlines()
  assert "  items           None: no item's estimates are valid in a bank" in lines


def test_a_calibration_names_as_left_out_only_the_items_whose_estimates_break_a_rule() -> None:
  """A calibration whose bank holds every item, under names of its own, leaves none out.

  Comparing the bank's names with the generated ones would call every item of such a bank left out.
  """
  calibration = dataclasses.replace(_calibration(), items=ItemBank(_ESTIMATES, names=["q1", "q2"]))
  assert "  items           ItemBank(n_items=2, model=2PL)" in str(calibration).splitlines()


def test_a_column_of_nan_alone_is_shown() -> None:
  """A guessing parameter that is NaN for every item gets its column, and no note claims it is 0.

  NaN alone is not the default, so a note saying c = 0 for every item would be false.
  """
  estimates = np.array([[1.0, 0.0, np.nan, 1.0], [1.5, 0.5, np.nan, 1.0]])
  lines = str(dataclasses.replace(_calibration(), estimates=estimates)).splitlines()
  assert "  estimates (d = 1 for every item)" in lines
  assert lines[lines.index("  estimates (d = 1 for every item)") + 1].split() == ["name", "a", "b", "c"]


def test_an_mcmc_calibration_prints_its_burn_in_its_draws_and_a_slope_acceptance_of_none() -> None:
  """A Markov chain Monte Carlo calibration prints its burn-in after its cycles, and names its draws and acceptances.

  It prints as a calibration does, so this catches the attributes of its own that the calibration's form leaves out.
  """
  lines = str(_mcmc_calibration()).splitlines()
  assert lines[:5] == [
    "MCMCCalibration of 2 items",
    "  converged         True",
    "  change            0",
    "  cycles            2",
    "  burn_in           3",
  ]
  assert "  slope_acceptance  None" in lines
  assert lines[-1] == (
    "  not shown: log_likelihoods (2,), item_parameters (2,), draws (2, 3, 2, 4), potential_scale_reduction (2, 4), "
    "ability_acceptance (2,), item_acceptance (2, 2)"
  )


def test_abilities_print_the_examinees_estimated_by_the_fallback_or_with_warnings() -> None:
  """Abilities name the examinees estimated by the fallback and those with warnings, and print each one's values.

  An examinee's fallback estimate or warning hidden in a long table would be taken for an ordinary estimate.
  """
  abilities = AbilityEstimates(
    theta=np.array([0.5, -1.0, 1.25]),
    standard_errors=np.array([0.3, 0.45, 0.35]),
    evaluations=np.array([7, 3, 9]),
    from_fallback=np.array([False, True, False]),
    warnings=((), (RuntimeWarning("a"),), (UserWarning("b"), UserWarning("c"))),
  )
  assert str(abilities).splitlines() == [
    "AbilityEstimates of 3 examinees",
    "  from_fallback  1 examinee: 1",
    "  warnings       2 examinees: 1, 2",
    "",
    "      theta  standard_errors  evaluations  from_fallback",
    "  0   0.500            0.300            7          False",
    "  1  -1.000            0.450            3           True",
    "  2   1.250            0.350            9          False",
  ]


def test_number_correct_estimates_print_a_row_per_number_correct() -> None:
  """The estimates of each number correct print one row per number correct, from 0 to the number of items.

  The row's index is the number correct, so a table that started at 1 would misread every row.
  """
  estimates = NumberCorrectEstimates(np.array([-1.0, 0.0, 1.0]), np.array([0.6, 0.5, 0.6]), np.array([0.25, 0.5, 0.25]))
  assert str(estimates).splitlines() == [
    "NumberCorrectEstimates of the numbers correct 0 to 2",
    "      theta  standard_errors  probability",
    "  0  -1.000            0.600        0.250",
    "  1   0.000            0.500        0.500",
    "  2   1.000            0.600        0.250",
  ]


def test_item_fit_prints_each_items_statistic_and_names_the_score_table() -> None:
  """Item fit prints each item's statistic, degrees of freedom and p-value, NaN as nan, and names the score table.

  The score table is what a reader checks after a small p-value, so a form that left it unnamed would hide it.
  """
  assert str(_ITEM_FIT).splitlines() == [
    "ItemFit of 2 items",
    "     statistic  df  p_value",
    "  0      3.500   2    0.174",
    "  1        nan   0      nan",
    "",
    "  not shown: group_sizes (1,), observed (2, 1), expected (2, 1)",
  ]


def test_mean_squares_print_each_rows_mean_squares_and_standardized_values() -> None:
  """Mean squares print the outfit, the infit and their standardized values of each item or examinee.

  This catches a column printed under another's label.
  """
  mean_squares = MeanSquares(
    outfit=np.array([1.25, 0.9]),
    outfit_t=np.array([0.8, -0.4]),
    infit=np.array([1.1, 0.95]),
    infit_t=np.array([0.5, -0.2]),
  )
  assert str(mean_squares).splitlines() == [
    "MeanSquares of 2 items or examinees",
    "     outfit  outfit_t  infit  infit_t",
    "  0   1.250     0.800  1.100    0.500",
    "  1   0.900    -0.400  0.950   -0.200",
  ]
