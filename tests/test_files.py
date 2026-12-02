"""Tests of the files of response matrices, ability estimates and calibrations, and of gzip-compressed CSV files.

Expected values are hand-written files and matrices, the response file R's write.csv writes
(tests/parity/mirt/generate.R), and, for a round trip, the object that was written.
"""

from __future__ import annotations

import gc
import gzip
import math
import warnings
from dataclasses import fields
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pytest
from scipy.integrate import IntegrationWarning

from irtlib import ItemBank
from irtlib.ability import AbilityEstimates
from irtlib.calibration import Calibration, ConvergenceWarning
from irtlib.cml import CMLCalibrator
from irtlib.drawing import draw_responses
from irtlib.files import (
  read_abilities,
  read_calibration,
  read_responses,
  write_abilities,
  write_calibration,
  write_responses,
)
from irtlib.jml import JMLCalibrator
from irtlib.mcmc import MCMCCalibrator
from irtlib.mml import MMLCalibrator, Priors
from irtlib.quadrature import QuadratureGrid

if TYPE_CHECKING:
  from collections.abc import Callable

_R_RESPONSES = Path(__file__).parent / "parity" / "mirt" / "responses.csv"


class _OwnWarning(UserWarning):
  """A category of warning that no file can name."""


def _responses(missing: float = 0.0) -> np.ndarray:
  """Return the responses of 300 examinees to six 2PL items, with a share of them missing."""
  rng = np.random.default_rng(5)
  responses = draw_responses(rng.normal(size=300), ItemBank.generate(6, model="2PL", rng=4).items, rng=rng)
  responses[rng.random(responses.shape) < missing] = np.nan
  return responses


def _calibrate(method: str) -> Calibration:
  """Return a calibration of the test's responses by one method, its warnings silenced."""
  with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    match method:
      case "mml":
        return MMLCalibrator("3PL", priors=Priors(guessing=(-1.4, 0.5))).calibrate(_responses(missing=0.1))
      case "cml":
        return CMLCalibrator().calibrate(_responses())
      case "jml":
        return JMLCalibrator("1PL").calibrate(_responses())
      case "mcmc":
        calibrator = MCMCCalibrator(
          "2PL", priors=Priors(slope=(0.0, 0.5), intercept=(0.0, 2.0)), chains=2, iterations=40
        )
        return calibrator.calibrate(_responses(missing=0.1), rng=6)
      case _:
        raise ValueError(method)


def _assert_equal(loaded: object, written: object) -> None:
  """Assert that two attributes are equal: arrays with NaN in the same places, and nested objects field by field."""
  match written:
    case np.ndarray():
      assert isinstance(loaded, np.ndarray)
      assert loaded.dtype.kind == written.dtype.kind
      np.testing.assert_array_equal(loaded, written)
    case QuadratureGrid():
      assert isinstance(loaded, QuadratureGrid)
      np.testing.assert_array_equal(loaded.nodes, written.nodes)
      np.testing.assert_array_equal(loaded.weights, written.weights)
    case AbilityEstimates():
      assert isinstance(loaded, AbilityEstimates)
      for field in fields(written):
        _assert_equal(getattr(loaded, field.name), getattr(written, field.name))
    case tuple():
      assert [(type(warning), str(warning)) for found in loaded for warning in found] == [  # ty: ignore[not-iterable]
        (type(warning), str(warning)) for found in written for warning in found
      ]
    case _:
      assert loaded == written


@pytest.mark.parametrize("method", ["mml", "cml", "jml", "mcmc"])
def test_a_calibration_reads_back_equal_and_of_its_class(tmp_path: Path, method: str) -> None:
  """A calibration by each method reads back with every attribute equal, NaN in the same places, and of its class.

  This catches an attribute the file drops, a NaN read back as a number, a joint calibration's abilities or a Markov
  chain Monte Carlo calibration's draws left out, and an MCMCCalibration read back as a plain Calibration.
  """
  written = _calibrate(method)
  write_calibration(tmp_path / "calibration.npz", written)
  loaded = read_calibration(tmp_path / "calibration.npz")
  assert type(loaded) is type(written)
  for field in fields(written):
    _assert_equal(getattr(loaded, field.name), getattr(written, field.name))


def test_a_calibration_is_written_at_its_path_as_given(tmp_path: Path) -> None:
  """A calibration written to a path without the .npz suffix is written at that path.

  NumPy's savez appends .npz to a path without it, so a reader of the path given would find no file.
  """
  write_calibration(tmp_path / "calibration", _calibrate("cml"))
  assert [path.name for path in tmp_path.iterdir()] == ["calibration"]


def _stored(path: Path) -> dict[str, np.ndarray]:
  """Return every array of an .npz file by its name."""
  with np.load(path, allow_pickle=False) as file:
    return {key: file[key] for key in file.files}


@pytest.mark.parametrize(
  ("change", "message"),
  [
    pytest.param(
      lambda stored: stored | {"format": np.array(2)}, "of format 2; this version of irtlib reads format 1", id="newer"
    ),
    pytest.param(
      lambda stored: {key: stored[key] for key in stored if key != "format"}, "not a calibration file", id="none"
    ),
    pytest.param(lambda stored: stored | {"class": np.array("Simulation")}, "holds a Simulation", id="class"),
    pytest.param(lambda stored: {key: stored[key] for key in stored if key != "draws"}, "lacks the draws", id="draws"),
  ],
)
def test_a_calibration_file_that_cannot_be_read_is_refused(
  tmp_path: Path, change: Callable[[dict[str, np.ndarray]], dict[str, np.ndarray]], message: str
) -> None:
  """A file of a newer format, of no format, of an unknown class, or lacking an attribute is refused, saying which.

  Read regardless, a newer file would be misread, and a file lacking an attribute would build a broken calibration.
  """
  write_calibration(tmp_path / "written.npz", _calibrate("mcmc"))
  np.savez(tmp_path / "changed.npz", allow_pickle=False, **change(_stored(tmp_path / "written.npz")))
  with pytest.raises(ValueError, match=message):
    read_calibration(tmp_path / "changed.npz")


def test_a_calibration_file_holding_an_object_array_is_not_unpickled(tmp_path: Path) -> None:
  """A calibration file holding an object array is refused rather than unpickled.

  Unpickling a file runs the code it holds, so a calibration file from someone else could run anything.
  """
  stored = _stored(_written_calibration(tmp_path))
  np.savez(tmp_path / "pickled.npz", allow_pickle=True, **(stored | {"estimates": np.array([object()], dtype=object)}))
  with pytest.raises(ValueError, match="allow_pickle"):
    read_calibration(tmp_path / "pickled.npz")


def test_a_file_that_is_not_a_set_of_arrays_or_lacks_one_is_refused(tmp_path: Path) -> None:
  """A single NumPy array, or a calibration file lacking an array of its abilities, is refused as not a calibration.

  Read regardless, the first fails on an array that has no files, and the second with a bare KeyError.
  """
  np.save(tmp_path / "one.npy", np.zeros(3))
  with pytest.raises(ValueError, match="not a calibration file"):
    read_calibration(tmp_path / "one.npy")
  write_calibration(tmp_path / "joint.npz", _calibrate("jml"))
  stored = _stored(tmp_path / "joint.npz")
  np.savez(
    tmp_path / "partial.npz",
    allow_pickle=False,
    **{key: stored[key] for key in stored if key != "abilities.evaluations"},
  )
  with pytest.raises(ValueError, match=r"lacks the array 'abilities\.evaluations'"):
    read_calibration(tmp_path / "partial.npz")


def test_a_truncated_calibration_file_is_refused_and_closed(tmp_path: Path) -> None:
  """A truncated calibration file is refused as not a calibration file, and the file is closed.

  NumPy raises its zip reader's own error for it, and leaves open a file it was given by path.
  """
  path = _written_calibration(tmp_path)
  path.write_bytes(path.read_bytes()[:100])
  with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always", ResourceWarning)
    with pytest.raises(ValueError, match="is not a calibration file: File is not a zip file"):
      read_calibration(path)
    gc.collect()
  assert [warning for warning in caught if warning.category is ResourceWarning] == []


def _written_calibration(tmp_path: Path) -> Path:
  """Return the path of a conditional calibration's file."""
  write_calibration(tmp_path / "calibration.npz", _calibrate("cml"))
  return tmp_path / "calibration.npz"


def test_only_a_calibration_is_written_as_one() -> None:
  """Writing an object that is not a calibration is refused.

  Its file would hold a class that reading cannot build again.
  """
  with pytest.raises(TypeError, match="writes a Calibration or an MCMCCalibration, got ItemBank"):
    write_calibration("unused.npz", ItemBank(np.zeros(1)))  # ty: ignore[invalid-argument-type]


def test_a_response_file_with_missing_responses_and_names_reads_into_its_matrix(tmp_path: Path) -> None:
  """A response file with an empty-headed name column, empty fields and NA reads into its matrix and names.

  This catches a missing response read as 0, and names shifted by a column.
  """
  path = tmp_path / "responses.csv"
  path.write_text('"",q1,q2,"item, three"\nann,1,,0\nbob,NA,1,1\ncy,0,0,NA\n\n', encoding="utf-8")
  matrix, items, examinees = read_responses(path)
  np.testing.assert_array_equal(matrix, [[1.0, np.nan, 0.0], [np.nan, 1.0, 1.0], [0.0, 0.0, np.nan]])
  assert items == ("q1", "q2", "item, three")
  assert examinees == ("ann", "bob", "cy")


def test_a_response_file_written_by_r_reads_into_the_matrix_r_wrote() -> None:
  """The response file R's write.csv writes, with quoted names and NA, reads into the data frame R wrote.

  The data frame is the one tests/parity/mirt/generate.R builds, so this catches a reading that departs from R's
  quoting, its row names' empty header or its NA.
  """
  matrix, items, examinees = read_responses(_R_RESPONSES)
  np.testing.assert_array_equal(matrix, [[1.0, np.nan, 0.0], [0.0, 1.0, 0.0], [np.nan, 1.0, 1.0]])
  assert items == ("Q1", "Q2", "item 3")
  assert examinees == ("ann", "bob", "cy")


def test_responses_without_names_read_back_with_generated_item_names(tmp_path: Path) -> None:
  """Responses written without names read back with the items named as a bank names them, and no examinee names.

  A file without a header could not be read back, and other names would not match a bank of the same items.
  """
  write_responses(tmp_path / "responses.csv", np.array([[1.0, np.nan], [0.0, 1.0]]))
  assert (tmp_path / "responses.csv").read_text(encoding="utf-8") == "item_0,item_1\n1,NA\n0,1\n"
  assert read_responses(tmp_path / "responses.csv")[1:] == (("item_0", "item_1"), None)


@pytest.mark.parametrize(
  ("text", "message"),
  [
    pytest.param("q1,q2\n1,2\n", r"line 2, column 'q2': '2' is not 0, 1", id="two"),
    pytest.param("q1,q2\n1,yes\n", r"line 2, column 'q2': 'yes' is not 0, 1", id="word"),
    pytest.param("q1,q1\n1,0\n", r"item names must be unique", id="repeated"),
  ],
)
def test_a_response_file_that_is_not_one_is_refused_naming_where(tmp_path: Path, text: str, message: str) -> None:
  """A response that is not 0, 1 or missing, or a repeated item name, is refused with its line and column.

  Read regardless, a 2 would enter a calibration as a response, and a repeated name would break the bank built from
  the items.
  """
  path = tmp_path / "responses.csv"
  path.write_text(text, encoding="utf-8")
  with pytest.raises(ValueError, match=message):
    read_responses(path)


def test_a_first_item_named_name_is_refused_without_examinee_names(tmp_path: Path) -> None:
  """Responses whose first item is named 'name' are refused when written without examinee names.

  The header 'name' heads the examinees' names, so the file would read back with that item's responses as names.
  """
  with pytest.raises(ValueError, match="the first item is named 'name'"):
    write_responses(tmp_path / "responses.csv", np.zeros((2, 2)), ["name", "q2"])
  write_responses(tmp_path / "named.csv", np.zeros((2, 2)), ["name", "q2"], ["ann", "bob"])
  assert read_responses(tmp_path / "named.csv")[1:] == (("name", "q2"), ("ann", "bob"))


def test_examinee_names_are_one_per_examinee(tmp_path: Path) -> None:
  """Responses written with fewer examinee names than examinees are refused.

  The file's name column would otherwise end before its responses, or name the wrong examinees.
  """
  with pytest.raises(ValueError, match="1 examinee names for 2 examinees"):
    write_responses(tmp_path / "responses.csv", np.zeros((2, 1)), examinee_names=["ann"])


def _abilities() -> AbilityEstimates:
  """Return the estimates of four examinees, with infinite and missing values and warnings of several categories."""
  return AbilityEstimates(
    theta=np.array([0.1 + 0.2, math.inf, -math.inf, math.nan]),
    standard_errors=np.array([0.3125, math.inf, math.inf, math.inf]),
    evaluations=np.array([7, 0, 3, 0]),
    from_fallback=np.array([False, True, False, False]),
    warnings=(
      (),
      (RuntimeWarning("the search ended at a bound"), ConvergenceWarning("no, it did not\nNote: over two lines")),
      (IntegrationWarning("the integral did not converge: try more nodes"),),
      (_OwnWarning("of a category no file names"),),
    ),
  )


def test_abilities_read_back_equal_with_their_names_and_warnings(tmp_path: Path) -> None:
  """Abilities read back with every number exact, the infinite and missing ones too, their names and warnings.

  A warning of a category irtlib can name keeps it, a message may span lines, one of them looking like the start of
  a warning, and a category irtlib cannot name is read as Warning, so this catches a category, a line of a message,
  a warning split in two, or a digit of a number lost.
  """
  write_abilities(tmp_path / "abilities.csv", _abilities(), ["ann", "bob", "cy", "dee"])
  loaded, names = read_abilities(tmp_path / "abilities.csv")
  assert names == ("ann", "bob", "cy", "dee")
  written = _abilities()
  for field in ("theta", "standard_errors", "evaluations", "from_fallback"):
    _assert_equal(getattr(loaded, field), getattr(written, field))
  assert [[(type(warning), str(warning)) for warning in found] for found in loaded.warnings] == [
    [],
    [(RuntimeWarning, "the search ended at a bound"), (ConvergenceWarning, "no, it did not\nNote: over two lines")],
    [(IntegrationWarning, "the integral did not converge: try more nodes")],
    [(Warning, "of a category no file names")],
  ]


def test_an_abilities_file_in_rs_spellings_reads(tmp_path: Path) -> None:
  """An abilities file with R's TRUE, NA and -Inf, its columns in another order and no name column, reads.

  A file edited or written in R spells these values R's way.
  """
  path = tmp_path / "abilities.csv"
  path.write_text("warnings,from_fallback,evaluations,standard_errors,theta\n,TRUE,2,NA,-Inf\n", encoding="utf-8")
  loaded, names = read_abilities(path)
  assert names is None
  np.testing.assert_array_equal(loaded.theta, [-math.inf])
  np.testing.assert_array_equal(loaded.standard_errors, [math.nan])
  assert loaded.from_fallback.tolist() == [True]
  assert loaded.evaluations.tolist() == [2]
  assert loaded.warnings == ((),)


@pytest.mark.parametrize(
  ("text", "message"),
  [
    pytest.param("theta,standard_errors,evaluations,from_fallback\n", r"no 'warnings' column", id="missing"),
    pytest.param(
      "theta,theta,standard_errors,evaluations,from_fallback,warnings\n", r"repeated column 'theta'", id="twice"
    ),
    pytest.param(
      "theta,standard_errors,evaluations,from_fallback,warnings\n0,1,2,maybe,\n", r"'maybe' is not True", id="bool"
    ),
    pytest.param(
      "theta,standard_errors,evaluations,from_fallback,warnings\n0,1,2.5,True,\n", r"'2.5' is not a count", id="count"
    ),
    pytest.param(
      "theta,standard_errors,evaluations,from_fallback,warnings\nhigh,1,2,True,\n",
      r"'high' is not a number",
      id="number",
    ),
  ],
)
def test_an_abilities_file_that_is_not_one_is_refused_naming_where(tmp_path: Path, text: str, message: str) -> None:
  """An abilities file lacking a column, naming one twice, or holding a value of the wrong kind is refused.

  Read regardless, the estimates would be built from a column or a value that is not the one written.
  """
  path = tmp_path / "abilities.csv"
  path.write_text(text, encoding="utf-8")
  with pytest.raises(ValueError, match=message):
    read_abilities(path)


@pytest.mark.parametrize(
  ("write", "read"),
  [
    pytest.param(
      lambda path: ItemBank(np.array([[1.2, -0.5, 0.2, 1.0]])).to_csv(path),
      ItemBank.from_csv,
      id="bank",
    ),
    pytest.param(
      lambda path: write_responses(path, np.array([[1.0, np.nan]]), ["q1", "q2"]),
      read_responses,
      id="responses",
    ),
    pytest.param(lambda path: write_abilities(path, _abilities()), read_abilities, id="abilities"),
  ],
)
def test_a_csv_path_ending_in_gz_is_written_and_read_compressed(
  tmp_path: Path, write: Callable[[Path], None], read: Callable[[Path], object]
) -> None:
  """A bank, responses and abilities written to a path ending in .gz are gzip-compressed, and read back as written.

  This catches a .gz file written as plain text, and a compressed file read without decompressing it.
  """
  write(tmp_path / "file.csv.gz")
  write(tmp_path / "file.csv")
  write(tmp_path / "file.CSV.GZ")
  assert (tmp_path / "file.csv.gz").read_bytes()[:2] == b"\x1f\x8b"
  assert (tmp_path / "file.CSV.GZ").read_bytes()[:2] == b"\x1f\x8b"
  assert gzip.decompress((tmp_path / "file.csv.gz").read_bytes()) == (tmp_path / "file.csv").read_bytes()
  assert repr(read(tmp_path / "file.csv.gz")) == repr(read(tmp_path / "file.csv"))
