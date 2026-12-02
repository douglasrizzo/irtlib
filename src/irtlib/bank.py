r"""The item bank: the items of a test with their names, read from and written to a CSV file, or drawn at random.

A bank holds one row :math:`[a, b, c, d]` per item, the parameters of the four-parameter logistic model of
:py:mod:`irtlib.irt`: every parameter finite, with :math:`a > 0` and :math:`0 \leq c < d \leq 1`. Its model is the
simplest that fits every item. The 3PL fixes :math:`d = 1`, the 2PL also :math:`c = 0`, and the 1PL also gives every
item the same discrimination (:cite:t:`Magis2012`, p. 3).

:py:meth:`ItemBank.generate <irtlib.ItemBank.generate>` draws random banks. :cite:t:`Barrada2010` (p. 445)
simulate banks of 500 items whose "parameter distributions were: a ~ N(1.2, .25), b ~ N(0, 1) and c ~ N(.25,
.02)", with :math:`a` and :math:`b` uncorrelated or correlated at :math:`r_{ab} = .5`. Their item information
carries the scaling constant :math:`D = 1.7` (p. 443, Equations 9 and 10), so their discriminations are converted to
irtlib's models, which have none, as a bank built with ``D=1.7`` converts them: multiplied by 1.7. The
page does not say whether the second number is a standard deviation or a variance, nor how the correlation was
induced, and it bounds neither :math:`a` nor :math:`c`. The rest is irtlib's choice:

- the second numbers are read as standard deviations;
- :math:`a` and :math:`b` are drawn from a bivariate normal with correlation ``corr``, and an item whose :math:`a` is
  not positive is drawn again, :math:`a` and :math:`b` together, which truncates the bivariate normal to :math:`a > 0`;
- :math:`c` is clipped at 0;
- the upper asymptote of a 4PL bank is drawn from :math:`U(0.94, 1)`.
"""

import csv
import math
import os
import re
from collections.abc import Iterable
from enum import StrEnum
from pathlib import Path
from typing import Any, Self, assert_never, override

import numpy
import numpy.typing as npt

from . import irt
from ._responses import _N_COLUMNS
from ._text import Column, counted, listed, summary, table
from .typing import FloatArray, IntArray

_CSV_PARAMETERS = ("a", "b", "c", "d")
"""The parameter columns of a bank's CSV file, in the order of the item matrix's columns."""

_CSV_DEFAULTS = {"a": 1.0, "c": 0.0, "d": 1.0}
"""The value of each parameter a bank's CSV file may leave out; b is required."""

_PRINTED_DEFAULTS = {2: 0.0, 3: 1.0}
"""The columns of the item matrix that a printed table leaves out when every item has this value: c = 0 and d = 1."""

_CSV_NUMBER = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?")
"""A number in a bank's CSV file: ASCII digits, a dot as the decimal mark and an optional exponent."""

_CSV_NAME_HEADERS = ("name", "")
"""The headers of the name column of a bank's CSV file; R's write.csv heads its row names with ""."""

_BARRADA_D = 1.7
"""The scaling constant of the model whose discriminations :py:meth:`ItemBank.generate` draws (Barrada et al., 2010,
p. 443, Equations 9 and 10)."""


class IrtModel(StrEnum):
  """The logistic model of an item bank, named after the number of parameters its items vary.

  A member equals its name, so ``IrtModel("3PL")`` is ``IrtModel.PL3`` and either can be passed where
  a model is expected. A 1PL bank has one discrimination for every item, :math:`c = 0` and
  :math:`d = 1`; a 2PL bank varies the discrimination, a 3PL bank also the guessing parameter
  :math:`c`, and a 4PL bank also the upper asymptote :math:`d`.

  Examples
  --------
  >>> IrtModel("3PL") is IrtModel.PL3
  True
  """

  PL1 = "1PL"
  PL2 = "2PL"
  PL3 = "3PL"
  PL4 = "4PL"


class ItemBank:  # noqa: PLR0904 - the bank type: parameters, names, derived values and the CSV format
  r"""The calibrated items of a test, with their names and the values derived from their parameters.

  Every item has a name, a non-empty string unique within the bank, and is referred to by its row
  index, from 0 to ``n_items - 1``: ``names[item]`` is its name and :py:meth:`index` gives a name's
  row. A bank checks every parameter and name when it is built, and caches the values that depend
  only on the parameters, such as each item's ability of maximum information; its arrays are
  read-only, so those values cannot go stale. Two banks are equal when their parameters and names
  are. Read a bank with :py:meth:`from_csv`, or draw one with :py:meth:`generate`. Printed, a bank
  shows its model and a table of its items' parameters, by row and name.

  Parameters
  ----------
  items : numpy.ndarray
      Item parameter matrix, one row per item, with columns [a, b, c, d]. A matrix with one column
      is read as [b], two as [a, b] and three as [a, b, c], filled with :math:`a = 1`, :math:`c = 0`
      and :math:`d = 1`; a 1-D array is one item.
  names : iterable of str or None, optional
      One name per item, in row order. Default is None, which names each item ``item_`` followed by
      its index, zero-padded to the width of the last index: ``item_000`` to ``item_499`` in a
      500-item bank.
  D : float, optional
      The scaling constant :math:`D` of the model the parameters are written for: a constant that
      some sources and programs multiply each discrimination by, such as 1.7, and that irtlib's models
      do not have. The bank multiplies every discrimination by it, a filled-in :math:`a = 1`
      included, and keeps the other parameters. Default is 1, for parameters written without the
      constant, which are kept as they are. The :doc:`/methods/models/item-response-functions` page
      defines it.

  Attributes
  ----------
  items : numpy.ndarray
      The normalized item parameter matrix (n_items x 4) with columns
      [discrimination, difficulty, guessing, upper_asymptote]. It is read-only,
      like the column views returned by the parameter properties.
  n_items : int
      Number of items in the bank.
  names : tuple of str
      The items' names, in row order.
  max_info_thetas : numpy.ndarray
      Cached, read-only theta values where each item provides maximum information.
  max_info_values : numpy.ndarray
      Cached, read-only maximum information values for each item.

  Raises
  ------
  ValueError
      If the matrix does not have 1 to 4 columns, has no items, or has a parameter that is NaN,
      infinite or outside :math:`a > 0` and :math:`0 \leq c < d \leq 1`; if ``names`` does not
      hold one name per item, or holds an empty or repeated name; or if ``D`` is not a
      positive finite number.
  TypeError
      If items is not a numpy.ndarray, or ``names`` is a string or holds a value that is not one.

  Examples
  --------
  >>> import numpy as np
  >>> from irtlib import ItemBank
  >>> ItemBank(np.array([[1.0, 0.0, 0.0, 1.0], [1.2, -0.5, 0.1, 1.0]]))
  ItemBank(n_items=2, model=3PL)
  >>> bank = ItemBank(np.array([[0.0], [-0.5], [1.1]]), names=["q7", "q2", "q4"])
  >>> bank.names
  ('q7', 'q2', 'q4')
  >>> bank.index("q2")
  1
  >>> ItemBank.generate(100, model="3PL", rng=7).names[:2]
  ('item_00', 'item_01')

  Parameters written with the scaling constant 1.7 are converted as the bank is built:

  >>> ItemBank(np.array([[1.2, -0.5, 0.2, 1.0]]), D=1.7).discrimination
  array([2.04])

  A bank of another shape than :py:meth:`generate` draws is built from its parameters' columns:

  >>> rng = np.random.default_rng(3)
  >>> a, b = rng.lognormal(0.0, 0.3, 200), rng.uniform(-3.0, 3.0, 200)
  >>> ItemBank(np.column_stack([a, b, np.full(200, 0.2)]))
  ItemBank(n_items=200, model=3PL)
  """

  def __init__(self, items: FloatArray, names: Iterable[str] | None = None, *, D: float = 1.0) -> None:  # noqa: N803 - the scaling constant's symbol in IRT
    _check_scaling_constant(D)
    # a float copy the caller cannot change afterwards
    self._items = _normalize(items)
    n_columns = self._items.shape[1]
    if n_columns != _N_COLUMNS:
      msg = (
        f"Item matrix has {n_columns} columns; ItemBank takes 1 to 4, read as [b], [a, b], [a, b, c] or [a, b, c, d]."
      )
      if n_columns > _N_COLUMNS:
        msg += " Pass items[:, :4] to keep the first four."
      raise ValueError(msg)

    self._index_by_name = _index_names(_generated_names(self.n_items) if names is None else names, self.n_items)
    # dicts keep their insertion order, which is the row order
    self._names = tuple(self._index_by_name)

    # onto irtlib's models, which have no scaling constant: an item's D a is its discrimination there;
    # a product beyond the largest float is infinite, which _validate rejects, with no overflow warning
    with numpy.errstate(over="ignore"):
      self._items[:, 0] *= D
    # after the names, which its messages give
    _validate(self._items, self._names)
    # Read-only, together with the column views below, so the cached values derived from the
    # parameters cannot go stale
    self._items.setflags(write=False)

    # Lazy-loaded cached values (computed on first access)
    self._max_info_thetas: FloatArray | None = None
    self._max_info_values: FloatArray | None = None
    self._model: IrtModel | None = None

  @property
  def items(self) -> FloatArray:
    """Get the item parameter matrix.

    Returns
    -------
    numpy.ndarray
        The read-only item matrix with shape (n_items, 4) containing
        [a, b, c, d] for each item.
    """
    return self._items

  @property
  def n_items(self) -> int:
    """Get the number of items in the bank.

    Returns
    -------
    int
        Number of items in the bank.
    """
    return self._items.shape[0]

  @property
  def names(self) -> tuple[str, ...]:
    """Get the items' names.

    Returns
    -------
    tuple of str
        One name per item, in row order, so ``names[item]`` is the name of item ``item``.
    """
    return self._names

  def index(self, name: str) -> int:
    """Return the row index of the item with the given name.

    Parameters
    ----------
    name : str
        An item's name.

    Returns
    -------
    int
        The item's index, from 0 to ``n_items - 1``.

    Raises
    ------
    ValueError
        If no item of the bank has that name.
    """
    try:
      return self._index_by_name[name]
    except KeyError:
      msg = f"no item of the bank is named {name!r}"
      raise ValueError(msg) from None

  @property
  def max_info_thetas(self) -> FloatArray:
    """Get the cached theta values where items have maximum information.

    Returns
    -------
    numpy.ndarray
        Read-only array of theta values, one per item.
    """
    if self._max_info_thetas is None:
      thetas = irt.max_info_theta(self._items)
      thetas.setflags(write=False)
      self._max_info_thetas = thetas
    return self._max_info_thetas

  @property
  def max_info_values(self) -> FloatArray:
    """Get the cached maximum information values for each item.

    Returns
    -------
    numpy.ndarray
        Read-only array of maximum information values, one per item.
    """
    if self._max_info_values is None:
      # Information depends on theta only through theta - b, so each item's information at its own
      # peak is its information at 0 once its difficulty is moved to b - peak. Passing the peaks
      # to irt.information would evaluate every peak against every item instead.
      shifted = self._items.copy()
      shifted[:, 1] -= self.max_info_thetas
      values = irt.information(0.0, shifted)
      values.setflags(write=False)
      self._max_info_values = values
    return self._max_info_values

  @property
  def model(self) -> IrtModel:
    """Get the simplest logistic model that fits every item of the bank.

    Returns
    -------
    IrtModel
        ``PL4`` if an upper asymptote is below 1, else ``PL3`` if a guessing parameter is above 0,
        else ``PL2`` if the discriminations differ, else ``PL1``.
    """
    if self._model is None:
      self._model = _detect_model(self._items)
    return self._model

  @property
  def discrimination(self) -> FloatArray:
    """Get item discrimination parameters (a).

    Returns
    -------
    numpy.ndarray
        Array of discrimination values.
    """
    return self._items[:, 0]

  @property
  def difficulty(self) -> FloatArray:
    """Get item difficulty parameters (b).

    Returns
    -------
    numpy.ndarray
        Array of difficulty values.
    """
    return self._items[:, 1]

  @property
  def pseudo_guessing(self) -> FloatArray:
    """Get item guessing parameters (c), also called pseudo-guessing parameters.

    Returns
    -------
    numpy.ndarray
        Array of guessing parameter values.
    """
    return self._items[:, 2]

  @property
  def upper_asymptote(self) -> FloatArray:
    """Get item upper asymptote parameters (d).

    Returns
    -------
    numpy.ndarray
        Array of upper asymptote values.
    """
    return self._items[:, 3]

  def get_items(self, indices: npt.ArrayLike) -> FloatArray:
    """Return the parameter rows of the given items, in the order of ``indices``.

    Any sequence of item indices is read as a list of items, so a tuple gives its rows and an empty one
    gives no rows, whereas ``bank[(1, 2)]`` is one parameter (row 1, column 2) and ``bank[()]`` is
    every item.

    Parameters
    ----------
    indices : array-like of int
        Item indices: a list, tuple or integer array, possibly empty.

    Returns
    -------
    numpy.ndarray
        A copy of the rows, shape ``(len(indices), 4)``.

    Examples
    --------
    >>> bank = ItemBank.generate(5, rng=0)
    >>> bank.get_items((1, 2)).shape
    (2, 4)
    >>> bank.get_items(()).shape
    (0, 4)
    """
    return self._items[numpy.asarray(indices, dtype=int)]

  def icc(self, theta: float | FloatArray) -> FloatArray:
    """Return the probability of a correct response to every item, as :py:func:`irtlib.irt.icc` gives it.

    Parameters
    ----------
    theta : float or numpy.ndarray
        An ability, or an array of abilities.

    Returns
    -------
    numpy.ndarray
        Shape ``(n_items,)`` for a float ``theta`` and ``(k, n_items)`` for ``k`` abilities.
    """
    return irt.icc(theta, self._items)

  def information(self, theta: float | FloatArray) -> FloatArray:
    """Return the information of every item, as :py:func:`irtlib.irt.information` gives it.

    Parameters
    ----------
    theta : float or numpy.ndarray
        An ability, or an array of abilities.

    Returns
    -------
    numpy.ndarray
        Shape ``(n_items,)`` for a float ``theta`` and ``(k, n_items)`` for ``k`` abilities.
    """
    return irt.information(theta, self._items)

  def total_information(self, theta: float, indices: npt.ArrayLike | None = None) -> float:
    """Return the test information of the given items at ``theta``.

    It is :func:`irtlib.irt.total_information` of the items' rows.

    Parameters
    ----------
    theta : float
        Ability value.
    indices : array-like of int or None, optional
        Item indices, as in :meth:`get_items`: a list, tuple or integer array, possibly empty.
        Default is None, every item.

    Returns
    -------
    float
        The sum of the items' information at ``theta``.
    """
    items = self._items if indices is None else self._items[numpy.asarray(indices, dtype=int)]
    return irt.total_information(theta, items)

  @classmethod
  def generate(
    cls,
    n_items: int,
    model: IrtModel | str = IrtModel.PL4,
    corr: float = 0.0,
    rng: int | numpy.random.Generator | None = None,
  ) -> Self:
    """Draw a bank of ``n_items`` items of one logistic model.

    The parameters the model varies are drawn from these distributions; the others are
    :math:`a = 1`, :math:`c = 0` and :math:`d = 1`. The module docstring gives their source and says
    which choices are irtlib's.

    * discrimination: 1.7 times a draw from the normal with mean 1.2 and standard deviation 0.25,
      truncated to positive values;
    * difficulty: standard normal, with correlation ``corr`` to the discrimination;
    * guessing parameter: normal with mean 0.25 and standard deviation 0.02, clipped at 0;
    * upper asymptote: uniform on [0.94, 1).

    Parameters
    ----------
    n_items : int
        Number of items.
    model : IrtModel or str, optional
        The logistic model of the items, an :py:class:`IrtModel` or its name in any case ("3pl").
        Default is ``IrtModel.PL4``.
    corr : float, optional
        Correlation between discrimination and difficulty, from -1 to 1 for every model; the discriminations of a 1PL
        bank do not depend on it. Default is 0.
    rng : int, numpy.random.Generator or None, optional
        Where the parameters are drawn from. None, the default, draws fresh randomness, so every call
        gives another bank. An int seeds a new generator, so the same seed gives the same bank. A
        generator is drawn from as is, and the call advances it.

    Returns
    -------
    ItemBank
        The generated bank.

    Raises
    ------
    ValueError
        If ``model`` is neither an :py:class:`IrtModel` nor one of the names "1PL", "2PL", "3PL" and
        "4PL", in any case, or if ``corr`` is NaN or outside [-1, 1].

    Examples
    --------
    >>> bank = ItemBank.generate(100, model="3PL", corr=0.3, rng=7)
    >>> bank.n_items
    100
    >>> bank.model
    <IrtModel.PL3: '3PL'>
    """
    names = [member.value for member in IrtModel]
    if not isinstance(model, str) or model.upper() not in names:
      msg = f"Invalid model {model!r}; must be one of: {', '.join(names)}"
      raise ValueError(msg)
    model = IrtModel(model.upper())
    if not -1 <= corr <= 1:
      msg = f"corr must be between -1 and 1, got {corr}"
      raise ValueError(msg)
    generator = numpy.random.default_rng(rng)
    means = [0, 1.2]
    stds = [1, 0.25]
    covs = [
      [stds[0] ** 2, stds[0] * stds[1] * corr],
      [stds[0] * stds[1] * corr, stds[1] ** 2],
    ]

    b, a = generator.multivariate_normal(means, covs, n_items).T

    def redraw_non_positive_discriminations() -> None:
      # redraw the rare non-positive discriminations, together with their difficulties, which samples
      # the bivariate normal truncated to a > 0 and leaves every other item untouched
      invalid = a <= 0
      while invalid.any():
        b[invalid], a[invalid] = generator.multivariate_normal(means, covs, int(invalid.sum())).T
        invalid = a <= 0

    c = numpy.zeros(n_items)
    d = numpy.ones(n_items)
    match model:
      case IrtModel.PL1:
        a = numpy.ones(n_items)
      case IrtModel.PL2:
        redraw_non_positive_discriminations()
      case IrtModel.PL3:
        redraw_non_positive_discriminations()
        c = generator.normal(0.25, 0.02, n_items).clip(min=0)
      case IrtModel.PL4:
        redraw_non_positive_discriminations()
        c = generator.normal(0.25, 0.02, n_items).clip(min=0)
        d = generator.uniform(0.94, 1, n_items)
      case _:
        assert_never(model)

    items = numpy.array([a, b, c, d]).T
    if model is IrtModel.PL1:
      # a = 1 on irtlib's models, the Rasch model
      return cls(items)
    # the discriminations were drawn under the source's scaling constant
    return cls(items, D=_BARRADA_D)

  @classmethod
  def from_csv(cls, path: str | os.PathLike[str], *, D: float = 1.0) -> Self:  # noqa: N803 - the scaling constant's symbol in IRT
    """Read a bank from a CSV file in the format :py:meth:`to_csv` writes.

    The file is UTF-8 text, comma-separated, with numbers such as ``-1.25`` or ``1e-05``, a dot as
    the decimal mark. Its first row is a header naming the columns, in any order:

    * ``a``, ``b``, ``c`` and ``d``, the item parameters. ``b`` is required; a missing ``a`` is 1, a
      missing ``c`` is 0 and a missing ``d`` is 1.
    * An optional name column, headed ``name`` or left empty, as R's ``write.csv`` heads row names.
      Without it, the items get generated names.

    Each following row is one item, and only blank lines at the end of the file are skipped. The bank
    checks what it reads as it checks a matrix, and its errors start with the file's path.

    Parameters
    ----------
    path : str or os.PathLike
        The file to read.
    D : float, optional
        The scaling constant :math:`D` of the model the file's parameters are written for, which
        every discrimination read, a missing ``a`` included, is multiplied by, as
        :py:class:`ItemBank` does. Default is 1, for parameters written without the constant, which
        are kept as they are.

    Returns
    -------
    ItemBank
        The bank the file holds.

    Raises
    ------
    ValueError
        If ``D`` is not a positive finite number; if the file is empty; if its header
        names another column, names a column twice, or has no ``b``; if a row, a blank line before
        the last item included, does not hold one value per column, or a parameter is not a number;
        or if the bank rejects the parameters or names read.
    """
    # before the file, so that its error does not start with the file's path
    _check_scaling_constant(D)
    items, names = _read_csv(Path(path))
    try:
      bank = cls(items, names, D=D)
    except ValueError as error:
      msg = f"{path}: {error}"
      raise ValueError(msg) from error
    return bank

  def to_csv(self, path: str | os.PathLike[str], *, D: float = 1.0) -> None:  # noqa: N803 - the scaling constant's symbol in IRT
    """Write the bank to a CSV file that :py:meth:`from_csv` reads back.

    The header is ``name,a,b,c,d``, followed by one row per item. Each parameter is written with the
    fewest digits that read back as the same float, so the file reads back as an equal bank. Written
    and read back with another ``D`` than 1, the discriminations come back within two
    units in the last place. A name is quoted where it holds a comma, a quote or a line break. An existing
    file is overwritten.

    Parameters
    ----------
    path : str or os.PathLike
        The file to write.
    D : float, optional
        The scaling constant :math:`D` of the model the file is written for, which every
        discrimination is divided by; the other parameters are written as they are. Default is 1,
        for a file without the constant, which keeps the discriminations as they are.

    Raises
    ------
    ValueError
        If ``D`` is not a positive finite number.
    """
    _check_scaling_constant(D)
    items = self._items.copy()
    # from irtlib's models onto the one the file is written for
    items[:, 0] /= D
    with Path(path).open("w", encoding="utf-8", newline="") as file:
      writer = csv.writer(file, lineterminator="\n")
      writer.writerow(("name", *_CSV_PARAMETERS))
      # repr of a float is the shortest text that reads back as that float
      writer.writerows((name, *map(repr, row)) for name, row in zip(self._names, items.tolist(), strict=True))

  @override
  def __repr__(self) -> str:
    """Return the bank's class, number of items and model, on one line."""
    return f"ItemBank(n_items={self.n_items}, model={self.model})"

  @override
  def __str__(self) -> str:
    """Return the bank's model and a table of its items' names and parameters, without a parameter at its default."""
    kept, note = _printed_parameters(self._items)
    columns = [
      Column("name", self._names),
      *(Column(_CSV_PARAMETERS[column], self._items[:, column]) for column in kept),
    ]
    return summary(
      f"ItemBank of {counted(self.n_items, 'item')}",
      [("model", str(self.model))],
      caption=f"names and items{note}",
      rows=table(columns, self.n_items),
      not_shown=[f"max_info_thetas ({self.n_items},)", f"max_info_values ({self.n_items},)"],
    )

  @override
  def __eq__(self, other: object) -> bool:
    """Return whether ``other`` is a bank with the same parameters and names, in the same order."""
    if not isinstance(other, ItemBank):
      return NotImplemented
    return self._names == other._names and bool(numpy.array_equal(self._items, other._items))

  @override
  def __hash__(self) -> int:
    """Return a hash of the parameters and names, equal for equal banks."""
    # -0.0 equals 0.0 but differs in its bytes; adding 0.0 turns it into 0.0
    return hash((self._names, (self._items + 0.0).tobytes()))

  def __len__(self) -> int:
    """Get number of items (allows len(bank))."""
    return self.n_items

  def __setstate__(self, state: dict[str, Any]) -> None:
    """Restore a deep-copied or unpickled bank with its arrays read-only again.

    NumPy does not keep the read-only flag through deepcopy or pickle.
    """
    self.__dict__.update(state)
    for array in (self._items, self._max_info_thetas, self._max_info_values):
      if array is not None:
        array.setflags(write=False)

  def __getitem__(self, index: int | slice | list[int] | IntArray) -> FloatArray:
    """Index the item matrix as NumPy does: ``bank[i]`` is item ``i``'s read-only row, ``bank[-1]`` the last item's."""
    return self._items[index]


def _check_scaling_constant(D: float) -> None:  # noqa: N803 - the scaling constant's symbol in IRT
  """Raise ValueError unless a scaling constant is a positive finite number.

  Parameters
  ----------
  D : float
      The scaling constant a bank is built, read or written with.

  Raises
  ------
  ValueError
      If ``D`` is NaN, infinite, zero or negative.
  """
  if not (math.isfinite(D) and D > 0):
    msg = f"D must be a positive finite number, got {D!r}"
    raise ValueError(msg)


def _normalize(items: FloatArray) -> FloatArray:
  r"""Return a float copy of an item matrix, with the parameters a 1PL, 2PL or 3PL matrix leaves out.

  One column is read as [b], two as [a, b] and three as [a, b, c]; the missing discrimination is 1,
  guessing parameter 0 and upper asymptote 1. A 1-D array is one item. A matrix with no column or more
  than four is returned as it is, for :py:class:`ItemBank` to reject.

  Parameters
  ----------
  items : numpy.ndarray
      The item matrix.

  Returns
  -------
  numpy.ndarray
      A new float matrix, :math:`n \times 4` unless ``items`` has no column or more than four.

  Raises
  ------
  TypeError
      If ``items`` is not a numpy.ndarray.
  ValueError
      If ``items`` is neither 1-D nor 2-D.
  """
  if not isinstance(items, numpy.ndarray):
    msg = "Item matrix is not of type numpy.ndarray"
    raise TypeError(msg)
  if items.ndim not in {1, 2}:
    msg = f"Item matrix has shape {items.shape}; it must be one item (1-D) or a matrix of items (2-D)"
    raise ValueError(msg)
  matrix = numpy.array(numpy.atleast_2d(items), dtype=float)
  n_columns = matrix.shape[1]
  if not 0 < n_columns < _N_COLUMNS:
    return matrix
  complete = numpy.tile([1.0, 0.0, 0.0, 1.0], (matrix.shape[0], 1))
  if n_columns == 1:
    complete[:, 1] = matrix[:, 0]
  else:
    complete[:, :n_columns] = matrix
  return complete


def _generated_names(n_items: int) -> list[str]:
  """Return ``item_`` followed by each index, zero-padded to the width of the last index."""
  width = len(str(n_items - 1))
  return [f"item_{item:0{width}d}" for item in range(n_items)]


def _index_names(names: Iterable[str], n_items: int) -> dict[str, int]:
  """Return each item's index by its name, after checking that ``names`` holds one non-empty, unique string per item.

  Parameters
  ----------
  names : iterable of str
      The names, in row order.
  n_items : int
      The number of items.

  Returns
  -------
  dict[str, int]
      Each name's index, in row order.

  Raises
  ------
  TypeError
      If ``names`` is a string, or holds a value that is not one.
  ValueError
      If ``names`` does not hold ``n_items`` names, or holds an empty or repeated one.
  """
  if isinstance(names, str):
    msg = f"names is the string {names!r}; pass one name per item, such as a list of strings"
    raise TypeError(msg)
  given: tuple[object, ...] = tuple(names)
  if len(given) != n_items:
    msg = f"len(names) is {len(given)}, for {n_items} items; names must hold one name per item"
    raise ValueError(msg)
  index_by_name: dict[str, int] = {}
  for item, name in enumerate(given):
    if not isinstance(name, str):
      msg = f"names[{item}] is {name!r}; item names must be strings"
      raise TypeError(msg)
    if not name:
      msg = f"names[{item}] is ''; item names must be non-empty"
      raise ValueError(msg)
    if name in index_by_name:
      msg = f"names[{item}] is {name!r}, as is names[{index_by_name[name]}]; item names must be unique"
      raise ValueError(msg)
    # a plain str, so a name from a NumPy array does not print as np.str_('q1')
    index_by_name[str(name)] = item
  return index_by_name


def _read_csv(path: Path) -> tuple[FloatArray, list[str] | None]:
  """Return the n x 4 item matrix of a bank's CSV file, and its names, or None without a name column.

  Parameters
  ----------
  path : pathlib.Path
      The file, in the format of :py:meth:`ItemBank.from_csv`.

  Returns
  -------
  tuple[numpy.ndarray, list[str] or None]
      The item matrix, with the defaults of the missing parameters, and the names.

  Raises
  ------
  ValueError
      If the file is empty, its header is not a bank's, or a row does not hold one number per
      parameter column.
  """
  # utf-8-sig drops the byte order mark that Excel writes at the start of a UTF-8 CSV file
  with path.open(encoding="utf-8-sig", newline="") as file:
    reader = csv.reader(file)
    header = next(reader, None)
    if header is None:
      msg = f"{path} is empty; a bank's CSV file starts with a header row naming its columns"
      raise ValueError(msg)
    name_position, positions = _read_header(header, path)
    rows = [(reader.line_num, row) for row in reader]
  while rows and not rows[-1][1]:  # blank lines at the end of the file, as editors leave
    rows.pop()
  items: list[list[float]] = []
  names: list[str] = []
  for line, row in rows:
    # a blank line before the last item has no values, and fails here rather than drop an item
    if len(row) != len(header):
      msg = (
        f"{path}, line {line}: {len(row)} values for {len(header)} columns; "
        "each row holds one value per column of the header"
      )
      raise ValueError(msg)
    items.append(_read_parameters(row, positions, f"{path}, line {line}"))
    if name_position is not None:
      names.append(row[name_position])
  return numpy.array(items, dtype=float).reshape(-1, _N_COLUMNS), None if name_position is None else names


def _read_header(header: list[str], path: Path) -> tuple[int | None, dict[str, int]]:
  """Return the position of the name column, or None, and each parameter column's position by its name.

  Parameters
  ----------
  header : list[str]
      The first row of the file.
  path : pathlib.Path
      The file, for the error messages.

  Returns
  -------
  tuple[int or None, dict[str, int]]
      The position of the name column and those of the parameter columns, which include ``b``.

  Raises
  ------
  ValueError
      If the header names a column that is neither a parameter nor the name column, names a
      parameter twice, has two name columns, or has no ``b``.
  """
  name_position: int | None = None
  positions: dict[str, int] = {}
  for position, column in enumerate(header):
    if column in _CSV_NAME_HEADERS:
      if name_position is not None:
        msg = f"{path} has two name columns, {header[name_position]!r} and {column!r}"
        raise ValueError(msg)
      name_position = position
    elif column in _CSV_PARAMETERS:
      if column in positions:
        msg = f"{path} has two {column!r} columns"
        raise ValueError(msg)
      positions[column] = position
    else:
      msg = (
        f"{path} has an unknown column {column!r}; its header names the columns a, b, c and d, and an optional "
        "name column headed 'name' or ''"
      )
      raise ValueError(msg)
  if "b" not in positions:
    msg = f"{path} has no 'b' column; every item needs its difficulty b"
    raise ValueError(msg)
  return name_position, positions


def _read_parameters(row: list[str], positions: dict[str, int], where: str) -> list[float]:
  """Return one item's [a, b, c, d] from a row, with the defaults of the columns the file lacks.

  Parameters
  ----------
  row : list[str]
      The row's values.
  positions : dict[str, int]
      Each parameter column's position in the row, by its name.
  where : str
      The file and line, for the error message.

  Returns
  -------
  list[float]
      The item's parameters.

  Raises
  ------
  ValueError
      If a parameter's value is not a number in the format of the file.
  """
  parameters = dict(_CSV_DEFAULTS)
  for column, position in positions.items():
    value = row[position]
    # float() also takes " 1.5", "1_000", "inf" and digits of other scripts
    if not _CSV_NUMBER.fullmatch(value):
      msg = f"{where}, column {column!r}: {value!r} is not a number"
      raise ValueError(msg)
    parameters[column] = float(value)
  return [parameters[column] for column in _CSV_PARAMETERS]


def _validate(items: FloatArray, names: tuple[str, ...]) -> None:
  r"""Check that an item matrix is :math:`n \times 4` with at least one item and valid parameters.

  Every parameter must be finite, with :math:`a > 0` and :math:`0 \leq c < d \leq 1`.

  Parameters
  ----------
  items : numpy.ndarray
      The item matrix to validate.
  names : tuple[str, ...]
      The items' names, which the message gives with their indices.

  Raises
  ------
  ValueError
      If the item matrix is not :math:`n \times 4`, has no items, or has a parameter that is NaN,
      infinite or out of its range. The message gives every rule broken, separated by ``"; "``, each
      with the first items that break it.
  """
  if items.shape[1:] != (_N_COLUMNS,):
    msg = f"Item matrix has shape {items.shape}; it must be 2-D with exactly 4 columns: a, b, c and d"
    raise ValueError(msg)
  if items.shape[0] == 0:
    msg = "Item matrix has no items"
    raise ValueError(msg)
  errors = [f"There are items with {rule}: {listed(rows, names)}" for rule, rows in _violations(items)]
  if errors:
    raise ValueError("; ".join(errors))


def _printed_parameters(items: FloatArray) -> tuple[list[int], str]:
  """Return the columns of an item matrix that a printed table shows, and a note naming those it leaves out.

  A guessing parameter of 0 and an upper asymptote of 1 for every item, NaN aside, are left out; a column of NaN
  alone is shown.

  Parameters
  ----------
  items : numpy.ndarray
      The item matrix, one row ``[a, b, c, d]`` per item.

  Returns
  -------
  tuple[list[int], str]
      The indices of the columns shown, and a note such as `` (c = 0 and d = 1 for every item)``, or ``""``.
  """
  left = [
    column
    for column, default in _PRINTED_DEFAULTS.items()
    if numpy.any(items[:, column] == default)
    and numpy.all((items[:, column] == default) | numpy.isnan(items[:, column]))
  ]
  defaults = " and ".join(f"{_CSV_PARAMETERS[column]} = {_PRINTED_DEFAULTS[column]:g}" for column in left)
  return [column for column in range(_N_COLUMNS) if column not in left], (
    f" ({defaults} for every item)" if left else ""
  )


def _violations(items: FloatArray) -> list[tuple[str, IntArray]]:
  r"""Return each rule of a valid item that rows of an :math:`n \times 4` matrix break, with the rows that break it.

  Parameters
  ----------
  items : numpy.ndarray
      The item matrix.

  Returns
  -------
  list[tuple[str, numpy.ndarray]]
      Each rule of :py:class:`ItemBank` that some row breaks: every parameter finite, with :math:`a > 0` and
      :math:`0 \leq c < d \leq 1`, as the text of the violation, with the indices of the rows that break it. A matrix
      of valid items gives an empty list.
  """
  a, c, d = items[:, 0], items[:, 2], items[:, 3]
  rules = (
    (~numpy.isfinite(items).all(axis=1), "NaN or infinite parameters"),
    (a <= 0, "discrimination <= 0"),
    (c < 0, "pseudo-guessing < 0"),
    (c > 1, "pseudo-guessing > 1"),
    (d > 1, "upper asymptote > 1"),
    (d < 0, "upper asymptote < 0"),
    (c >= d, "pseudo-guessing >= upper asymptote"),
  )
  return [(rule, numpy.flatnonzero(violated)) for violated, rule in rules if violated.any()]


def _detect_model(items: FloatArray) -> IrtModel:
  """Return the simplest logistic model that fits every item of an n x 4 matrix.

  Parameters
  ----------
  items : numpy.ndarray
      The item matrix.

  Returns
  -------
  IrtModel
      ``PL4`` if an upper asymptote is not 1, else ``PL3`` if a guessing parameter is not 0,
      else ``PL2`` if the discriminations differ, else ``PL1``.
  """
  if any(items[:, 3] != 1):
    return IrtModel.PL4
  if any(items[:, 2] != 0):
    return IrtModel.PL3
  if len(set(items[:, 0])) > 1:
    return IrtModel.PL2
  return IrtModel.PL1
