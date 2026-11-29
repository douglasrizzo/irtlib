"""Tests for the plots that screen a response matrix in irtlib.plot."""

from collections.abc import Callable

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.axes import Axes
from matplotlib.patches import Rectangle

from irtlib.ability import NumberCorrectEstimates, number_correct_eap
from irtlib.plot import item_statistics, number_correct_histogram, rest_score_curve
from irtlib.quadrature import QuadratureGrid

NAN = np.nan
# Six examinees, three items. Item 0's rest scores, the correct responses to items 1 and 2: 2, 2, 1, 0, -, 1, the fifth
# examinee not answering item 0 and the sixth not answering item 1. At rest score 0, 0 of 1 is correct; at 1, 2 of 2;
# at 2, 1 of 2. The numbers correct are 3, 2, 2, 0, 1, 2.
RESPONSES = np.array([
  [1, 1, 1],
  [0, 1, 1],
  [1, 1, 0],
  [0, 0, 0],
  [NAN, 1, 0],
  [1, NAN, 1],
])


def _bars(ax: Axes) -> list[tuple[float, float]]:
  """Return each bar's centre and height."""
  bars = [patch for patch in ax.patches if isinstance(patch, Rectangle)]
  return [(bar.get_x() + bar.get_width() / 2, bar.get_height()) for bar in bars]


class TestNumberCorrectHistogram:
  """Tests for number_correct_histogram()."""

  def test_number_correct_histogram_counts_the_examinees_at_each_number_correct(self) -> None:
    """The numbers correct 3, 2, 2, 0, 1 and 2 give one bar at each of 0 to 3, of heights 1, 1, 3 and 1.

    Fails if a missing response counts as correct or makes its examinee's score NaN, or if the bars are shares.
    """
    ax = number_correct_histogram(RESPONSES)

    assert _bars(ax) == [(0.0, 1), (1.0, 1), (2.0, 3), (3.0, 1)]
    assert (ax.get_xlabel(), ax.get_ylabel()) == ("Number correct", "Examinees")

  def test_number_correct_histogram_draws_every_number_correct(self) -> None:
    """With one examinee at 0 and one at 2 of 3 items, the bars at 1 and at 3 are drawn empty.

    Fails if the bars stop at the highest number correct anyone got, so that the empty top of the scale does not show,
    or skip a number nobody got.
    """
    ax = number_correct_histogram(np.array([[0, 0, 0], [1, 1, 0]]), label="form A")

    assert _bars(ax) == [(0.0, 1), (1.0, 0), (2.0, 1), (3.0, 0)]
    assert ax.get_legend_handles_labels()[1] == ["form A"]

  @pytest.mark.parametrize(
    ("shape", "message"),
    [((0, 3), "responses has no rows"), ((4, 0), "responses has no columns")],
    ids=["no-examinees", "no-items"],
  )
  def test_number_correct_histogram_rejects_a_matrix_without_examinees_or_items_before_drawing(
    self, shape: tuple[int, int], message: str
  ) -> None:
    """A response matrix with no rows, or no columns, raises before any figure exists.

    Fails if an empty histogram is drawn, or one bar at 0 for a test of no items, or a figure is left open behind the
    error.
    """
    with pytest.raises(ValueError, match=message):
      number_correct_histogram(np.zeros(shape))
    assert plt.get_fignums() == []

  def test_number_correct_histogram_ticks_no_number_past_the_items(self) -> None:
    """On a 20-item test the x axis runs from -0.5 to 20.5, so that it ticks no whole number past 20.

    Fails if matplotlib's margins stretch the axis to 21 or beyond, where a tick names a number correct nobody can get.
    """
    ax = number_correct_histogram(np.ones((3, 20)))
    ax.figure.canvas.draw()

    assert ax.get_xlim() == (-0.5, 20.5)
    assert max(tick for tick in ax.get_xticks() if ax.get_xlim()[0] <= tick <= ax.get_xlim()[1]) <= 20

  def test_number_correct_histogram_draws_the_counts_a_model_expects(self) -> None:
    """Six examinees and a Rasch item at 0 under a symmetric prior expect 3 at each number correct, dotted in black.

    The item's numbers correct 0 and 1 have probability 1/2 each on a grid symmetric about 0. Fails if the expected
    counts are drawn as probabilities, or times another number than the examinees, or in the bars' colour, or if the
    series are left unlabelled.
    """
    expected = number_correct_eap(np.array([[1.0, 0.0, 0.0, 1.0]]), grid=QuadratureGrid.uniform(5, -1.0, 1.0))
    ax = number_correct_histogram(np.array([[1], [1], [0], [1], [0], [1]]), expected=expected)
    (line,) = ax.get_lines()

    assert _bars(ax) == [(0.0, 2), (1.0, 4)]
    np.testing.assert_allclose(np.asarray(line.get_xydata()), [[0, 3.0], [1, 3.0]])
    assert line.get_color() == ax.spines["bottom"].get_edgecolor()
    assert ax.get_legend_handles_labels()[1] == ["Expected", "Observed"]

  @pytest.mark.parametrize(
    ("responses", "probability", "message"),
    [
      (RESPONSES, np.full(4, 0.25), r"responses\[4, 0\] is missing; the counts a model expects are of examinees who"),
      (
        RESPONSES[:4],
        np.full(3, 1 / 3),
        "expected has the probabilities of 3 numbers correct, and responses has 3 items",
      ),
    ],
    ids=["missing-response", "other-items"],
  )
  def test_number_correct_histogram_rejects_expected_counts_that_do_not_fit_before_drawing(
    self, responses: np.ndarray, probability: np.ndarray, message: str
  ) -> None:
    """Expected counts with missing responses, or for another number of items, raise before any figure exists.

    Fails if an examinee with a missing response is counted against a model of examinees who answered every item, or
    if counts of other items are drawn against these, or if a figure is left open behind the error.
    """
    expected = NumberCorrectEstimates(np.zeros(probability.size), np.ones(probability.size), probability)
    with pytest.raises(ValueError, match=message):
      number_correct_histogram(responses, expected=expected)
    assert plt.get_fignums() == []


class TestRestScoreCurve:
  """Tests for rest_score_curve()."""

  def test_rest_score_curve_draws_the_proportion_correct_at_each_rest_score(self) -> None:
    """Item 0 is correct for 0 of 1 examinee at rest score 0, 2 of 2 at 1 and 1 of 2 at 2, named item_0.

    Fails if the item's own response counts in its score, if an examinee who did not answer the item counts, if a
    missing response to another item drops its examinee or counts as correct, or if the item goes unnamed.
    """
    ax = rest_score_curve(RESPONSES, 0)
    (line,) = ax.get_lines()

    np.testing.assert_array_equal(np.asarray(line.get_xydata()), [[0, 0.0], [1, 1.0], [2, 0.5]])
    assert line.get_label() == "item_0"
    assert (ax.get_xlabel(), ax.get_ylabel()) == ("Rest score", "Proportion correct")

  def test_rest_score_curve_leaves_out_rest_scores_nobody_has(self) -> None:
    """Item 2's rest scores are 2, 1, 2, 0, 1 and 1: 0 of 1 correct at 0, 2 of 3 at 1 and 1 of 2 at 2.

    Of the first, third and fourth examinees, at rest scores 2, 2 and 0, nobody has rest score 1, which gets no point.
    Fails if a rest score with no examinee is drawn at 0, or as NaN that breaks the line, or if the label given is
    ignored.
    """
    (line,) = rest_score_curve(RESPONSES, 2, label="third").get_lines()
    (sparse,) = rest_score_curve(RESPONSES[[0, 2, 3]], 2).get_lines()

    np.testing.assert_allclose(np.asarray(line.get_xydata()), [[0, 0.0], [1, 2 / 3], [2, 0.5]])
    assert line.get_label() == "third"
    np.testing.assert_allclose(np.asarray(sparse.get_xydata()), [[0, 0.0], [2, 0.5]])

  def test_rest_score_curve_smooth_is_the_kernel_regression_of_two_groups(self) -> None:
    """Two examinees at rest score 0, both wrong, and two at 2, both right, smooth to logistic(2 (x - 1) / h^2).

    The Gaussian kernel's weights at x are exp(-x^2 / 2h^2) and exp(-(x - 2)^2 / 2h^2), whose ratio gives the logistic;
    the bandwidth is h = 1.06 sqrt(4 / 3) 4^(-1/5), the rest scores' sample standard deviation being sqrt(4 / 3). Fails
    if the smooth uses another kernel, another bandwidth, the population standard deviation, or weighs the rest scores
    in place of the examinees, or spans another range than 0 to 2, the rest scores the examinees have.
    """
    responses = np.array([[0, 0, 0, 0], [0, 0, 0, 0], [1, 1, 1, 0], [1, 1, 1, 0]])
    ax = rest_score_curve(responses, 0, smooth=True)
    _, smooth = ax.get_lines()
    x, y = np.asarray(smooth.get_xdata()), np.asarray(smooth.get_ydata())
    h_squared = 1.06**2 * (4 / 3) * 4 ** (-2 / 5)

    assert (x[0], x[-1]) == (0.0, 2.0)
    np.testing.assert_allclose(y, 1 / (1 + np.exp(-2 * (x - 1) / h_squared)))

  def test_rest_score_curve_smooth_sums_over_every_examinee(self) -> None:
    """On item 0 of the six examinees, the smooth equals the kernel regression summed examinee by examinee.

    The five who answered item 0 have rest scores 2, 2, 1, 0 and 1 and responses 1, 0, 1, 0 and 1. Fails if the smooth
    counts each rest score once rather than each examinee, or counts an examinee who did not answer the item.
    """
    rest, correct = np.array([2.0, 2.0, 1.0, 0.0, 1.0]), np.array([1.0, 0.0, 1.0, 0.0, 1.0])
    bandwidth = 1.06 * rest.std(ddof=1) * rest.size ** (-1 / 5)

    _, smooth = rest_score_curve(RESPONSES, 0, smooth=True).get_lines()
    x = np.asarray(smooth.get_xdata())
    weights = np.exp(-0.5 * ((x[:, np.newaxis] - rest) / bandwidth) ** 2)

    np.testing.assert_allclose(np.asarray(smooth.get_ydata()), weights @ correct / weights.sum(axis=1))

  def test_rest_score_curve_smooth_takes_the_label_and_leaves_the_dots_unjoined(self) -> None:
    """With smooth, the dots stand alone and the smooth, in their colour, carries the item's label.

    Fails if the dots are still joined, so that two curves overlap, if the smooth takes the next colour, or if the
    legend names the dots and the smooth twice.
    """
    ax = rest_score_curve(RESPONSES, 0, smooth=True)
    dots, smooth = ax.get_lines()

    assert dots.get_linestyle() == "None"
    assert smooth.get_color() == dots.get_color()
    assert ax.get_legend_handles_labels()[1] == ["item_0"]

  def test_rest_score_curve_smooth_rejects_a_single_rest_score_before_drawing(self) -> None:
    """Rest scores that all take one value leave nothing to smooth, and raise before any figure exists.

    Fails if the smooth divides by a bandwidth of 0, or a figure is left open behind the error.
    """
    with pytest.raises(
      ValueError, match="the rest scores of item 0 take the single value 1; there is nothing to smooth"
    ):
      rest_score_curve(np.array([[1, 1], [0, 1]]), 0, smooth=True)
    assert plt.get_fignums() == []

  @pytest.mark.parametrize(
    ("responses", "item", "error", "message"),
    [
      (RESPONSES, 3, ValueError, r"item is 3; item positions must be between 0 and 2"),
      (RESPONSES, -1, ValueError, r"item is -1; item positions must be between 0 and 2"),
      (RESPONSES, 1.0, TypeError, r"item is 1.0; item positions must be integers"),
      (np.array([[NAN, 1.0], [NAN, 0.0]]), 0, ValueError, "no examinee answered item 0"),
      (np.array([1, 0]), 0, ValueError, r"responses must be a matrix"),
    ],
    ids=["past-the-items", "negative", "float", "unanswered", "vector"],
  )
  def test_rest_score_curve_rejects_bad_input_before_drawing(
    self, responses: np.ndarray, item: object, error: type[Exception], message: str
  ) -> None:
    """An item that is not a column of the matrix, or that nobody answered, raises before any figure exists.

    Fails if a negative item is read from the end of the matrix, a float is truncated, an empty curve is drawn, or a
    figure is left open behind the error.
    """
    with pytest.raises(error, match=message):
      rest_score_curve(responses, item)  # ty: ignore[invalid-argument-type]
    assert plt.get_fignums() == []


class TestItemStatistics:
  """Tests for item_statistics()."""

  # Items 0 and 1 are each other's rest score, 1, 1, 0, 1 and 1, 1, 0, 0, whose correlation is 1 / sqrt(3); item 2,
  # correct for everyone, has no correlation.
  RESPONSES = np.array([[1, 1, 1], [1, 1, 1], [0, 0, 1], [1, 0, 1]])

  def test_item_statistics_draws_each_items_correlation_against_its_proportion_correct(self) -> None:
    """Items 0 and 1 are at (0.75, 1 / sqrt(3)) and (0.5, 1 / sqrt(3)), and item 2, with no correlation, is left out.

    Fails if the axes are swapped, if the item's correlation with the total score is drawn in place of the rest score,
    or if an item whose correlation is NaN is drawn at a value.
    """
    ax = item_statistics(self.RESPONSES, label="form A")
    (dots,) = ax.get_lines()

    np.testing.assert_allclose(np.asarray(dots.get_xydata()), [[0.75, 1 / np.sqrt(3)], [0.5, 1 / np.sqrt(3)]])
    assert (ax.get_xlabel(), ax.get_ylabel()) == ("Proportion correct", "Item-rest correlation")
    assert dots.get_label() == "form A"

  def test_item_statistics_rejects_responses_without_a_correlation_before_drawing(self) -> None:
    """One examinee gives no item a correlation, which raises before any figure exists.

    Fails if an empty plot is drawn, or a figure is left open behind the error.
    """
    with pytest.raises(ValueError, match="no item has both a proportion correct and an item-rest correlation"):
      item_statistics(np.array([[1, 0, 1]]))
    assert plt.get_fignums() == []


_DRAW: dict[str, Callable[[Axes, str], Axes]] = {
  "number_correct_histogram": lambda ax, title: number_correct_histogram(RESPONSES, ax=ax, title=title),
  "rest_score_curve": lambda ax, title: rest_score_curve(RESPONSES, 0, ax=ax, title=title),
  "item_statistics": lambda ax, title: item_statistics(TestItemStatistics.RESPONSES, ax=ax, title=title),
}


@pytest.mark.parametrize("name", list(_DRAW))
def test_screening_plot_draws_on_the_given_axes_with_the_title(name: str) -> None:
  """Each plot draws on the axes it is given, sets the title there and returns those axes, with no other axes.

  Fails if a function opens a figure of its own despite ``ax``, ignores ``title``, or returns other axes than the
  caller's.
  """
  figure, ax = plt.subplots()

  assert _DRAW[name](ax, "A title") is ax
  assert ax.get_title() == "A title"
  assert figure.axes == [ax]
  assert plt.get_fignums() == [figure.number]
