"""Synthetic checks for case-wise performance profile mathematics."""

import numpy as np
import pytest

from imitation.experiments.ftrl import performance_profiles as profiles


def test_relative_loss_uses_each_case_best_and_worst():
    scores = np.array([[2.0, 5.0, 6.0], [-5.0, -3.0, 5.0]])
    original = scores.copy()

    losses = profiles.relative_loss(scores)

    np.testing.assert_allclose(losses, [[1.0, 0.25, 0.0], [1.0, 0.8, 0.0]])
    np.testing.assert_array_equal(scores, original)


def test_relative_loss_two_methods_gives_binary_losses_for_82_cases():
    scores = np.tile([[0.9, 0.1], [0.2, 0.3]], (41, 1))

    losses = profiles.relative_loss(scores)

    np.testing.assert_array_equal(losses, np.tile([[0.0, 1.0], [1.0, 0.0]], (41, 1)))


def test_relative_loss_ties_use_only_absolute_row_spread():
    scores = [[0.0, 0.0], [0.0, 1e-12], [0.0, 2e-12], [1e6, 1e6 + 1e-6]]

    np.testing.assert_array_equal(
        profiles.relative_loss(scores),
        [[0.0, 0.0], [0.0, 0.0], [1.0, 0.0], [1.0, 0.0]],
    )
    np.testing.assert_array_equal(
        profiles.relative_loss([[0.0, 1e-12]], atol=0.0),
        [[1.0, 0.0]],
    )
    np.testing.assert_array_equal(
        profiles.relative_loss([[2.0, 2.5]], atol=0.5),
        [[0.0, 0.0]],
    )
    np.testing.assert_array_equal(profiles.relative_loss([[3.0], [-1.0]]), [[0], [0]])


def test_relative_loss_keeps_configurations_separate_after_seed_aggregation():
    seed_scores = np.array([[[0.0, 1.0], [0.8, 0.0]]])
    case_scores = np.concatenate((seed_scores.mean(axis=1), [[4.0, 5.0], [20, 10]]))

    np.testing.assert_array_equal(
        profiles.relative_loss(case_scores),
        [[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]],
    )
    with pytest.raises(ValueError, match="scores.*2D"):
        profiles.relative_loss(seed_scores)


def test_expert_shortfall_keeps_both_unclipped_tails_and_float_values():
    scores = np.array([[1.25, -0.5], [0.125, 0.375]])
    original = scores.copy()

    np.testing.assert_array_equal(
        profiles.expert_shortfall(scores),
        [[-0.25, 1.5], [0.875, 0.625]],
    )
    np.testing.assert_array_equal(scores, original)


@pytest.mark.parametrize("fraction", [False, True])
def test_empirical_cdf_returns_unique_values_and_inclusive_tied_counts(fraction):
    values = np.array([0.25, -0.5, 0.25, 1.5, 0.125])
    original = values.copy()

    x, y = profiles.empirical_cdf(values, fraction=fraction)

    np.testing.assert_array_equal(x, [-0.5, 0.125, 0.25, 1.5])
    expected = [0.2, 0.4, 0.8, 1.0] if fraction else [1, 2, 4, 5]
    np.testing.assert_array_equal(y, expected)
    np.testing.assert_array_equal(values, original)


def test_empirical_cdf_preserves_distinct_adjacent_float_values():
    adjacent = np.nextafter(0.25, 1.0)

    x, y = profiles.empirical_cdf([adjacent, 0.25])

    np.testing.assert_array_equal(x, [0.25, adjacent])
    np.testing.assert_array_equal(y, [1, 2])


@pytest.mark.parametrize("fraction", [False, True])
def test_empirical_cdf_thresholds_include_boundaries_and_repeated_thresholds(fraction):
    thresholds = [-1.0, -0.5, 0.0, 0.25, 0.25, 1.5, 2.0]

    x, y = profiles.empirical_cdf(
        [0.25, -0.5, 0.25, 1.5],
        thresholds,
        fraction=fraction,
    )

    np.testing.assert_array_equal(x, thresholds)
    expected = [0.0, 0.25, 0.25, 0.75, 0.75, 1.0, 1.0]
    if not fraction:
        expected = [0, 1, 1, 3, 3, 4, 4]
    np.testing.assert_array_equal(y, expected)


def test_empirical_cdf_default_thresholds_fraction_and_all_tied_values():
    x, y = profiles.empirical_cdf([0.5, 0.5, 0.5], fraction=True)

    np.testing.assert_array_equal(x, [0.5])
    np.testing.assert_array_equal(y, [1.0])


@pytest.mark.parametrize("helper", [profiles.relative_loss, profiles.expert_shortfall])
@pytest.mark.parametrize(
    "scores, message",
    [
        (1.0, "2D"),
        ([0.2, 0.5], "2D"),
        ([[[0.2, 0.5]]], "2D"),
        (np.empty((0, 2)), "nonempty"),
        (np.empty((2, 0)), "nonempty"),
        ([[np.nan, 1.0]], "finite"),
        ([[np.inf, 1.0]], "finite"),
        ([[-np.inf, 1.0]], "finite"),
        ([["invalid"]], "numeric"),
    ],
)
def test_score_helpers_reject_invalid_case_matrices(helper, scores, message):
    with pytest.raises(ValueError, match=f"scores.*{message}"):
        helper(scores)


@pytest.mark.parametrize("atol", [-1e-12, np.nan, np.inf, -np.inf])
def test_relative_loss_rejects_invalid_tolerance(atol):
    with pytest.raises(ValueError, match="atol.*finite.*nonnegative"):
        profiles.relative_loss([[0.0, 1.0]], atol=atol)


@pytest.mark.parametrize(
    "values, message",
    [
        (0.5, "1D"),
        ([[0.5, 1.0]], "1D"),
        ([], "nonempty"),
        ([0.0, np.nan], "finite"),
        ([np.inf], "finite"),
        ([-np.inf], "finite"),
        (["invalid"], "numeric"),
    ],
)
def test_empirical_cdf_rejects_invalid_values(values, message):
    with pytest.raises(ValueError, match=f"values.*{message}"):
        profiles.empirical_cdf(values)


@pytest.mark.parametrize(
    "thresholds, message",
    [
        (0.5, "1D"),
        ([[0.5]], "1D"),
        ([], "nonempty"),
        ([np.nan], "finite"),
        ([np.inf], "finite"),
        ([-np.inf], "finite"),
        ([1.0, 0.5], "nondecreasing"),
        (["invalid"], "numeric"),
    ],
)
def test_empirical_cdf_rejects_invalid_thresholds(thresholds, message):
    with pytest.raises(ValueError, match=f"thresholds.*{message}"):
        profiles.empirical_cdf([0.0, 0.5], thresholds)
