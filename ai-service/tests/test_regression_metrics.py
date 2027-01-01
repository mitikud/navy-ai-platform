import numpy as np
import pytest

from navy_ai.regression_metrics import (
    RegressionMetricsEngine
)


def test_perfect_predictions():

    metrics = RegressionMetricsEngine.evaluate(
        [1, 2, 3, 4],
        [1, 2, 3, 4],
        feature_count=1
    )

    assert metrics.mae == 0

    assert metrics.mse == 0

    assert metrics.rmse == 0

    assert metrics.r_squared == 1

    assert metrics.adjusted_r_squared == 1


def test_mae():

    assert RegressionMetricsEngine.mae(
        [1, 2, 3],
        [2, 4, 6]
    ) == pytest.approx(2)


def test_mse():

    assert RegressionMetricsEngine.mse(
        [1, 2, 3],
        [2, 4, 6]
    ) == pytest.approx(14 / 3)


def test_rmse():

    assert RegressionMetricsEngine.rmse(
        [1, 2, 3],
        [2, 4, 6]
    ) == pytest.approx(np.sqrt(14 / 3))


def test_negative_r_squared():

    score = RegressionMetricsEngine.r_squared(
        [1, 2, 3],
        [10, 10, 10]
    )

    assert score < 0


def test_mean_baseline():

    score = RegressionMetricsEngine.r_squared(
        [1, 2, 3],
        [2, 2, 2]
    )

    assert score == pytest.approx(0)


def test_constant_target():

    assert RegressionMetricsEngine.r_squared(
        [5, 5, 5],
        [4, 5, 6]
    ) is None


def test_adjusted_r_squared():

    metrics = RegressionMetricsEngine.evaluate(
        [1, 2, 3, 4, 5],
        [1, 2, 3, 4, 4],
        feature_count=1
    )

    assert metrics.r_squared == pytest.approx(0.9)

    assert metrics.adjusted_r_squared == (
        pytest.approx(1 - 0.1 * 4 / 3)
    )


def test_insufficient_adjusted_r_squared():

    metrics = RegressionMetricsEngine.evaluate(
        [1, 2, 3],
        [1, 2, 3],
        feature_count=2
    )

    assert metrics.adjusted_r_squared is None


def test_residuals():

    result = RegressionMetricsEngine.residuals(
        [10, 20, 30],
        [12, 18, 25]
    )

    np.testing.assert_array_equal(
        result,
        [-2, 2, 5]
    )


@pytest.mark.parametrize(
    "actual,predicted",
    [
        ([], []),
        ([1, 2], [1]),
        ([[1]], [[1]]),
        ([np.nan], [1]),
        ([1], [np.inf])
    ]
)
def test_invalid_data(actual, predicted):

    with pytest.raises(ValueError):

        RegressionMetricsEngine.evaluate(
            actual,
            predicted,
            feature_count=1
        )


def test_invalid_feature_count():

    with pytest.raises(ValueError):

        RegressionMetricsEngine.evaluate(
            [1, 2],
            [1, 2],
            feature_count=-1
        )