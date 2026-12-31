import numpy as np
import pytest

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    log_loss
)

from navy_ai.hypothesis_engine import (
    HypothesisEngine
)

from navy_ai.loss_function_engine import (
    LossFunctionEngine
)

from navy_ai.loss_models import (
    LossConfig,
    LossType
)


def test_mae():

    assert LossFunctionEngine.mae(
        [100, 200, 300],
        [120, 180, 350]
    ) == pytest.approx(30)


def test_mse():

    assert LossFunctionEngine.mse(
        [100, 200, 300],
        [120, 180, 350]
    ) == pytest.approx(1100)


def test_rmse():

    assert LossFunctionEngine.rmse(
        [100, 200, 300],
        [120, 180, 350]
    ) == pytest.approx(np.sqrt(1100))


def test_huber_small_error():

    assert LossFunctionEngine.huber(
        [0],
        [0.5],
        delta=1
    ) == pytest.approx(0.125)


def test_huber_large_error():

    assert LossFunctionEngine.huber(
        [0],
        [5],
        delta=1
    ) == pytest.approx(4.5)


def test_huber_example():

    assert LossFunctionEngine.huber(
        [100, 200, 300],
        [120, 180, 350],
        delta=10
    ) == pytest.approx(250)


def test_huber_invalid_delta():

    with pytest.raises(ValueError):

        LossFunctionEngine.huber(
            [1],
            [2],
            delta=0
        )


def test_binary_cross_entropy():

    result = (
        LossFunctionEngine.binary_cross_entropy(
            [1],
            [0.9]
        )
    )

    assert result == pytest.approx(
        -np.log(0.9)
    )


def test_binary_wrong_prediction():

    result = (
        LossFunctionEngine.binary_cross_entropy(
            [1],
            [0.01]
        )
    )

    assert result > 4


def test_binary_boundary_probabilities():

    result = (
        LossFunctionEngine.binary_cross_entropy(
            [1, 0],
            [0, 1]
        )
    )

    assert np.isfinite(result)


def test_binary_logits_equivalence():

    logits = np.array([
        -3, 0, 1, 4
    ])

    labels = [0, 1, 0, 1]

    probabilities = (
        HypothesisEngine.sigmoid(logits)
    )

    first = (
        LossFunctionEngine.binary_cross_entropy(
            labels,
            probabilities
        )
    )

    second = (
        LossFunctionEngine.binary_cross_entropy_from_logits(
            labels,
            logits
        )
    )

    assert first == pytest.approx(second)


def test_binary_extreme_correct_logits():

    result = (
        LossFunctionEngine.binary_cross_entropy_from_logits(
            [0, 1],
            [-1000, 1000]
        )
    )

    assert result == pytest.approx(0)


def test_binary_extreme_wrong_logits():

    result = (
        LossFunctionEngine.binary_cross_entropy_from_logits(
            [1, 0],
            [-1000, 1000]
        )
    )

    assert result == pytest.approx(1000)


def test_invalid_binary_label():

    with pytest.raises(ValueError):

        LossFunctionEngine.binary_cross_entropy(
            [2],
            [0.5]
        )


def test_invalid_binary_probability():

    with pytest.raises(ValueError):

        LossFunctionEngine.binary_cross_entropy(
            [1],
            [1.5]
        )


def test_categorical_cross_entropy():

    result = (
        LossFunctionEngine.categorical_cross_entropy(
            [2],
            [[0.1, 0.2, 0.7]]
        )
    )

    assert result == pytest.approx(
        -np.log(0.7)
    )


def test_categorical_logits_equivalence():

    logits = [
        [1, 2, 3],
        [3, 2, 1]
    ]

    actual = [2, 0]

    probabilities = (
        HypothesisEngine.softmax(logits)
    )

    first = (
        LossFunctionEngine.categorical_cross_entropy(
            actual,
            probabilities
        )
    )

    second = (
        LossFunctionEngine.categorical_cross_entropy_from_logits(
            actual,
            logits
        )
    )

    assert first == pytest.approx(second)


def test_categorical_extreme_logits():

    result = (
        LossFunctionEngine.categorical_cross_entropy_from_logits(
            [0],
            [[1000, -1000]]
        )
    )

    assert result == pytest.approx(0)


def test_invalid_categorical_probability_sum():

    with pytest.raises(ValueError):

        LossFunctionEngine.categorical_cross_entropy(
            [0],
            [[0.5, 0.8]]
        )


def test_invalid_class_index():

    with pytest.raises(ValueError):

        LossFunctionEngine.categorical_cross_entropy(
            [3],
            [[0.1, 0.2, 0.7]]
        )


def test_noninteger_class_index():

    with pytest.raises(ValueError):

        LossFunctionEngine.categorical_cross_entropy(
            [0.5],
            [[0.1, 0.2, 0.7]]
        )


@pytest.mark.parametrize(
    "actual,predicted",
    [
        ([], []),
        ([1, 2], [1]),
        ([np.nan], [1]),
        ([1], [np.inf]),
        ([[1]], [[1]])
    ]
)
def test_invalid_regression_inputs(
    actual,
    predicted
):

    with pytest.raises(ValueError):

        LossFunctionEngine.mse(
            actual,
            predicted
        )


def test_mae_matches_sklearn():

    actual = [10, 20, 30]

    predicted = [11, 18, 35]

    assert LossFunctionEngine.mae(
        actual,
        predicted
    ) == pytest.approx(
        mean_absolute_error(
            actual,
            predicted
        )
    )


def test_mse_matches_sklearn():

    actual = [10, 20, 30]

    predicted = [11, 18, 35]

    assert LossFunctionEngine.mse(
        actual,
        predicted
    ) == pytest.approx(
        mean_squared_error(
            actual,
            predicted
        )
    )


def test_bce_matches_sklearn():

    actual = [0, 1, 0, 1]

    probabilities = [
        0.1, 0.9, 0.2, 0.8
    ]

    expected = log_loss(
        actual,
        probabilities,
        labels=[0, 1]
    )

    assert (
        LossFunctionEngine.binary_cross_entropy(
            actual,
            probabilities
        )
    ) == pytest.approx(expected)


def test_evaluate_report():

    engine = LossFunctionEngine(
        LossConfig(
            loss_type=LossType.MSE
        )
    )

    report = engine.evaluate(
        [1, 2, 3],
        [2, 3, 4]
    )

    assert report.sample_count == 3

    assert report.loss == pytest.approx(1)

    assert report.loss_type == LossType.MSE


def test_invalid_loss_configuration():

    with pytest.raises(ValueError):

        LossConfig(
            loss_type=LossType.HUBER,
            delta=-1
        )


def test_invalid_epsilon():

    with pytest.raises(ValueError):

        LossFunctionEngine.binary_cross_entropy(
            [1],
            [0.5],
            epsilon=0
        )