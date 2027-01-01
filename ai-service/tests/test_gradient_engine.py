import numpy as np
import pytest

from navy_ai.gradient_engine import (
    GradientEngine
)

from navy_ai.hypothesis_engine import (
    HypothesisEngine
)

from navy_ai.loss_function_engine import (
    LossFunctionEngine
)

from navy_ai.optimization_models import (
    ObjectiveType
)


def test_mse_gradient():

    X = [[1], [2], [3]]

    y = [2, 4, 6]

    dw, db = GradientEngine.mse_gradient(
        X, y, [0], 0
    )

    np.testing.assert_allclose(
        dw,
        [-56 / 3]
    )

    assert db == pytest.approx(-8)


def test_zero_mse_gradient():

    dw, db = GradientEngine.mse_gradient(
        [[1], [2], [3]],
        [3, 5, 7],
        [2],
        1
    )

    np.testing.assert_allclose(dw, [0])

    assert db == pytest.approx(0)


def test_binary_gradient():

    dw, db = (
        GradientEngine.binary_cross_entropy_gradient(
            [[0], [1]],
            [0, 1],
            [0],
            0
        )
    )

    np.testing.assert_allclose(dw, [-0.25])

    assert db == pytest.approx(0)


def test_gradient_norm():

    assert GradientEngine.gradient_norm(
        [3, 4]
    ) == pytest.approx(5)


def test_zero_gradient_norm():

    assert GradientEngine.gradient_norm(
        [0, 0]
    ) == 0


def test_gradient_clipping():

    result = GradientEngine.clip_gradient(
        [6, 8],
        5
    )

    np.testing.assert_allclose(
        result,
        [3, 4]
    )


def test_gradient_below_clip_limit():

    result = GradientEngine.clip_gradient(
        [1, 2],
        10
    )

    np.testing.assert_allclose(
        result,
        [1, 2]
    )


def test_invalid_clip_limit():

    with pytest.raises(ValueError):

        GradientEngine.clip_gradient(
            [1, 2],
            0
        )


def test_invalid_binary_labels():

    with pytest.raises(ValueError):

        GradientEngine.binary_cross_entropy_gradient(
            [[1], [2]],
            [0, 2],
            [0],
            0
        )


@pytest.mark.parametrize(
    "X,y",
    [
        ([1, 2], [1, 2]),
        ([[1], [2]], [1]),
        ([[1]], [[1]]),
        ([[np.nan]], [1]),
        ([[1]], [np.inf]),
        ([], [])
    ]
)
def test_invalid_data(X, y):

    with pytest.raises(ValueError):

        GradientEngine.validate_data(X, y)


@pytest.mark.parametrize(
    "objective",
    [
        ObjectiveType.MSE,
        ObjectiveType.BINARY_CROSS_ENTROPY
    ]
)
def test_numerical_gradient(objective):

    X = np.array([
        [0.2, 0.4],
        [0.5, 0.7],
        [0.9, 0.1]
    ])

    y = np.array([0., 1., 1.])

    parameters = np.array([
        0.3, -0.2, 0.1
    ])

    dw, db = GradientEngine.calculate(
        objective,
        X,
        y,
        parameters[:-1],
        parameters[-1]
    )

    analytical = np.concatenate([
        dw,
        [db]
    ])

    def loss(p):

        predictions = HypothesisEngine.linear(
            X, p[:-1], p[-1]
        )

        if objective == ObjectiveType.MSE:

            return LossFunctionEngine.mse(
                y, predictions
            )

        return (
            LossFunctionEngine
            .binary_cross_entropy_from_logits(
                y, predictions
            )
        )

    numerical = np.zeros_like(parameters)

    h = 1e-5

    for i in range(len(parameters)):

        plus = parameters.copy()

        minus = parameters.copy()

        plus[i] += h

        minus[i] -= h

        numerical[i] = (
            loss(plus) - loss(minus)
        ) / (2 * h)

    np.testing.assert_allclose(
        analytical,
        numerical,
        rtol=1e-5,
        atol=1e-7
    )