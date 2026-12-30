import numpy as np
import pytest

from navy_ai.sklearn_compat import (
    create_l1_logistic_regression
)


def test_l1_model_can_fit():

    X = np.array([
        [-3.0, 0.0],
        [-2.0, 0.0],
        [-1.0, 0.0],
        [1.0, 0.0],
        [2.0, 0.0],
        [3.0, 0.0]
    ])

    y = np.array([
        0, 0, 0, 1, 1, 1
    ])

    model = create_l1_logistic_regression(
        regularization_c=10.0
    )

    model.fit(X, y)

    assert model.coef_.shape == (1, 2)

    assert abs(model.coef_[0, 0]) > 0


@pytest.mark.parametrize(
    "value",
    [0.0, -1.0, float("inf"), float("nan")]
)
def test_invalid_regularization(value):

    with pytest.raises(ValueError):

        create_l1_logistic_regression(
            regularization_c=value
        )