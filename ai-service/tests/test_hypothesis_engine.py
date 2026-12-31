import numpy as np
import pytest

from navy_ai.hypothesis_engine import (
    HypothesisEngine
)


def test_linear_single_feature():

    result = HypothesisEngine.linear(
        [[1], [2], [3]],
        [2],
        1
    )

    np.testing.assert_allclose(
        result,
        [3, 5, 7]
    )


def test_linear_multiple_features():

    result = HypothesisEngine.linear(
        [[2, 1], [4, 0], [6, 1]],
        [100, 50],
        20
    )

    np.testing.assert_allclose(
        result,
        [270, 420, 670]
    )


def test_linear_multiple_outputs():

    result = HypothesisEngine.linear(
        [[1, 2]],
        [[1, 2], [3, 4]],
        [1, 2]
    )

    np.testing.assert_allclose(
        result,
        [[8, 12]]
    )


def test_invalid_feature_dimensions():

    with pytest.raises(ValueError):

        HypothesisEngine.linear(
            [1, 2],
            [1, 2]
        )


def test_invalid_weight_dimensions():

    with pytest.raises(ValueError):

        HypothesisEngine.linear(
            [[1, 2]],
            [1]
        )


def test_invalid_bias_dimensions():

    with pytest.raises(ValueError):

        HypothesisEngine.linear(
            [[1, 2]],
            [1, 2],
            [1, 2]
        )


def test_sigmoid_zero():

    result = HypothesisEngine.sigmoid(
        [0]
    )

    assert result[0] == pytest.approx(0.5)


def test_sigmoid_extreme_values():

    result = HypothesisEngine.sigmoid(
        [-1000, 0, 1000]
    )

    np.testing.assert_allclose(
        result,
        [0, 0.5, 1]
    )


def test_sigmoid_monotonic():

    result = HypothesisEngine.sigmoid(
        [-3, -1, 0, 1, 3]
    )

    assert (np.diff(result) > 0).all()


def test_softmax_probability_sum():

    result = HypothesisEngine.softmax(
        [[1, 2, 3], [4, 5, 6]]
    )

    np.testing.assert_allclose(
        result.sum(axis=1),
        [1, 1]
    )


def test_softmax_extreme_logits():

    result = HypothesisEngine.softmax(
        [[1000, 1001, 1002]]
    )

    assert np.isfinite(result).all()

    assert result.sum() == pytest.approx(1)


def test_softmax_translation_invariance():

    first = HypothesisEngine.softmax(
        [[1, 2, 3]]
    )

    second = HypothesisEngine.softmax(
        [[101, 102, 103]]
    )

    np.testing.assert_allclose(
        first,
        second
    )


def test_softmax_invalid_dimensions():

    with pytest.raises(ValueError):

        HypothesisEngine.softmax(
            [1, 2, 3]
        )


def test_binary_probabilities():

    result = (
        HypothesisEngine.binary_probabilities(
            [[1], [2]],
            [1],
            -1
        )
    )

    assert result[0] == pytest.approx(0.5)

    assert result[1] > 0.5


def test_multiclass_probabilities():

    result = (
        HypothesisEngine.multiclass_probabilities(
            [[1, 2]],
            [[1, 2, 3], [2, 3, 4]],
            [0, 0, 0]
        )
    )

    assert result.shape == (1, 3)

    assert result.sum() == pytest.approx(1)


@pytest.mark.parametrize(
    "values",
    [[np.nan], [np.inf], [-np.inf], []]
)
def test_invalid_input(values):

    with pytest.raises(ValueError):

        HypothesisEngine.sigmoid(values)