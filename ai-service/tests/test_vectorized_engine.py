import numpy as np
import pytest

from navy_ai.vectorized_engine import (
    normalize_embeddings,
    cosine_similarity_matrix,
    relu,
    sigmoid,
    softmax,
    dense_forward,
    fit_linear_regression,
    predict_linear_regression
)


def test_normalize_embeddings():

    result = normalize_embeddings([
        [3, 4],
        [5, 12]
    ])

    np.testing.assert_allclose(
        np.linalg.norm(result, axis=1),
        [1, 1]
    )


def test_zero_embedding():

    with pytest.raises(ValueError):

        normalize_embeddings([[0, 0]])


def test_cosine_similarity_matrix():

    result = cosine_similarity_matrix(
        [[1, 0], [0, 1]],
        [[1, 0], [0, 1]]
    )

    np.testing.assert_allclose(
        result,
        [[1, 0], [0, 1]]
    )


def test_opposite_embeddings():

    result = cosine_similarity_matrix(
        [[1, 0]],
        [[-1, 0]]
    )

    assert result[0, 0] == pytest.approx(-1)


def test_incompatible_embeddings():

    with pytest.raises(ValueError):

        cosine_similarity_matrix(
            [[1, 2]],
            [[1, 2, 3]]
        )


def test_relu():

    np.testing.assert_array_equal(
        relu([-2, 0, 3]),
        [0, 0, 3]
    )


def test_sigmoid():

    assert sigmoid([0])[0] == pytest.approx(0.5)


def test_sigmoid_numerical_stability():

    result = sigmoid([-1000, 0, 1000])

    np.testing.assert_allclose(
        result,
        [0, 0.5, 1]
    )


def test_softmax():

    result = softmax([
        [1, 2, 3],
        [4, 5, 6]
    ])

    np.testing.assert_allclose(
        result.sum(axis=1),
        [1, 1]
    )


def test_softmax_large_logits():

    result = softmax([
        [1000, 1001, 1002]
    ])

    assert np.all(np.isfinite(result))

    assert result.sum() == pytest.approx(1)


def test_dense_forward_linear():

    result = dense_forward(
        inputs=[[1, 2]],
        weights=[[3, 4], [5, 6]],
        biases=[1, 2],
        activation="linear"
    )

    np.testing.assert_allclose(
        result,
        [[14, 18]]
    )


def test_dense_forward_relu():

    result = dense_forward(
        inputs=[[1, 2]],
        weights=[[-1], [-1]],
        biases=[0],
        activation="relu"
    )

    np.testing.assert_array_equal(
        result,
        [[0]]
    )


def test_invalid_dense_dimensions():

    with pytest.raises(ValueError):

        dense_forward(
            [[1, 2]],
            [[1]],
            [0]
        )


def test_invalid_bias_dimensions():

    with pytest.raises(ValueError):

        dense_forward(
            [[1, 2]],
            [[1], [2]],
            [0, 1]
        )


def test_invalid_activation():

    with pytest.raises(ValueError):

        dense_forward(
            [[1, 2]],
            [[1], [2]],
            [0],
            activation="unknown"
        )


def test_linear_regression():

    weights, intercept = fit_linear_regression(
        [[1], [2], [3], [4]],
        [5, 8, 11, 14]
    )

    np.testing.assert_allclose(
        weights,
        [3]
    )

    assert intercept == pytest.approx(2)


def test_linear_prediction():

    result = predict_linear_regression(
        [[6], [7]],
        [3],
        2
    )

    np.testing.assert_allclose(
        result,
        [20, 23]
    )


def test_invalid_target_count():

    with pytest.raises(ValueError):

        fit_linear_regression(
            [[1], [2]],
            [5]
        )


def test_invalid_prediction_dimensions():

    with pytest.raises(ValueError):

        predict_linear_regression(
            [[1, 2]],
            [3],
            2
        )