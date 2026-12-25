import numpy as np
import pytest

from navy_ai.numpy_engine import (
    add_vectors,
    create_matrix,
    create_vector,
    dot_product,
    multiply_matrices,
    summarize
)


def test_create_vector():

    result = create_vector([1, 2, 3])

    assert result.ndim == 1
    assert result.shape == (3,)
    assert result.dtype == np.float64


def test_create_matrix():

    result = create_matrix([
        [1, 2],
        [3, 4]
    ])

    assert result.ndim == 2
    assert result.shape == (2, 2)


def test_add_vectors():

    result = add_vectors(
        [1, 2, 3],
        [4, 5, 6]
    )

    np.testing.assert_allclose(
        result,
        [5, 7, 9]
    )


def test_dot_product():

    result = dot_product(
        [1, 2, 3],
        [4, 5, 6]
    )

    assert result == pytest.approx(32)


def test_matrix_multiplication():

    result = multiply_matrices(
        [[1, 2], [3, 4]],
        [[5, 6], [7, 8]]
    )

    expected = [
        [19, 22],
        [43, 50]
    ]

    np.testing.assert_allclose(
        result,
        expected
    )


def test_summarize():

    result = summarize(
        [100, 200, 300, 400, 500]
    )

    assert result["count"] == 5
    assert result["minimum"] == 100
    assert result["maximum"] == 500
    assert result["mean"] == 300
    assert result["median"] == 300
    assert result["variance"] == 20000

    assert result["std"] == pytest.approx(
        141.421356
    )


def test_empty_vector():

    with pytest.raises(ValueError):
        create_vector([])


def test_invalid_vector_dimension():

    with pytest.raises(ValueError):
        create_vector([[1, 2]])


def test_invalid_matrix_dimension():

    with pytest.raises(ValueError):
        create_matrix([1, 2, 3])


def test_empty_matrix():

    with pytest.raises(ValueError):
        create_matrix([[]])


def test_vector_dimension_mismatch():

    with pytest.raises(ValueError):
        add_vectors([1, 2], [1, 2, 3])


def test_dot_product_dimension_mismatch():

    with pytest.raises(ValueError):
        dot_product([1, 2], [1])


def test_matrix_dimension_mismatch():

    with pytest.raises(ValueError):
        multiply_matrices(
            [[1, 2]],
            [[1, 2]]
        )


@pytest.mark.parametrize(
    "invalid_value",
    [np.nan, np.inf, -np.inf]
)
def test_non_finite_vector(invalid_value):

    with pytest.raises(ValueError):
        create_vector([1, invalid_value])


def test_non_finite_matrix():

    with pytest.raises(ValueError):
        create_matrix([[1, np.nan]])