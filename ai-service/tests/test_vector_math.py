import pytest

from navy_ai.vector_math import (
    add,
    subtract,
    scale,
    dot_product,
    magnitude,
    normalize
)


def test_vector_addition():

    assert add([2, 3], [4, 1]) == [6, 4]


def test_vector_subtraction():

    assert subtract([2, 3], [4, 1]) == [-2, 2]


def test_scalar_multiplication():

    assert scale([2, 4], 3) == [6, 12]


def test_dot_product():

    assert dot_product(
        [2, 3, 4],
        [1, 5, 2]
    ) == 25


def test_magnitude():

    assert magnitude([3, 4]) == 5


def test_normalization():

    assert normalize([3, 4]) == pytest.approx(
        [0.6, 0.8]
    )


def test_normalized_magnitude():

    result = normalize([3, 4])

    assert magnitude(result) == pytest.approx(1.0)


def test_dimension_mismatch():

    with pytest.raises(ValueError):

        dot_product([1, 2], [1, 2, 3])


def test_zero_vector():

    with pytest.raises(ValueError):

        normalize([0, 0])


def test_empty_vector():

    with pytest.raises(ValueError):

        magnitude([])