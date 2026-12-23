import pytest

from navy_ai.matrix_math import (
    matrix_shape,
    multiply,
    transpose
)


def test_matrix_shape():

    assert matrix_shape(
        [[1, 2, 3], [4, 5, 6]]
    ) == (2, 3)


def test_matrix_multiplication():

    a = [
        [1, 2],
        [3, 4]
    ]

    b = [
        [5, 6],
        [7, 8]
    ]

    assert multiply(a, b) == [
        [19, 22],
        [43, 50]
    ]


def test_rectangular_multiplication():

    a = [
        [1, 2, 3],
        [4, 5, 6]
    ]

    b = [
        [1],
        [2],
        [3]
    ]

    assert multiply(a, b) == [
        [14],
        [32]
    ]


def test_transpose():

    assert transpose(
        [[1, 2, 3], [4, 5, 6]]
    ) == [
        [1, 4],
        [2, 5],
        [3, 6]
    ]


def test_invalid_dimensions():

    with pytest.raises(ValueError):

        multiply(
            [[1, 2]],
            [[1, 2]]
        )


def test_invalid_rectangular_matrix():

    with pytest.raises(ValueError):

        matrix_shape(
            [[1, 2], [3]]
        )


def test_empty_matrix():

    with pytest.raises(ValueError):

        matrix_shape([])