import pytest

from navy_ai.vector_math import (
    add,
    subtract,
    scale,
    dot_product,
    magnitude,
    normalize
)

from navy_ai.vector_math import (
    euclidean_distance,
    manhattan_distance,
    cosine_similarity,
    cosine_distance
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


def test_euclidean_distance():

    assert euclidean_distance(
        [1, 2], [4, 6]
    ) == pytest.approx(5.0)


def test_euclidean_identical_vectors():

    assert euclidean_distance(
        [1, 2], [1, 2]
    ) == 0


def test_manhattan_distance():

    assert manhattan_distance(
        [1, 2], [4, 6]
    ) == 7


def test_cosine_same_direction():

    assert cosine_similarity(
        [1, 2, 3],
        [2, 4, 6]
    ) == pytest.approx(1.0)


def test_cosine_opposite_direction():

    assert cosine_similarity(
        [1, 0],
        [-1, 0]
    ) == pytest.approx(-1.0)


def test_cosine_orthogonal_vectors():

    assert cosine_similarity(
        [1, 0],
        [0, 1]
    ) == pytest.approx(0.0)


def test_cosine_distance():

    assert cosine_distance(
        [1, 0],
        [1, 0]
    ) == pytest.approx(0.0)


def test_cosine_zero_vector():

    with pytest.raises(ValueError):

        cosine_similarity(
            [0, 0],
            [1, 2]
        )


def test_non_finite_vector():

    with pytest.raises(ValueError):

        cosine_similarity(
            [float("nan"), 1],
            [1, 2]
        )