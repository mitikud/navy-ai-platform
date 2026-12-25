import pytest

from navy_ai.correlation_math import (
    covariance,
    pearson_correlation,
    correlation_matrix
)

def test_population_covariance():

    assert covariance(
        [30, 40, 50, 60, 70],
        [1, 2, 3, 4, 5]
    ) == pytest.approx(20)

def test_sample_covariance():

    assert covariance(
        [30, 40, 50, 60, 70],
        [1, 2, 3, 4, 5],
        sample=True
    ) == pytest.approx(25)

def test_positive_correlation():

    assert pearson_correlation(
        [1, 2, 3],
        [2, 4, 6]
    ) == pytest.approx(1)

def test_negative_correlation():

    assert pearson_correlation(
        [1, 2, 3],
        [6, 4, 2]
    ) == pytest.approx(-1)

def test_zero_correlation():

    assert pearson_correlation(
        [1, 2, 3],
        [1, 0, 1]
    ) == pytest.approx(0)

def test_constant_feature():

    with pytest.raises(ValueError):

        pearson_correlation(
            [1, 1, 1],
            [1, 2, 3]
        )

def test_invalid_dimensions():

    with pytest.raises(ValueError):

        covariance(
            [1, 2],
            [1, 2, 3]
        )

def test_correlation_matrix():

    result = correlation_matrix({

        "income": [1, 2, 3],

        "spending": [2, 4, 6],

        "debt": [3, 2, 1]
    })

    assert result["income"]["income"] == (
        pytest.approx(1)
    )

    assert result["income"]["spending"] == (
        pytest.approx(1)
    )

    assert result["income"]["debt"] == (
        pytest.approx(-1)
    )

def test_matrix_symmetry():

    result = correlation_matrix({

        "x": [1, 2, 3, 4],

        "y": [3, 1, 5, 2]
    })

    assert result["x"]["y"] == pytest.approx(
        result["y"]["x"]
    )

def test_empty_features():

    with pytest.raises(ValueError):

        correlation_matrix({})