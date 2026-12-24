import math

import pytest

from navy_ai.statistics_math import (
    mean,
    median,
    mode,
    data_range,
    variance,
    standard_deviation,
    normal_pdf,
    z_score
)


def test_mean():

    assert mean([100, 200, 300]) == 200


def test_median_odd():

    assert median([300, 100, 200]) == 200


def test_median_even():

    assert median([100, 200, 300, 400]) == 250


def test_median_does_not_modify_input():

    values = [300, 100, 200]

    median(values)

    assert values == [300, 100, 200]


def test_mode():

    assert mode([1, 1, 2, 3]) == [1]


def test_multiple_modes():

    assert mode([1, 1, 2, 2, 3]) == [1, 2]


def test_categorical_mode():

    assert mode([
        "CARD",
        "LOAN",
        "CARD"
    ]) == ["CARD"]


def test_data_range():

    assert data_range([100, 500, 300]) == 400


def test_population_variance():

    assert variance(
        [100, 200, 300, 400, 500]
    ) == pytest.approx(20000)


def test_sample_variance():

    assert variance(
        [100, 200, 300, 400, 500],
        sample=True
    ) == pytest.approx(25000)


def test_standard_deviation():

    assert standard_deviation(
        [100, 200, 300, 400, 500]
    ) == pytest.approx(math.sqrt(20000))


def test_zero_variance():

    assert variance([100, 100, 100]) == 0


def test_normal_pdf():

    assert normal_pdf(
        0, 0, 1
    ) == pytest.approx(
        1 / math.sqrt(2 * math.pi)
    )


def test_positive_z_score():

    assert z_score(600, 300, 50) == 6


def test_negative_z_score():

    assert z_score(150, 300, 50) == -3


def test_zero_z_score():

    assert z_score(300, 300, 50) == 0


@pytest.mark.parametrize(
    "function",
    [
        mean,
        median,
        mode,
        variance,
        standard_deviation,
        data_range
    ]
)
def test_empty_dataset(function):

    with pytest.raises(ValueError):

        function([])


def test_invalid_sample_variance():

    with pytest.raises(ValueError):

        variance([100], sample=True)


def test_zero_standard_deviation():

    with pytest.raises(ValueError):

        z_score(100, 100, 0)


def test_invalid_normal_distribution():

    with pytest.raises(ValueError):

        normal_pdf(100, 100, -1)


@pytest.mark.parametrize(
    "invalid_value",
    [
        float("nan"),
        float("inf"),
        float("-inf")
    ]
)
def test_invalid_numeric_values(invalid_value):

    with pytest.raises(ValueError):

        mean([100, invalid_value])