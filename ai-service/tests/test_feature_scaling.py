import pytest

from navy_ai.feature_scaling import (
    MinMaxScaler,
    StandardScaler,
    RobustScaler,
    percentile
)

from navy_ai.statistics_math import (
    mean,
    standard_deviation
)

def test_min_max_scaling():

    scaler = MinMaxScaler()

    result = scaler.fit_transform(
        [100, 200, 300]
    )

    assert result == pytest.approx(
        [0, 0.5, 1]
    )

def test_standard_scaling():

    scaler = StandardScaler()

    result = scaler.fit_transform(
        [100, 200, 300, 400, 500]
    )

    assert mean(result) == pytest.approx(
        0, abs=1e-10
    )

    assert standard_deviation(
        result
    ) == pytest.approx(1)

def test_robust_scaling():

    scaler = RobustScaler()

    result = scaler.fit_transform(
        [100, 200, 300, 400, 500, 10000]
    )

    assert result == pytest.approx(
        [-1, -0.6, -0.2, 0.2, 0.6, 38.6]
    )

@pytest.mark.parametrize(
    "scaler_class",
    [
        MinMaxScaler,
        StandardScaler,
        RobustScaler
    ]
)
def test_inverse_transform(scaler_class):

    values = [100, 200, 300, 400]

    scaler = scaler_class()

    scaled = scaler.fit_transform(values)

    recovered = scaler.inverse_transform(scaled)

    assert recovered == pytest.approx(values)

@pytest.mark.parametrize(
    "scaler_class",
    [
        MinMaxScaler,
        StandardScaler,
        RobustScaler
    ]
)
def test_transform_before_fit(scaler_class):

    scaler = scaler_class()

    with pytest.raises(RuntimeError):

        scaler.transform([100])

@pytest.mark.parametrize(
    "scaler_class",
    [
        MinMaxScaler,
        StandardScaler,
        RobustScaler
    ]
)
def test_constant_features(scaler_class):

    scaler = scaler_class()

    result = scaler.fit_transform(
        [100, 100, 100]
    )

    assert result == [0, 0, 0]

def test_outside_training_range():

    scaler = MinMaxScaler().fit(
        [100, 200, 300]
    )

    assert scaler.transform(
        [400]
    ) == pytest.approx([1.5])

def test_transform_does_not_refit():

    scaler = MinMaxScaler().fit(
        [100, 200, 300]
    )

    scaler.transform([10000])

    assert scaler.center == 100

    assert scaler.scale == 200

def test_percentile():

    values = [
        100, 200, 300,
        400, 500, 10000
    ]

    assert percentile(values, 25) == 225

    assert percentile(values, 50) == 350

    assert percentile(values, 75) == 475

def test_invalid_percentile():

    with pytest.raises(ValueError):

        percentile([1, 2, 3], 101)

def test_empty_data():

    with pytest.raises(ValueError):

        StandardScaler().fit([])

def test_non_finite_data():

    with pytest.raises(ValueError):

        MinMaxScaler().fit(
            [100, float("nan")]
        )