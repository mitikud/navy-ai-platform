import pytest

from navy_ai.feature_pipeline import (
    FeaturePipeline,
    ScalingMethod
)

@pytest.fixture
def pipeline():

    return FeaturePipeline({

        "age": ScalingMethod.MIN_MAX,

        "income": ScalingMethod.STANDARD
    })

@pytest.fixture
def training_data():

    return {

        "age": [20, 30, 40],

        "income": [40000, 60000, 80000]
    }

def test_fit_transform(
    pipeline,
    training_data
):

    result = pipeline.fit_transform(
        training_data
    )

    assert result["age"] == pytest.approx(
        [0, 0.5, 1]
    )

    assert len(result["income"]) == 3

def test_transform_new_data(
    pipeline,
    training_data
):

    pipeline.fit(training_data)

    result = pipeline.transform({

        "age": [50],

        "income": [60000]
    })

    assert result["age"] == pytest.approx(
        [1.5]
    )

    assert result["income"] == pytest.approx(
        [0]
    )

def test_transform_before_fit(
    pipeline,
    training_data
):

    with pytest.raises(RuntimeError):

        pipeline.transform(training_data)

def test_missing_feature(pipeline):

    with pytest.raises(ValueError):

        pipeline.fit({

            "age": [20, 30]
        })

def test_unequal_feature_lengths(pipeline):

    with pytest.raises(ValueError):

        pipeline.fit({

            "age": [20, 30],

            "income": [40000]
        })

def test_inverse_transform(
    pipeline,
    training_data
):

    transformed = pipeline.fit_transform(
        training_data
    )

    recovered = pipeline.inverse_transform(
        transformed
    )

    for name in training_data:

        assert recovered[name] == pytest.approx(
            training_data[name]
        )

def test_to_matrix(
    pipeline,
    training_data
):

    matrix = pipeline.to_matrix(
        training_data
    )

    assert matrix == [

        [20, 40000],

        [30, 60000],

        [40, 80000]
    ]

def test_feature_order(pipeline):

    assert pipeline.feature_names == [
        "age",
        "income"
    ]

def test_empty_configuration():

    with pytest.raises(ValueError):

        FeaturePipeline({})

def test_pipeline_with_robust_scaler():

    pipeline = FeaturePipeline({

        "spending": ScalingMethod.ROBUST
    })

    result = pipeline.fit_transform({

        "spending": [100, 200, 300]
    })

    assert result["spending"] == pytest.approx(
        [-1, 0, 1]
    )