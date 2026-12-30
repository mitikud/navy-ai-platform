import numpy as np
import pandas as pd
import pytest

from navy_ai.pipeline_models import PipelineConfig

from navy_ai.pipeline_transformers import (
    FeatureSchemaValidator,
    NumericalImputer
)


@pytest.fixture
def config():

    return PipelineConfig(
        numerical_features=("amount",),
        categorical_features=("channel",),
        binary_features=("device",)
    )


@pytest.fixture
def dataset():

    return pd.DataFrame({
        "amount": [100.0, np.nan, 300.0],
        "channel": ["WEB", "", "MOBILE"],
        "device": [0, 1, 0]
    })


def test_valid_schema(config, dataset):

    validator = FeatureSchemaValidator(config)

    result = validator.validate(dataset)

    assert result.shape == (3, 3)


def test_missing_column(config, dataset):

    validator = FeatureSchemaValidator(config)

    with pytest.raises(ValueError):

        validator.validate(
            dataset.drop(columns=["amount"])
        )


def test_unexpected_column(config, dataset):

    dataset["is_fraud"] = [0, 1, 0]

    validator = FeatureSchemaValidator(config)

    with pytest.raises(ValueError):

        validator.validate(dataset)


def test_invalid_binary(config, dataset):

    dataset.loc[0, "device"] = 2

    validator = FeatureSchemaValidator(config)

    with pytest.raises(ValueError):

        validator.validate(dataset)


def test_infinite_value(config, dataset):

    dataset.loc[0, "amount"] = np.inf

    validator = FeatureSchemaValidator(config)

    with pytest.raises(ValueError):

        validator.validate(dataset)


def test_empty_category_becomes_missing(
    config,
    dataset
):

    validator = FeatureSchemaValidator(config)

    result = validator.validate(dataset)

    assert pd.isna(result.loc[1, "channel"])


def test_schema_does_not_mutate_input(
    config,
    dataset
):

    original = dataset.copy(deep=True)

    FeatureSchemaValidator(config).validate(
        dataset
    )

    pd.testing.assert_frame_equal(
        original,
        dataset
    )


def test_median_imputation(dataset):

    imputer = NumericalImputer(
        columns=("amount",)
    )

    result = imputer.fit_transform(dataset)

    assert result.loc[1, "amount"] == 200.0


def test_imputation_uses_training_median(
    dataset
):

    imputer = NumericalImputer(
        columns=("amount",)
    ).fit(dataset)

    test = pd.DataFrame({
        "amount": [np.nan, 100000.0]
    })

    result = imputer.transform(test)

    assert result.loc[0, "amount"] == 200.0


def test_all_missing_training_feature():

    X = pd.DataFrame({
        "amount": [np.nan, np.nan]
    })

    imputer = NumericalImputer(
        columns=("amount",)
    )

    with pytest.raises(ValueError):

        imputer.fit(X)


def test_duplicate_row_identifiers(
    config,
    dataset
):

    dataset.index = [1, 1, 2]

    with pytest.raises(ValueError):

        FeatureSchemaValidator(
            config
        ).validate(dataset)


def test_duplicate_configuration():

    with pytest.raises(ValueError):

        PipelineConfig(
            numerical_features=("amount",),
            categorical_features=("amount",)
        )