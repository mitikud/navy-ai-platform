import numpy as np
import pandas as pd
import pytest

from navy_ai.missing_value_handler import (
    MissingValueHandler
)


@pytest.fixture
def training_data():

    return pd.DataFrame({
        "age": [20, 30, np.nan, 40],
        "income": [40000, 60000, 80000, np.nan],
        "channel": ["WEB", "MOBILE", np.nan, "ATM"]
    })


@pytest.fixture
def handler():

    return MissingValueHandler(
        numerical_columns=["age", "income"],
        categorical_columns=["channel"]
    )


def test_age_imputation(handler, training_data):

    result = handler.fit_transform(training_data)

    assert result.loc[2, "age"] == 30


def test_income_imputation(handler, training_data):

    result = handler.fit_transform(training_data)

    assert result.loc[3, "income"] == 60000


def test_categorical_imputation(handler, training_data):

    result = handler.fit_transform(training_data)

    assert result.loc[2, "channel"] == "UNKNOWN"


def test_no_missing_values(handler, training_data):

    result = handler.fit_transform(training_data)

    assert not result.isna().any().any()


def test_transform_before_fit(handler, training_data):

    with pytest.raises(RuntimeError):

        handler.transform(training_data)


def test_missing_column(handler, training_data):

    invalid = training_data.drop(columns=["age"])

    with pytest.raises(ValueError):

        handler.fit(invalid)


def test_empty_dataset(handler, training_data):

    with pytest.raises(ValueError):

        handler.fit(training_data.iloc[:0])


def test_all_missing_feature(handler, training_data):

    training_data["age"] = np.nan

    with pytest.raises(ValueError):

        handler.fit(training_data)


def test_no_data_leakage(handler, training_data):

    handler.fit(training_data)

    test = pd.DataFrame({
        "age": [100, np.nan],
        "income": [900000, np.nan],
        "channel": ["WEB", np.nan]
    })

    result = handler.transform(test)

    # Must use training medians
    assert result.loc[1, "age"] == 30

    assert result.loc[1, "income"] == 60000


def test_original_not_modified(handler, training_data):

    original = training_data.copy(deep=True)

    handler.fit_transform(training_data)

    pd.testing.assert_frame_equal(
        original,
        training_data
    )


def test_missing_report(handler, training_data):

    report = handler.missing_report(training_data)

    assert report.loc["age", "missing_count"] == 1

    assert report.loc[
        "age", "missing_percentage"
    ] == 25


def test_duplicate_features():

    with pytest.raises(ValueError):

        MissingValueHandler(
            numerical_columns=["age", "age"],
            categorical_columns=[]
        )


def test_empty_feature_configuration():

    with pytest.raises(ValueError):

        MissingValueHandler(
            numerical_columns=[],
            categorical_columns=[]
        )