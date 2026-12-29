import numpy as np
import pandas as pd
import pytest

from navy_ai.outlier_handler import OutlierHandler

from navy_ai.outlier_models import (
    OutlierConfig,
    OutlierMethod
)


@pytest.fixture
def train():

    return pd.DataFrame({
        "amount": [
            100, 120, 130, 140, 150,
            160, 180, 200, 5000
        ]
    })


@pytest.fixture
def handler():

    return OutlierHandler(["amount"])


def test_iqr_bounds(handler, train):

    handler.fit(train)

    assert handler.bounds["amount"].lower == 55

    assert handler.bounds["amount"].upper == 255


def test_detect_outlier(handler, train):

    handler.fit(train)

    result = handler.detect(train)

    assert result["amount"].sum() == 1

    assert result.iloc[-1]["amount"]


def test_flag_outlier(handler, train):

    handler.fit(train)

    result = handler.flag(train)

    assert result.iloc[-1]["amount_is_outlier"] == 1

    assert result.iloc[-1]["has_outlier"] == 1


def test_clip_outlier(handler, train):

    handler.fit(train)

    result = handler.clip(train)

    assert result.iloc[-1]["amount"] == 255


def test_original_not_modified(handler, train):

    original = train.copy(deep=True)

    handler.fit(train)

    handler.flag(train)

    handler.clip(train)

    pd.testing.assert_frame_equal(
        original,
        train
    )


def test_no_data_leakage(handler, train):

    handler.fit(train)

    original_bounds = handler.bounds

    test = pd.DataFrame({
        "amount": [1000000, 2000000]
    })

    handler.detect(test)

    assert handler.bounds == original_bounds


def test_detect_before_fit(handler, train):

    with pytest.raises(RuntimeError):

        handler.detect(train)


def test_missing_column(handler):

    with pytest.raises(ValueError):

        handler.fit(
            pd.DataFrame({"income": [100]})
        )


def test_empty_dataset(handler, train):

    with pytest.raises(ValueError):

        handler.fit(train.iloc[:0])


def test_all_missing(handler):

    with pytest.raises(ValueError):

        handler.fit(
            pd.DataFrame({
                "amount": [np.nan, np.nan]
            })
        )


def test_missing_value_preserved(handler, train):

    handler.fit(train)

    test = pd.DataFrame({
        "amount": [np.nan, 5000]
    })

    assert pd.isna(
        handler.clip(test).iloc[0]["amount"]
    )

    assert not handler.detect(test).iloc[0]["amount"]


def test_infinite_value(handler):

    with pytest.raises(ValueError):

        handler.fit(
            pd.DataFrame({
                "amount": [100, np.inf]
            })
        )


def test_non_numeric_feature(handler):

    with pytest.raises(ValueError):

        handler.fit(
            pd.DataFrame({
                "amount": ["INVALID"]
            })
        )


def test_zscore_method():

    df = pd.DataFrame({
        "amount": [100, 200, 300]
    })

    handler = OutlierHandler(
        ["amount"],
        OutlierConfig(
            method=OutlierMethod.ZSCORE
        )
    ).fit(df)

    expected = 200 + 3 * np.std([100, 200, 300])

    assert handler.bounds[
        "amount"
    ].upper == pytest.approx(expected)


def test_percentile_method():

    df = pd.DataFrame({
        "amount": [0, 100, 200, 300, 400]
    })

    handler = OutlierHandler(
        ["amount"],
        OutlierConfig(
            method=OutlierMethod.PERCENTILE,
            tail_probability=0.25
        )
    ).fit(df)

    assert handler.bounds["amount"].lower == 100

    assert handler.bounds["amount"].upper == 300


def test_constant_feature():

    df = pd.DataFrame({
        "amount": [100, 100, 100]
    })

    handler = OutlierHandler(
        ["amount"]
    ).fit(df)

    assert not handler.detect(df).any().any()


def test_report(handler, train):

    handler.fit(train)

    report = handler.report(train)

    assert report.loc[
        "amount", "outlier_count"
    ] == 1

    assert report.loc[
        "amount", "outlier_percentage"
    ] == pytest.approx(100 / 9)


def test_multiple_features():

    train = pd.DataFrame({
        "amount": [100, 200, 300],
        "frequency": [1, 2, 3]
    })

    handler = OutlierHandler([
        "amount", "frequency"
    ]).fit(train)

    test = pd.DataFrame({
        "amount": [200, 5000],
        "frequency": [50, 2]
    })

    result = handler.flag(test)

    assert result["has_outlier"].tolist() == [1, 1]


def test_duplicate_configuration():

    with pytest.raises(ValueError):

        OutlierHandler(["amount", "amount"])


def test_invalid_threshold():

    with pytest.raises(ValueError):

        OutlierConfig(zscore_threshold=0)