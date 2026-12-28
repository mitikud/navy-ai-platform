import numpy as np
import pandas as pd
import pytest

from navy_ai.temporal_features import (
    TemporalFeatureEngine
)


@pytest.fixture
def transactions():

    return pd.DataFrame({
        "transaction_id": [1, 2, 3, 4, 5],

        "customer_id": [
            101, 101, 101, 101, 102
        ],

        "timestamp": pd.to_datetime([
            "2026-12-01 09:00",
            "2026-12-01 09:03",
            "2026-12-01 09:10",
            "2026-12-01 10:00",
            "2026-12-01 09:05"
        ], utc=True),

        "amount_cents": [
            10000,
            20000,
            30000,
            50000,
            90000
        ],

        "channel": [
            "MOBILE",
            "WEB",
            "MOBILE",
            "ATM",
            "WEB"
        ]
    })


@pytest.fixture
def features(transactions):

    return TemporalFeatureEngine.build_features(
        transactions
    ).set_index("transaction_id")


def test_row_count(features):

    assert len(features) == 5


def test_first_transaction_no_history(features):

    assert features.loc[1, "historical_count"] == 0

    assert pd.isna(
        features.loc[1, "historical_mean_cents"]
    )


def test_previous_amount(features):

    assert (
        features.loc[2, "previous_amount_cents"]
        == 10000
    )


def test_amount_difference(features):

    assert (
        features.loc[2, "amount_difference_cents"]
        == 10000
    )


def test_seconds_since_previous(features):

    assert (
        features.loc[2, "seconds_since_previous"]
        == 180
    )


def test_historical_count(features):

    assert features.loc[4, "historical_count"] == 3


def test_historical_mean(features):

    assert (
        features.loc[4, "historical_mean_cents"]
        == 20000
    )


def test_historical_std(features):

    assert features.loc[
        4, "historical_std_cents"
    ] == pytest.approx(10000)


def test_rolling_mean(features):

    assert (
        features.loc[4, "rolling_mean_5_cents"]
        == 20000
    )


def test_rolling_max(features):

    assert (
        features.loc[4, "rolling_max_5_cents"]
        == 30000
    )


def test_historical_ewma(features):

    assert features.loc[
        4, "historical_ewma_cents"
    ] == pytest.approx(18100)


def test_five_minute_velocity(features):

    assert features.loc[2, "count_5min"] == 1

    assert features.loc[3, "count_5min"] == 0


def test_one_hour_velocity(features):

    assert features.loc[4, "count_1h"] == 3


def test_one_hour_spending(features):

    assert (
        features.loc[4, "spending_1h_cents"]
        == 60000
    )


def test_daily_velocity(features):

    assert features.loc[4, "count_24h"] == 3


def test_customer_isolation(features):

    assert features.loc[5, "historical_count"] == 0

    assert features.loc[5, "count_1h"] == 0


def test_historical_ratio(features):

    assert features.loc[
        4, "historical_amount_ratio"
    ] == pytest.approx(2.5)


def test_historical_zscore(features):

    assert features.loc[
        4, "historical_zscore"
    ] == pytest.approx(3.0)


def test_history_indicator(features):

    assert features.loc[1, "has_history"] == 0

    assert features.loc[2, "has_history"] == 1


def test_original_dataframe_not_modified(transactions):

    original = transactions.copy(deep=True)

    TemporalFeatureEngine.build_features(
        transactions
    )

    pd.testing.assert_frame_equal(
        transactions,
        original
    )


def test_unsorted_transactions(transactions):

    shuffled = transactions.sample(
        frac=1,
        random_state=42
    )

    expected = TemporalFeatureEngine.build_features(
        transactions
    )

    actual = TemporalFeatureEngine.build_features(
        shuffled
    )

    pd.testing.assert_frame_equal(
        expected,
        actual
    )


def test_missing_timestamp_column(transactions):

    invalid = transactions.drop(
        columns=["timestamp"]
    )

    with pytest.raises(ValueError):

        TemporalFeatureEngine.build_features(
            invalid
        )


def test_missing_timestamp_value(transactions):

    invalid = transactions.copy()

    invalid.loc[0, "timestamp"] = pd.NaT

    with pytest.raises(ValueError):

        TemporalFeatureEngine.build_features(
            invalid
        )


def test_duplicate_customer_timestamp(transactions):

    invalid = transactions.copy()

    invalid.loc[1, "timestamp"] = (
        invalid.loc[0, "timestamp"]
    )

    with pytest.raises(
        ValueError,
        match="unique timestamps"
    ):

        TemporalFeatureEngine.build_features(
            invalid
        )


def test_zero_historical_mean(transactions):

    df = transactions.copy()

    df.loc[0, "amount_cents"] = 0

    result = TemporalFeatureEngine.build_features(
        df
    ).set_index("transaction_id")

    assert np.isnan(
        result.loc[2, "historical_amount_ratio"]
    )


def test_future_data_leakage(transactions):

    # Calculate features before the future event arrives
    historical = transactions[
        transactions["transaction_id"] != 4
    ]

    before = TemporalFeatureEngine.build_features(
        historical
    ).set_index("transaction_id")

    # Include the future transaction
    after = TemporalFeatureEngine.build_features(
        transactions
    ).set_index("transaction_id")

    # Earlier feature values must not change
    pd.testing.assert_frame_equal(
        before,
        after.loc[before.index]
    )


def test_current_amount_excluded_from_history(
    transactions
):

    before = TemporalFeatureEngine.build_features(
        transactions
    ).set_index("transaction_id")

    modified = transactions.copy()

    modified.loc[
        modified["transaction_id"] == 4,
        "amount_cents"
    ] = 999999

    after = TemporalFeatureEngine.build_features(
        modified
    ).set_index("transaction_id")

    historical_columns = [
        "historical_count",
        "historical_mean_cents",
        "historical_std_cents",
        "rolling_mean_5_cents",
        "historical_ewma_cents",
        "count_1h",
        "spending_1h_cents"
    ]

    pd.testing.assert_series_equal(
        before.loc[4, historical_columns],
        after.loc[4, historical_columns]
    )


def test_empty_transactions(transactions):

    with pytest.raises(ValueError):

        TemporalFeatureEngine.build_features(
            transactions.iloc[:0]
        )