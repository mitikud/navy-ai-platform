import pandas as pd
import pytest

from navy_ai.customer_aggregation import (
    CustomerAggregationEngine
)


@pytest.fixture
def transactions():

    return pd.DataFrame({
        "transaction_id": [1, 2, 3, 4, 5],
        "customer_id": [101, 101, 101, 102, 102],
        "amount_cents": [
            10000,
            20000,
            30000,
            50000,
            150000
        ],
        "channel": [
            "MOBILE",
            "WEB",
            "MOBILE",
            "ATM",
            "WEB"
        ]
    })


def test_customer_count(transactions):

    result = CustomerAggregationEngine.summarize_customers(
        transactions
    )

    assert len(result) == 2


def test_transaction_count(transactions):

    result = CustomerAggregationEngine.summarize_customers(
        transactions
    ).set_index("customer_id")

    assert result.loc[101, "transaction_count"] == 3


def test_total_amount(transactions):

    result = CustomerAggregationEngine.summarize_customers(
        transactions
    ).set_index("customer_id")

    assert result.loc[101, "total_amount_cents"] == 60000


def test_average_amount(transactions):

    result = CustomerAggregationEngine.summarize_customers(
        transactions
    ).set_index("customer_id")

    assert result.loc[101, "average_amount_cents"] == 20000


def test_high_value_ratio(transactions):

    result = CustomerAggregationEngine.summarize_customers(
        transactions
    ).set_index("customer_id")

    assert result.loc[102, "high_value_ratio"] == 0.5


def test_unique_channels(transactions):

    result = CustomerAggregationEngine.summarize_customers(
        transactions
    ).set_index("customer_id")

    assert result.loc[101, "unique_channels"] == 2


def test_mobile_spending(transactions):

    result = CustomerAggregationEngine.channel_features(
        transactions
    ).set_index("customer_id")

    assert result.loc[101, "spending_MOBILE_cents"] == 40000


def test_mobile_frequency(transactions):

    result = CustomerAggregationEngine.channel_features(
        transactions
    ).set_index("customer_id")

    assert result.loc[101, "count_MOBILE"] == 2


def test_missing_channel_category(transactions):

    result = CustomerAggregationEngine.channel_features(
        transactions
    )

    assert "count_BRANCH" in result.columns

    assert result["count_BRANCH"].sum() == 0


def test_unknown_channel(transactions):

    df = transactions.copy()

    df.loc[0, "channel"] = "OTHER"

    result = CustomerAggregationEngine.channel_features(
        df
    ).set_index("customer_id")

    assert result.loc[101, "count_UNKNOWN"] == 1

    assert result.loc[101, "spending_UNKNOWN_cents"] == 10000


def test_feature_schema(transactions):

    result = CustomerAggregationEngine.build_features(
        transactions
    )

    assert result.shape == (2, 21)


def test_financial_reconciliation(transactions):

    result = CustomerAggregationEngine.build_features(
        transactions
    )

    assert (
        result["total_amount_cents"].sum()
        == transactions["amount_cents"].sum()
    )


def test_snapshot_deviation(transactions):

    result = CustomerAggregationEngine.add_snapshot_deviation(
        transactions
    )

    assert result.iloc[0]["amount_deviation_cents"] == -10000


def test_amount_ratio(transactions):

    result = CustomerAggregationEngine.add_snapshot_deviation(
        transactions
    )

    assert result.iloc[0]["amount_ratio"] == pytest.approx(0.5)


def test_negative_amount(transactions):

    df = transactions.copy()

    df.loc[0, "amount_cents"] = -100

    with pytest.raises(ValueError):

        CustomerAggregationEngine.build_features(df)


def test_duplicate_transaction(transactions):

    df = pd.concat(
        [transactions, transactions.iloc[[0]]],
        ignore_index=True
    )

    with pytest.raises(ValueError):

        CustomerAggregationEngine.build_features(df)


def test_original_not_modified(transactions):

    CustomerAggregationEngine.add_snapshot_deviation(
        transactions
    )

    assert "amount_ratio" not in transactions.columns


def test_zero_average_amount(transactions):

    df = transactions.copy()

    df["amount_cents"] = 0

    result = CustomerAggregationEngine.add_snapshot_deviation(
        df
    )

    assert result["amount_ratio"].isna().all()


def test_single_transaction_std(transactions):

    result = CustomerAggregationEngine.summarize_customers(
        transactions.iloc[[0]]
    )

    assert result.iloc[0]["amount_std_cents"] == 0.0


def test_non_integer_amount(transactions):

    df = transactions.copy()

    df["amount_cents"] = (
        df["amount_cents"].astype("float64")
    )

    with pytest.raises(ValueError):

        CustomerAggregationEngine.build_features(df)