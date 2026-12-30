import pandas as pd
import pytest

from navy_ai.banking_analytics import BankingAnalytics


@pytest.fixture
def transactions():

    return pd.DataFrame({
        "transaction_id": [1, 2, 3],
        "amount_cents": [10000, 20000, 150000],
        "is_fraud": [0, 0, 1],
        "timestamp": pd.to_datetime([
            "2026-01-02 09:30:00",
            "2026-01-03 14:00:00",
            "2026-01-04 23:45:00"
        ])
    })


def test_transaction_count(transactions):

    result = BankingAnalytics.transaction_summary(
        transactions
    )

    assert result["transaction_count"] == 3


def test_total_amount(transactions):

    result = BankingAnalytics.transaction_summary(
        transactions
    )

    assert result["total_amount_cents"] == 180000


def test_fraud_count(transactions):

    result = BankingAnalytics.transaction_summary(
        transactions
    )

    assert result["fraud_count"] == 1


def test_fraud_rate(transactions):

    result = BankingAnalytics.transaction_summary(
        transactions
    )

    assert result["fraud_rate"] == pytest.approx(
        1 / 3
    )


def test_duplicate_removal(transactions):

    df = pd.concat(
        [transactions, transactions.iloc[[0]]],
        ignore_index=True
    )

    result = BankingAnalytics.transaction_summary(
        df
    )

    assert result["transaction_count"] == 3


def test_conflicting_transaction_ids(transactions):

    df = transactions.copy()

    df.loc[1, "transaction_id"] = 1

    with pytest.raises(ValueError):

        BankingAnalytics.transaction_summary(df)


def test_invalid_fraud_label(transactions):

    df = transactions.copy()

    df.loc[0, "is_fraud"] = 2

    with pytest.raises(ValueError):

        BankingAnalytics.transaction_summary(df)


def test_empty_dataset(transactions):

    result = BankingAnalytics.transaction_summary(
        transactions.iloc[0:0]
    )

    assert result["transaction_count"] == 0

    assert result["fraud_rate"] is None


def test_amount_feature(transactions):

    result = BankingAnalytics.add_transaction_features(
        transactions
    )

    assert result["amount_dollars"].tolist() == [
        100.0,
        200.0,
        1500.0
    ]


def test_high_value_feature(transactions):

    result = BankingAnalytics.add_transaction_features(
        transactions
    )

    assert result["is_high_value"].tolist() == [
        0, 0, 1
    ]


def test_hour_feature(transactions):

    result = BankingAnalytics.add_transaction_features(
        transactions
    )

    assert result["transaction_hour"].tolist() == [
        9, 14, 23
    ]


def test_weekend_feature(transactions):

    result = BankingAnalytics.add_transaction_features(
        transactions
    )

    assert result["is_weekend"].tolist() == [
        0, 1, 1
    ]


def test_original_dataframe_not_modified(transactions):

    BankingAnalytics.add_transaction_features(
        transactions
    )

    assert "amount_dollars" not in transactions.columns