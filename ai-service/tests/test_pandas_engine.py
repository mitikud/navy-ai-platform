import json

import pandas as pd
import pytest

from navy_ai.pandas_engine import (
    BankingDataLoader,
    BankingDataExplorer
)


@pytest.fixture
def transactions():

    return pd.DataFrame({
        "transaction_id": [1, 2, 3, 4],
        "amount_cents": [
            5000,
            150000,
            7500,
            300000
        ],
        "channel": [
            "MOBILE",
            "WEB",
            None,
            "MOBILE"
        ],
        "is_fraud": [0, 1, 0, 1]
    })


def test_profile_row_count(transactions):

    profile = BankingDataExplorer.profile(
        transactions,
        "transactions"
    )

    assert profile.row_count == 4


def test_profile_column_count(transactions):

    profile = BankingDataExplorer.profile(
        transactions,
        "transactions"
    )

    assert profile.column_count == 4


def test_missing_values(transactions):

    profile = BankingDataExplorer.profile(
        transactions,
        "transactions"
    )

    assert profile.missing_values["channel"] == 1


def test_duplicate_detection(transactions):

    df = pd.concat(
        [transactions, transactions.iloc[[0]]],
        ignore_index=True
    )

    profile = BankingDataExplorer.profile(
        df,
        "transactions"
    )

    assert profile.duplicate_rows == 1


def test_filter_minimum_amount(transactions):

    result = BankingDataExplorer.filter_transactions(
        transactions,
        min_amount_cents=100000
    )

    assert len(result) == 2


def test_filter_channel(transactions):

    result = BankingDataExplorer.filter_transactions(
        transactions,
        channel="MOBILE"
    )

    assert len(result) == 2


def test_filter_fraud(transactions):

    result = BankingDataExplorer.filter_transactions(
        transactions,
        fraud_only=True
    )

    assert len(result) == 2


def test_combined_filter(transactions):

    result = BankingDataExplorer.filter_transactions(
        transactions,
        min_amount_cents=100000,
        channel="MOBILE",
        fraud_only=True
    )

    assert result["transaction_id"].tolist() == [4]


def test_negative_amount_filter(transactions):

    with pytest.raises(ValueError):

        BankingDataExplorer.filter_transactions(
            transactions,
            min_amount_cents=-1
        )


def test_top_transactions(transactions):

    result = BankingDataExplorer.top_transactions(
        transactions,
        limit=2
    )

    assert result["transaction_id"].tolist() == [4, 2]


def test_invalid_limit(transactions):

    with pytest.raises(ValueError):

        BankingDataExplorer.top_transactions(
            transactions,
            limit=0
        )


def test_missing_required_columns(transactions):

    with pytest.raises(ValueError):

        BankingDataLoader.validate_columns(
            transactions,
            {"customer_id", "transaction_id"}
        )


def test_export_profile(transactions, tmp_path):

    profile = BankingDataExplorer.profile(
        transactions,
        "transactions"
    )

    destination = tmp_path / "profile.json"

    BankingDataExplorer.export_profile(
        profile,
        destination
    )

    data = json.loads(
        destination.read_text(
            encoding="utf-8"
        )
    )

    assert data["row_count"] == 4


def test_load_customers(tmp_path):

    source = tmp_path / "customers.csv"

    pd.DataFrame({
        "customer_id": [101],
        "age": [25],
        "annual_income": [45000],
        "credit_score": [700],
        "account_type": ["CHECKING"]
    }).to_csv(source, index=False)

    df = BankingDataLoader().load_customers(
        source
    )

    assert len(df) == 1

    assert df.iloc[0]["customer_id"] == 101


def test_load_transactions(tmp_path):

    source = tmp_path / "transactions.csv"

    pd.DataFrame({
        "transaction_id": [1],
        "customer_id": [101],
        "timestamp": ["2026-01-03 14:30:00"],
        "amount_cents": [150000],
        "transaction_type": ["PURCHASE"],
        "channel": ["MOBILE"],
        "foreign_transaction": [0],
        "new_device": [0],
        "is_fraud": [0]
    }).to_csv(source, index=False)

    df = BankingDataLoader().load_transactions(
        source
    )

    assert len(df) == 1

    assert df["timestamp"].dt.hour.iloc[0] == 14