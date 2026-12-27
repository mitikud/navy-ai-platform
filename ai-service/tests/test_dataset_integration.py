import pandas as pd
import pytest

from navy_ai.dataset_integration import (
    DatasetIntegrationService
)


@pytest.fixture
def transactions():

    return pd.DataFrame({
        "transaction_id": [1, 2, 3],
        "customer_id": [101, 101, 102],
        "amount_cents": [10000, 20000, 30000]
    })


@pytest.fixture
def customers():

    return pd.DataFrame({
        "customer_id": [101, 102],
        "age": [25, 40]
    })


def test_remove_duplicates(transactions):

    duplicate = pd.concat(
        [transactions, transactions.iloc[[0]]],
        ignore_index=True
    )

    result = DatasetIntegrationService.clean_transactions(
        duplicate
    )

    assert len(result) == 3


def test_conflicting_transaction_ids(transactions):

    df = transactions.copy()

    df.loc[1, "transaction_id"] = 1

    with pytest.raises(ValueError):

        DatasetIntegrationService.clean_transactions(df)


def test_missing_transaction_id(transactions):

    df = transactions.copy()

    df["transaction_id"] = (
        df["transaction_id"].astype("Int64")
    )

    df.loc[0, "transaction_id"] = pd.NA

    with pytest.raises(ValueError):

        DatasetIntegrationService.clean_transactions(df)


def test_enrich_transactions(transactions, customers):

    result = DatasetIntegrationService.enrich_transactions(
        transactions,
        customers
    )

    assert len(result) == 3

    assert result["age"].tolist() == [25, 25, 40]


def test_orphan_transaction(transactions, customers):

    df = transactions.copy()

    df.loc[0, "customer_id"] = 999

    with pytest.raises(ValueError):

        DatasetIntegrationService.enrich_transactions(
            df,
            customers
        )


def test_duplicate_customers(transactions, customers):

    df = pd.concat(
        [customers, customers.iloc[[0]]],
        ignore_index=True
    )

    with pytest.raises(ValueError):

        DatasetIntegrationService.enrich_transactions(
            transactions,
            df
        )


def test_combine_batches(transactions):

    result = DatasetIntegrationService.combine_batches(
        [
            transactions.iloc[:2],
            transactions.iloc[2:]
        ]
    )

    assert len(result) == 3


def test_empty_batches():

    with pytest.raises(ValueError):

        DatasetIntegrationService.combine_batches([])


def test_schema_mismatch(transactions):

    invalid = transactions.drop(
        columns=["amount_cents"]
    )

    with pytest.raises(ValueError):

        DatasetIntegrationService.combine_batches(
            [transactions, invalid]
        )


def test_dtype_mismatch(transactions):

    invalid = transactions.copy()

    invalid["amount_cents"] = (
        invalid["amount_cents"].astype("float64")
    )

    with pytest.raises(ValueError):

        DatasetIntegrationService.combine_batches(
            [transactions, invalid]
        )