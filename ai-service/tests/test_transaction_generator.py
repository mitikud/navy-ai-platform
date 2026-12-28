import csv
import json
from datetime import date

import numpy as np
import pytest

from navy_ai.synthetic_data_models import (
    SyntheticDataConfig
)

from navy_ai.transaction_generator import (
    SyntheticBankingDataGenerator
)


@pytest.fixture
def config():

    return SyntheticDataConfig(
        customer_count=100,
        transaction_count=1000,
        seed=42,
        fraud_rate=0.02,
        missing_rate=0.01,
        duplicate_rate=0.01,
        anomaly_rate=0.005
    )


@pytest.fixture
def datasets(config):

    generator = SyntheticBankingDataGenerator(
        config
    )

    return generator.generate()


def test_customer_count(datasets):

    customers, _ = datasets

    assert customers["customer_id"].size == 100


def test_transaction_count(datasets):

    _, transactions = datasets

    assert transactions["transaction_id"].size == 1010


def test_unique_customer_ids(datasets):

    customers, _ = datasets

    ids = customers["customer_id"]

    assert np.unique(ids).size == ids.size


def test_customer_age_range(datasets):

    customers, _ = datasets

    ages = customers["age"]

    assert np.all(ages >= 18)

    assert np.all(ages <= 80)


def test_credit_score_range(datasets):

    customers, _ = datasets

    scores = customers["credit_score"]

    assert np.all(scores >= 300)

    assert np.all(scores <= 850)


def test_positive_transaction_amounts(datasets):

    _, transactions = datasets

    assert np.all(
        transactions["amount_cents"] > 0
    )


def test_transaction_amount_dtype(datasets):

    _, transactions = datasets

    assert np.issubdtype(
        transactions["amount_cents"].dtype,
        np.integer
    )


def test_valid_customer_relationship(datasets):

    customers, transactions = datasets

    assert np.all(
        np.isin(
            transactions["customer_id"],
            customers["customer_id"]
        )
    )


def test_binary_fraud_labels(datasets):

    _, transactions = datasets

    assert np.all(
        np.isin(
            transactions["is_fraud"],
            [0, 1]
        )
    )


def test_missing_income_count(datasets):

    customers, _ = datasets

    assert np.isnan(
        customers["annual_income"]
    ).sum() == 1


def test_duplicate_count(datasets):

    _, transactions = datasets

    ids = transactions["transaction_id"]

    duplicate_count = (
        ids.size - np.unique(ids).size
    )

    assert duplicate_count == 10


def test_reproducibility(config):

    generator = SyntheticBankingDataGenerator(
        config
    )

    customers_a, transactions_a = generator.generate()

    customers_b, transactions_b = generator.generate()

    for column in customers_a:

        np.testing.assert_array_equal(
            customers_a[column],
            customers_b[column]
        )

    for column in transactions_a:

        np.testing.assert_array_equal(
            transactions_a[column],
            transactions_b[column]
        )


def test_different_seed(config):

    generator_a = SyntheticBankingDataGenerator(
        config
    )

    generator_b = SyntheticBankingDataGenerator(
        config.model_copy(
            update={"seed": 100}
        )
    )

    customers_a, _ = generator_a.generate()

    customers_b, _ = generator_b.generate()

    assert not np.array_equal(
        customers_a["age"],
        customers_b["age"]
    )


def test_timestamp_range(datasets):

    _, transactions = datasets

    timestamps = transactions["timestamp"]

    assert np.all(
        timestamps >= np.datetime64("2026-01-01")
    )

    assert np.all(
        timestamps < np.datetime64("2027-01-01")
    )


def test_invalid_fraud_rate():

    with pytest.raises(ValueError):

        SyntheticDataConfig(
            fraud_rate=1.5
        )


def test_invalid_customer_count():

    with pytest.raises(ValueError):

        SyntheticDataConfig(
            customer_count=0
        )


def test_invalid_date_range():

    with pytest.raises(ValueError):

        SyntheticDataConfig(
            start_date=date(2026, 12, 31),
            end_date=date(2026, 1, 1)
        )


def test_zero_fraud_rate():

    config = SyntheticDataConfig(
        customer_count=10,
        transaction_count=100,
        fraud_rate=0,
        duplicate_rate=0
    )

    generator = SyntheticBankingDataGenerator(
        config
    )

    _, transactions = generator.generate()

    assert transactions["is_fraud"].sum() == 0


def test_no_quality_issues():

    config = SyntheticDataConfig(
        customer_count=10,
        transaction_count=100,
        missing_rate=0,
        duplicate_rate=0,
        anomaly_rate=0
    )

    generator = SyntheticBankingDataGenerator(
        config
    )

    customers, transactions = generator.generate()

    assert not np.isnan(
        customers["annual_income"]
    ).any()

    assert transactions["transaction_id"].size == 100

    assert np.all(
        transactions["channel"] != ""
    )


def test_csv_export(config, tmp_path):

    generator = SyntheticBankingDataGenerator(
        config
    )

    customers, transactions = generator.generate()

    generator.export(
        customers,
        transactions,
        tmp_path
    )

    assert (tmp_path / "customers.csv").exists()

    assert (tmp_path / "transactions.csv").exists()

    assert (tmp_path / "metadata.json").exists()

    with (tmp_path / "customers.csv").open(
        encoding="utf-8",
        newline=""
    ) as file:

        rows = list(csv.DictReader(file))

    assert len(rows) == 100

    metadata = json.loads(
        (tmp_path / "metadata.json").read_text(
            encoding="utf-8"
        )
    )

    assert metadata["synthetic"] is True

    assert metadata["transaction_rows"] == 1010