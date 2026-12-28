from pathlib import Path

import numpy as np

from navy_ai.synthetic_data_models import (
    SyntheticDataConfig
)

from navy_ai.transaction_generator import (
    SyntheticBankingDataGenerator
)


def main() -> None:

    config = SyntheticDataConfig(
        customer_count=1000,
        transaction_count=10000,
        seed=42,
        fraud_rate=0.02,
        missing_rate=0.01,
        duplicate_rate=0.01,
        anomaly_rate=0.005
    )

    generator = SyntheticBankingDataGenerator(
        config
    )

    customers, transactions = generator.generate()

    root = Path(__file__).resolve().parent.parent

    output_directory = (
        root / "data" / "raw" / "synthetic"
    )

    generator.export(
        customers,
        transactions,
        output_directory
    )

    customer_count = customers[
        "customer_id"
    ].size

    transaction_count = transactions[
        "transaction_id"
    ].size

    unique_transactions = np.unique(
        transactions["transaction_id"]
    ).size

    duplicate_count = (
        transaction_count - unique_transactions
    )

    fraud_count = transactions[
        "is_fraud"
    ].sum()

    missing_incomes = np.isnan(
        customers["annual_income"]
    ).sum()

    missing_channels = np.count_nonzero(
        transactions["channel"] == ""
    )

    print("\n--- NavyAI Dataset Summary ---")

    print("Customers:", customer_count)

    print("Transaction rows:", transaction_count)

    print("Unique transactions:", unique_transactions)

    print("Duplicate transactions:", duplicate_count)

    print("Fraud rows:", fraud_count)

    print("Missing incomes:", missing_incomes)

    print("Missing channels:", missing_channels)

    print(
        "Mean transaction amount:",
        transactions["amount_cents"].mean() / 100
    )

    print(
        "Median transaction amount:",
        np.median(
            transactions["amount_cents"]
        ) / 100
    )

    print("Output directory:", output_directory)


if __name__ == "__main__":
    main()