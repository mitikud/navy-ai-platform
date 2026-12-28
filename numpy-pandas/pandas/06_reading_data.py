import json
from pathlib import Path

import pandas as pd


def main() -> None:

    root = Path(__file__).resolve().parents[2]

    data_directory = (
        root / "data" / "raw" / "synthetic"
    )

    customers = pd.read_csv(
        data_directory / "customers.csv",
        dtype={
            "customer_id": "int64",
            "age": "int16",
            "annual_income": "float64",
            "credit_score": "int16",
            "account_type": "string"
        }
    )

    transactions = pd.read_csv(
        data_directory / "transactions.csv",
        dtype={
            "transaction_id": "int64",
            "customer_id": "int64",
            "amount_cents": "int64",
            "transaction_type": "string",
            "channel": "string",
            "foreign_transaction": "int8",
            "new_device": "int8",
            "is_fraud": "int8"
        },
        parse_dates=["timestamp"]
    )

    print("Customers:")
    print(customers.head())

    print("\nTransactions:")
    print(transactions.head())

    print("\nCustomer shape:", customers.shape)

    print("Transaction shape:", transactions.shape)

    print("\nTransaction data types:")
    print(transactions.dtypes)

    metadata = json.loads(
        (data_directory / "metadata.json").read_text(
            encoding="utf-8"
        )
    )

    print("\nDataset metadata:")
    print(json.dumps(metadata, indent=2))

    # Chunk-based processing
    total_cents = 0

    for chunk in pd.read_csv(
        data_directory / "transactions.csv",
        usecols=["amount_cents"],
        chunksize=1000
    ):

        total_cents += int(
            chunk["amount_cents"].sum()
        )

    print("\nTotal raw transaction amount:")
    print(f"${total_cents / 100:,.2f}")


if __name__ == "__main__":
    main()