import json
import logging
from pathlib import Path

from navy_ai.banking_analytics import BankingAnalytics

from navy_ai.pandas_engine import (
    BankingDataLoader,
    BankingDataExplorer
)


def main() -> None:

    logging.basicConfig(
        level=logging.INFO
    )

    root = Path(__file__).resolve().parent.parent

    source = (
        root / "data" / "raw" / "synthetic"
    )

    output = (
        root / "data" / "processed" / "pandas"
    )

    loader = BankingDataLoader()

    explorer = BankingDataExplorer()

    analytics = BankingAnalytics()

    customers = loader.load_customers(
        source / "customers.csv"
    )

    transactions = loader.load_transactions(
        source / "transactions.csv"
    )

    customer_profile = explorer.profile(
        customers,
        "customers"
    )

    transaction_profile = explorer.profile(
        transactions,
        "transactions"
    )

    explorer.export_profile(
        customer_profile,
        output / "customer_profile.json"
    )

    explorer.export_profile(
        transaction_profile,
        output / "transaction_profile.json"
    )

    print("\nCustomer profile:")

    print(
        customer_profile.model_dump_json(
            indent=2
        )
    )

    print("\nTransaction profile:")

    print(
        transaction_profile.model_dump_json(
            indent=2
        )
    )

    summary = analytics.transaction_summary(
        transactions
    )

    print("\nTransaction summary:")

    print(json.dumps(summary, indent=2))

    filtered = explorer.filter_transactions(
        transactions,
        min_amount_cents=100000,
        channel="MOBILE"
    )

    print("\nHigh-value mobile transactions:")

    print(filtered.head())

    top = explorer.top_transactions(
        transactions,
        limit=10
    )

    print("\nTop transactions:")
    print(top)

    features = analytics.add_transaction_features(
        transactions
    )

    print("\nEngineered features:")

    print(
        features[
            [
                "transaction_id",
                "amount_dollars",
                "is_high_value",
                "transaction_hour",
                "transaction_day",
                "is_weekend"
            ]
        ].head()
    )

    features.to_csv(
        output / "transaction_features.csv",
        index=False
    )


if __name__ == "__main__":
    main()