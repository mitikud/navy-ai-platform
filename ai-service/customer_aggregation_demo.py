import logging
from pathlib import Path

from navy_ai.pandas_engine import BankingDataLoader

from navy_ai.dataset_integration import (
    DatasetIntegrationService
)

from navy_ai.customer_aggregation import (
    CustomerAggregationEngine
)


def main() -> None:

    logging.basicConfig(
        level=logging.INFO
    )

    root = Path(__file__).resolve().parent.parent

    source = root / "data" / "raw" / "synthetic"

    output = root / "data" / "processed" / "pandas"

    output.mkdir(
        parents=True,
        exist_ok=True
    )

    loader = BankingDataLoader()

    customers = loader.load_customers(
        source / "customers.csv"
    )

    transactions = loader.load_transactions(
        source / "transactions.csv"
    )

    print("Raw transaction rows:", len(transactions))

    clean = DatasetIntegrationService.clean_transactions(
        transactions
    )

    print("Clean transaction rows:", len(clean))

    enriched = (
        DatasetIntegrationService.enrich_transactions(
            clean,
            customers
        )
    )

    print("Enriched transaction rows:", len(enriched))

    features = CustomerAggregationEngine.build_features(
        clean
    )

    print("\nCustomer behavioral features:")
    print(features.head().to_string(index=False))

    print("\nFeature dataset shape:", features.shape)

    print("\nTop five customers by spending:")

    print(
        features.nlargest(
            5,
            "total_amount_cents"
        )[
            [
                "customer_id",
                "transaction_count",
                "total_amount_cents"
            ]
        ]
    )

    # Verify that aggregation preserves financial totals
    original_total = int(
        clean["amount_cents"].sum()
    )

    aggregated_total = int(
        features["total_amount_cents"].sum()
    )

    if original_total != aggregated_total:

        raise RuntimeError(
            "Transaction reconciliation failed"
        )

    print("\nFinancial reconciliation passed")

    # Export analytical snapshot
    features.to_csv(
        output / "customer_behavioral_snapshot.csv",
        index=False
    )

    print("\nCustomer features exported successfully")


if __name__ == "__main__":
    main()