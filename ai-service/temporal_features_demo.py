import logging
from pathlib import Path

from navy_ai.pandas_engine import (
    BankingDataLoader
)

from navy_ai.dataset_integration import (
    DatasetIntegrationService
)

from navy_ai.temporal_features import (
    TemporalFeatureEngine
)


def main() -> None:

    logging.basicConfig(
        level=logging.INFO
    )

    root = Path(__file__).resolve().parent.parent

    source = (
        root
        / "data"
        / "raw"
        / "synthetic"
        / "transactions.csv"
    )

    output = (
        root
        / "data"
        / "processed"
        / "pandas"
    )

    output.mkdir(
        parents=True,
        exist_ok=True
    )

    loader = BankingDataLoader()

    transactions = loader.load_transactions(
        source
    )

    clean = (
        DatasetIntegrationService
        .clean_transactions(transactions)
    )

    features = TemporalFeatureEngine.build_features(
        clean
    )

    print("\nDataset shape:")

    print(features.shape)

    print("\nGenerated temporal features:")

    columns = [
        "transaction_id",
        "customer_id",
        "timestamp",
        "amount_cents",
        "historical_count",
        "historical_mean_cents",
        "count_5min",
        "count_1h",
        "count_24h",
        "historical_amount_ratio",
        "historical_zscore"
    ]

    print(
        features[columns]
        .head(20)
        .to_string(index=False)
    )

    print("\nMissing feature values:")

    print(
        features[columns]
        .isna()
        .sum()
    )

    # Identify large historical deviations
    review = features[
        features["historical_zscore"].abs() >= 3
    ]

    print(
        "\nTransactions exceeding example threshold:",
        len(review)
    )

    # Export feature dataset
    features.to_csv(
        output / "temporal_transaction_features.csv",
        index=False
    )

    print("\nTemporal feature dataset exported")


if __name__ == "__main__":
    main()