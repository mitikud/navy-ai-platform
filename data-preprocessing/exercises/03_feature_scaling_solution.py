from pathlib import Path

import numpy as np
import pandas as pd

from navy_ai.feature_transformer import (
    FeatureTransformer
)

from navy_ai.transformation_models import (
    TransformationConfig,
    TransformationMethod
)


def main() -> None:

    root = Path(__file__).resolve().parents[2]

    source = (
        root
        / "data"
        / "processed"
        / "pandas"
        / "temporal_transaction_features.csv"
    )

    df = pd.read_csv(
        source,
        parse_dates=["timestamp"]
    )

    df = df.drop_duplicates().copy()

    features = [
        "amount_cents",
        "count_1h",
        "count_24h",
        "foreign_transaction",
        "new_device"
    ]

    required = set(features) | {
        "transaction_id",
        "timestamp",
        "is_fraud"
    }

    missing = required - set(df.columns)

    if missing:

        raise ValueError(
            f"Missing required columns: {sorted(missing)}"
        )

    if df["transaction_id"].isna().any():

        raise ValueError(
            "Missing transaction identifiers"
        )

    if df["transaction_id"].duplicated().any():

        raise ValueError(
            "Conflicting transaction identifiers"
        )

    if df["timestamp"].isna().any():

        raise ValueError(
            "Missing timestamps"
        )

    if not df["is_fraud"].isin([0, 1]).all():

        raise ValueError(
            "Invalid target values"
        )

    for column in [
        "foreign_transaction",
        "new_device"
    ]:

        if not df[column].isin([0, 1]).all():

            raise ValueError(
                f"Invalid binary feature: {column}"
            )

    df = df.sort_values(
        "timestamp"
    ).reset_index(drop=True)

    if len(df) < 10:

        raise ValueError(
            "Insufficient observations"
        )

    # Chronological 70/15/15 split
    first_cutoff = df.iloc[
        int(len(df) * 0.70)
    ]["timestamp"]

    second_cutoff = df.iloc[
        int(len(df) * 0.85)
    ]["timestamp"]

    train = df[
        df["timestamp"] < first_cutoff
    ].copy()

    validation = df[
        (df["timestamp"] >= first_cutoff)
        & (df["timestamp"] < second_cutoff)
    ].copy()

    test = df[
        df["timestamp"] >= second_cutoff
    ].copy()

    if any(
        partition.empty
        for partition in [train, validation, test]
    ):

        raise ValueError(
            "Chronological split produced "
            "an empty partition"
        )

    transformer = FeatureTransformer([

        TransformationConfig(
            column="amount_cents",
            method=TransformationMethod.LOG1P
        ),

        TransformationConfig(
            column="count_1h",
            method=TransformationMethod.LOG1P
        ),

        TransformationConfig(
            column="count_24h",
            method=TransformationMethod.LOG1P
        ),

        TransformationConfig(
            column="foreign_transaction",
            method=TransformationMethod.PASSTHROUGH
        ),

        TransformationConfig(
            column="new_device",
            method=TransformationMethod.PASSTHROUGH
        )
    ])

    # Fit only once, using training data
    X_train = transformer.fit_transform(
        train[features]
    )

    X_validation = transformer.transform(
        validation[features]
    )

    X_test = transformer.transform(
        test[features]
    )

    partitions = {

        "train": (train, X_train),

        "validation": (
            validation,
            X_validation
        ),

        "test": (test, X_test)
    }

    destination = (
        root
        / "data"
        / "processed"
        / "scaling"
    )

    destination.mkdir(
        parents=True,
        exist_ok=True
    )

    for name, (original, transformed) in partitions.items():

        assert np.isfinite(
            transformed.to_numpy()
        ).all()

        assert "is_fraud" not in transformed.columns

        assert transformed.columns.equals(
            X_train.columns
        )

        transformed.index = original[
            "transaction_id"
        ]

        target = original["is_fraud"].copy()

        target.index = original[
            "transaction_id"
        ]

        transformed.to_csv(
            destination / f"X_{name}.csv"
        )

        target.to_csv(
            destination / f"y_{name}.csv"
        )

        print(
            f"{name}: "
            f"{transformed.shape}"
        )

    transformer.report(
        train[features]
    ).to_csv(
        destination / "training_report.csv"
    )

    transformer.report(
        test[features]
    ).to_csv(
        destination / "testing_report.csv"
    )

    print("\nExport completed:")
    print(destination)


if __name__ == "__main__":
    main()