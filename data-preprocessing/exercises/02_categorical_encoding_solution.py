from pathlib import Path

import pandas as pd

from navy_ai.categorical_encoder import (
    CategoricalEncoder
)

from navy_ai.encoding_models import (
    EncodingConfig,
    EncodingMethod
)


def main() -> None:

    root = Path(__file__).resolve().parents[2]

    source = (
        root / "data" / "raw" / "synthetic"
    )

    customers = pd.read_csv(
        source / "customers.csv"
    )

    transactions = pd.read_csv(

        source / "transactions.csv",

        parse_dates=["timestamp"]
    )

    # Remove exact duplicate records
    customers = customers.drop_duplicates()

    transactions = transactions.drop_duplicates()

    # Reject conflicting identifiers
    if customers["customer_id"].duplicated().any():

        raise ValueError(
            "Conflicting customer identifiers"
        )

    if transactions[
        "transaction_id"
    ].duplicated().any():

        raise ValueError(
            "Conflicting transaction identifiers"
        )

    if customers["customer_id"].isna().any():

        raise ValueError(
            "Missing customer identifiers"
        )

    if transactions["customer_id"].isna().any():

        raise ValueError(
            "Missing transaction customer identifiers"
        )

    # SQL-style many-to-one join
    df = transactions.merge(

        customers[[
            "customer_id",
            "account_type"
        ]],

        on="customer_id",

        how="left",

        validate="many_to_one",

        indicator=True
    )

    if (df["_merge"] != "both").any():

        raise ValueError(
            "Transactions contain unknown customers"
        )

    df = df.drop(columns=["_merge"])

    if df["timestamp"].isna().any():

        raise ValueError(
            "Missing transaction timestamps"
        )

    if not df["is_fraud"].isin([0, 1]).all():

        raise ValueError(
            "Invalid fraud target"
        )

    # Chronological ordering
    df = df.sort_values(
        "timestamp"
    ).reset_index(drop=True)

    if len(df) < 3:

        raise ValueError(
            "Insufficient transaction history"
        )

    cutoff = df.iloc[
        int(len(df) * 0.70)
    ]["timestamp"]

    train = df[
        df["timestamp"] < cutoff
    ].copy()

    test = df[
        df["timestamp"] >= cutoff
    ].copy()

    if train.empty or test.empty:

        raise ValueError(
            "Chronological split produced an empty partition"
        )

    encoder = CategoricalEncoder([

        EncodingConfig(
            column="channel",
            method=EncodingMethod.ONE_HOT
        ),

        EncodingConfig(
            column="transaction_type",
            method=EncodingMethod.ONE_HOT
        ),

        EncodingConfig(
            column="account_type",
            method=EncodingMethod.ONE_HOT
        )
    ])

    # Learn categories from training data
    X_train = encoder.fit_transform(train)

    X_test = encoder.transform(test)

    # Keep targets separate
    y_train = train["is_fraud"].copy()

    y_test = test["is_fraud"].copy()

    # Validate consistent feature schema
    assert X_train.columns.equals(
        X_test.columns
    )

    assert "is_fraud" not in X_train.columns

    assert not X_train.isna().any().any()

    assert not X_test.isna().any().any()

    print("Training features:", X_train.shape)

    print("Testing features:", X_test.shape)

    print("\nFeature names:")

    print(encoder.feature_names)

    print("\nUnknown category report:")

    print(encoder.unknown_report(test))

    destination = (
        root
        / "data"
        / "processed"
        / "encoding"
    )

    destination.mkdir(
        parents=True,
        exist_ok=True
    )

    # Preserve row identity for future integration
    X_train.index = train["transaction_id"]

    X_test.index = test["transaction_id"]

    y_train.index = train["transaction_id"]

    y_test.index = test["transaction_id"]

    X_train.to_csv(
        destination / "X_train.csv"
    )

    X_test.to_csv(
        destination / "X_test.csv"
    )

    y_train.to_csv(
        destination / "y_train.csv"
    )

    y_test.to_csv(
        destination / "y_test.csv"
    )

    encoder.unknown_report(test).to_csv(
        destination / "unknown_categories.csv"
    )

    print("\nExport completed:", destination)


if __name__ == "__main__":
    main()