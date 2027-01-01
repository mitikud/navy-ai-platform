from pathlib import Path

import json
import numpy as np
import pandas as pd

from navy_ai.linear_regression_engine import (
    LinearRegressionEngine
)

from navy_ai.regression_models import (
    RegressionConfig,
    RegressionMethod
)

from navy_ai.regression_metrics import (
    RegressionMetricsEngine
)


FEATURES = [
    "historical_average",
    "historical_std",
    "historical_count"
]


def load_transactions(path):

    data = pd.read_csv(
        path,
        parse_dates=["timestamp"]
    )

    required = {
        "transaction_id",
        "customer_id",
        "timestamp",
        "amount_cents"
    }

    if not required.issubset(data.columns):

        raise ValueError(
            "Missing transaction columns"
        )

    data = data.drop_duplicates().copy()

    if data[list(required)].isna().any().any():

        raise ValueError(
            "Missing required transaction values"
        )

    if not data["transaction_id"].is_unique:

        raise ValueError(
            "Conflicting transaction IDs"
        )

    amounts = data["amount_cents"].to_numpy(
        dtype=float
    )

    if (
        not np.isfinite(amounts).all()
        or (amounts < 0).any()
    ):

        raise ValueError(
            "Invalid transaction amounts"
        )

    return data.sort_values(
        [
            "customer_id",
            "timestamp",
            "transaction_id"
        ]
    )


def build_historical_features(data):

    records = []

    for customer_id, customer in data.groupby(
        "customer_id",
        sort=False
    ):

        count = 0

        mean = 0.0

        m2 = 0.0

        for timestamp, batch in customer.groupby(
            "timestamp",
            sort=True
        ):

            # Generate features before updating history.
            # Transactions at the same timestamp cannot
            # influence one another.

            if count >= 2:

                historical_std = np.sqrt(
                    max(m2 / count, 0.0)
                )

                for row in batch.itertuples():

                    records.append({
                        "transaction_id": (
                            row.transaction_id
                        ),

                        "customer_id": customer_id,

                        "timestamp": timestamp,

                        "historical_average": mean,

                        "historical_std": historical_std,

                        "historical_count": count,

                        "target_amount": (
                            row.amount_cents / 100.0
                        )
                    })

            # Update customer history only after all
            # predictions for this timestamp are formed.

            for amount in batch["amount_cents"]:

                value = amount / 100.0

                count += 1

                delta = value - mean

                mean += delta / count

                m2 += delta * (value - mean)

    if not records:

        raise ValueError(
            "Insufficient transaction history"
        )

    return pd.DataFrame(
        records
    ).sort_values(
        [
            "timestamp",
            "transaction_id"
        ]
    ).reset_index(drop=True)


def split_chronologically(data):

    if len(data) < 10:

        raise ValueError(
            "Insufficient forecasting samples"
        )

    train_cutoff = data.iloc[
        int(len(data) * 0.70)
    ]["timestamp"]

    validation_cutoff = data.iloc[
        int(len(data) * 0.85)
    ]["timestamp"]

    train = data[
        data["timestamp"] < train_cutoff
    ].copy()

    validation = data[
        (data["timestamp"] >= train_cutoff)
        & (data["timestamp"] < validation_cutoff)
    ].copy()

    test = data[
        data["timestamp"] >= validation_cutoff
    ].copy()

    if any(
        part.empty
        for part in (train, validation, test)
    ):

        raise ValueError(
            "Empty chronological partition"
        )

    return train, validation, test


def get_xy(data):

    indexed = data.set_index(
        "transaction_id"
    )

    X = indexed[FEATURES]

    y = indexed["target_amount"]

    return X, y


def main():

    root = Path(__file__).resolve().parents[2]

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
        / "forecasting"
    )

    output.mkdir(
        parents=True,
        exist_ok=True
    )

    transactions = load_transactions(
        source
    )

    dataset = build_historical_features(
        transactions
    )

    train, validation, test = (
        split_chronologically(dataset)
    )

    X_train, y_train = get_xy(train)

    X_validation, y_validation = get_xy(
        validation
    )

    X_test, y_test = get_xy(test)

    configurations = {
        "ols": RegressionConfig(
            method=RegressionMethod.OLS
        ),

        "ridge_01": RegressionConfig(
            method=RegressionMethod.RIDGE,
            alpha=0.1
        ),

        "ridge_1": RegressionConfig(
            method=RegressionMethod.RIDGE,
            alpha=1.0
        ),

        "lasso": RegressionConfig(
            method=RegressionMethod.LASSO,
            alpha=0.1
        ),

        "elastic_net": RegressionConfig(
            method=RegressionMethod.ELASTIC_NET,
            alpha=0.1,
            l1_ratio=0.5
        ),

        "polynomial_ridge": RegressionConfig(
            method=RegressionMethod.RIDGE,
            polynomial_degree=2,
            alpha=1.0
        )
    }

    models = {}

    reports = []

    # Historical mean is our business baseline.
    baseline_validation = (
        X_validation["historical_average"]
        .to_numpy()
    )

    baseline_metrics = (
        RegressionMetricsEngine.evaluate(
            y_validation,
            baseline_validation,
            feature_count=1
        )
    )

    reports.append({
        "model": "historical_mean_baseline",
        "validation_rmse": baseline_metrics.rmse,
        "validation_mae": baseline_metrics.mae,
        "converged": True
    })

    for name, config in configurations.items():

        model = LinearRegressionEngine(
            config
        ).fit(
            X_train,
            y_train
        )

        metrics = model.evaluate(
            X_validation,
            y_validation
        )

        models[name] = model

        reports.append({
            "model": name,
            "validation_rmse": metrics.rmse,
            "validation_mae": metrics.mae,
            "converged": (
                model.training_result.converged
            )
        })

    comparison = pd.DataFrame(
        reports
    ).sort_values(
        "validation_rmse"
    )

    eligible = comparison[
        comparison["converged"]
    ]

    selected = eligible.iloc[0]["model"]

    if selected == "historical_mean_baseline":

        predictions = (
            X_test["historical_average"]
            .to_numpy()
        )

        feature_count = 1

    else:

        model = models[selected]

        predictions = model.predict(X_test)

        feature_count = len(
            model.feature_names
        )

        model.coefficient_report().to_csv(
            output / "selected_coefficients.csv",
            index=False
        )

    metrics = RegressionMetricsEngine.evaluate(
        y_test,
        predictions,
        feature_count
    )

    prediction_report = pd.DataFrame({
        "actual_amount": y_test,

        "predicted_amount": predictions,

        "residual": (
            y_test.to_numpy() - predictions
        )
    }, index=X_test.index)

    report = {
        "selected_model": selected,

        "training_samples": len(train),

        "validation_samples": len(validation),

        "test_samples": len(test),

        "train_end": str(
            train["timestamp"].max()
        ),

        "validation_end": str(
            validation["timestamp"].max()
        ),

        "test_start": str(
            test["timestamp"].min()
        ),

        "metrics": metrics.model_dump()
    }

    comparison.to_csv(
        output / "validation_comparison.csv",
        index=False
    )

    prediction_report.to_csv(
        output / "test_predictions.csv"
    )

    (output / "test_report.json").write_text(
        json.dumps(
            report,
            indent=2,
            allow_nan=False
        ),
        encoding="utf-8"
    )

    print("\nVALIDATION COMPARISON")

    print(comparison.to_string(index=False))

    print("\nSELECTED MODEL TEST REPORT")

    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()