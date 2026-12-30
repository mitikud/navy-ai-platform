import json

from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from navy_ai.pipeline_models import PipelineConfig

from navy_ai.preprocessing_pipeline import (
    PreprocessingPipeline
)

from navy_ai.pipeline_registry import (
    PipelineRegistry
)

from navy_ai.selection_models import (
    SelectionConfig,
    SelectionMethod
)


def load_dataset(path: Path) -> pd.DataFrame:

    df = pd.read_csv(path)

    df = df.drop_duplicates().copy()

    if df["transaction_id"].isna().any():

        raise ValueError(
            "Missing transaction identifiers"
        )

    if df["transaction_id"].duplicated().any():

        raise ValueError(
            "Conflicting transaction identifiers"
        )

    df["timestamp"] = pd.to_datetime(
        df["timestamp"],
        errors="raise",
        utc=True
    )

    if df["timestamp"].isna().any():

        raise ValueError(
            "Missing timestamps"
        )

    if not df["is_fraud"].isin([0, 1]).all():

        raise ValueError(
            "Invalid fraud labels"
        )

    return df.sort_values(
        ["timestamp", "transaction_id"]
    ).reset_index(drop=True)


def chronological_split(df):

    if len(df) < 20:

        raise ValueError(
            "Insufficient observations"
        )

    training_cutoff = df.iloc[
        int(len(df) * 0.70)
    ]["timestamp"]

    validation_cutoff = df.iloc[
        int(len(df) * 0.85)
    ]["timestamp"]

    train = df[
        df["timestamp"] < training_cutoff
    ].copy()

    validation = df[
        (df["timestamp"] >= training_cutoff)
        & (df["timestamp"] < validation_cutoff)
    ].copy()

    test = df[
        df["timestamp"] >= validation_cutoff
    ].copy()

    partitions = {
        "train": train,
        "validation": validation,
        "test": test
    }

    if any(
        partition.empty
        for partition in partitions.values()
    ):

        raise ValueError(
            "Empty chronological partition"
        )

    assert (
        train["timestamp"].max()
        < validation["timestamp"].min()
    )

    assert (
        validation["timestamp"].max()
        < test["timestamp"].min()
    )

    return partitions


def create_config():

    return PipelineConfig(
        name="navyai-fraud-preprocessor",
        version="1.0.0",
        numerical_features=(
            "amount_cents",
            "count_1h",
            "count_24h",
            "historical_amount_ratio"
        ),
        categorical_features=(
            "channel",
            "transaction_type"
        ),
        binary_features=(
            "foreign_transaction",
            "new_device"
        ),
        outlier_features=(
            "amount_cents",
            "count_1h"
        ),
        log_features=(
            "amount_cents",
            "count_1h",
            "count_24h"
        ),
        selection=SelectionConfig(
            method=SelectionMethod.VARIANCE,
            variance_threshold=0.0
        )
    )


def separate_features(
    df: pd.DataFrame,
    config: PipelineConfig
):

    indexed = df.set_index(
        "transaction_id"
    )

    X = indexed[
        list(config.input_features)
    ].copy()

    y = indexed["is_fraud"].copy()

    return X, y


def main() -> None:

    root = Path(__file__).resolve().parents[2]

    source = (
        root
        / "data"
        / "processed"
        / "pandas"
        / "temporal_transaction_features.csv"
    )

    run_id = datetime.now(
        timezone.utc
    ).strftime("%Y%m%dT%H%M%S%fZ")

    output = (
        root
        / "data"
        / "processed"
        / "enterprise"
        / run_id
    )

    output.mkdir(
        parents=True,
        exist_ok=False
    )

    artifact_directory = (
        root
        / "artifacts"
        / "preprocessing"
        / "1.0.0"
        / run_id
    )

    df = load_dataset(source)

    partitions = chronological_split(df)

    config = create_config()

    X_train, y_train = separate_features(
        partitions["train"],
        config
    )

    pipeline = PreprocessingPipeline(
        config
    )

    # Fit exactly once using training data.
    pipeline.fit(
        X_train,
        y_train
    )

    partition_metadata = {}

    for name, partition in partitions.items():

        X, y = separate_features(
            partition,
            config
        )

        processed = pipeline.transform(X)

        assert processed.index.equals(y.index)

        assert np.isfinite(
            processed.to_numpy(dtype=float)
        ).all()

        assert "is_fraud" not in processed.columns

        processed.to_csv(
            output / f"X_{name}.csv"
        )

        y.to_csv(
            output / f"y_{name}.csv"
        )

        partition[
            ["transaction_id", "timestamp"]
        ].to_csv(
            output / f"{name}_metadata.csv",
            index=False
        )

        partition_metadata[name] = {
            "rows": len(partition),
            "start_timestamp": (
                partition["timestamp"].min().isoformat()
            ),
            "end_timestamp": (
                partition["timestamp"].max().isoformat()
            )
        }

        print(f"\nPartition: {name}")

        print(f"Raw shape: {X.shape}")

        print(
            f"Processed shape: {processed.shape}"
        )

    # Export audit reports.
    for name, report in pipeline.reports().items():

        report.to_csv(
            output / f"{name}_report.csv",
            index=False
        )

    # Save the fitted pipeline.
    PipelineRegistry.save(
        pipeline,
        artifact_directory
    )

    # Verify that the persisted artifact works.
    restored = PipelineRegistry.load(
        artifact_directory,
        trusted=True
    )

    X_test, _ = separate_features(
        partitions["test"],
        config
    )

    original_result = pipeline.transform(
        X_test
    )

    restored_result = restored.transform(
        X_test
    )

    pd.testing.assert_frame_equal(
        original_result,
        restored_result
    )

    run_metadata = {
        "run_id": run_id,
        "pipeline": pipeline.metadata(),
        "partitions": partition_metadata,
        "artifact_directory": str(
            artifact_directory.relative_to(root)
        )
    }

    (
        output / "run_metadata.json"
    ).write_text(
        json.dumps(
            run_metadata,
            indent=2
        ),
        encoding="utf-8"
    )

    print("\nSUCCESS: Enterprise preprocessing")

    print(f"\nDatasets: {output}")

    print(f"\nPipeline: {artifact_directory}")

    print("\nOutput features:")

    for feature in pipeline.output_features:

        print(feature)


if __name__ == "__main__":
    main()